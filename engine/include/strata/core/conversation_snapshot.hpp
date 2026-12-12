#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/ckpt_tree.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace strata::core {

// Caller synchronizes the device before saving, and after restoring all layers.
// include_index is false for the draft layer (its attention has no indexer).
size_t conversation_kv_bytes(const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index);
// A nonzero unchanged_tokens is valid only for storage retained from an image
// actually restored into this session, bounded by every subsequent rewrite.
// Equal token IDs alone do not establish that its K/V bytes are unchanged.
bool conversation_kv_save(ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                          int64_t upto, bool include_index, std::string& error,
                          int64_t unchanged_tokens = 0, size_t* reused_bytes = nullptr);
bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                   int64_t upto, bool include_index, size_t& bytes, std::string& error);
// No CUDA calls or destination writes. Used for whole-session prevalidation.
bool conversation_kv_validate(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                              int64_t upto, bool include_index, std::string& error);
bool conversation_kv_restore(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                             int64_t upto, bool include_index, std::string& error);
// conversation_kv_save(from) + conversation_kv_restore(to) without a host image, for two states of the same layout.
// The copies are complete on return; the residency refresh is queued on the legacy stream like the restore's.
// `queued`: the copies are only queued on the private copy stream, the refresh is ordered after them on the device,
// and the caller synchronizes the device before it reads or writes either state.
bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g,
                          int64_t upto, bool include_index, std::string& error, bool queued = false);
// The first `upto` tokens of an image captured at `captured` tokens: the leading bytes of each buffer (cells come
// first in the identity layout, as conversation_kv_save takes them), the image untouched.  Cells and indexer rows
// past `upto` in the restored pages hold the image's later tokens until a request writes them, as after a whole
// restore followed by a rewind to a checkpoint.
bool conversation_kv_restore_prefix(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                    int64_t captured, int64_t upto, bool include_index, std::string& error);
// Diagnostic read-back after a synchronized restore. Uses 64 KiB of stack
// workspace, compares authoritative bytes and resident draft-ring pages, and
// fingerprints the authoritative payload only. Never changes model state.
bool conversation_kv_verify(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                            int64_t upto, bool include_index, uint64_t& fingerprint, std::string& error);
// Disk save without a host copy: the layer's authoritative K/V as a streamed source (same bytes and metadata as
// conversation_kv_save).  Caller synchronizes the device first and keeps the state untouched while it is read.
bool conversation_kv_source(SessionKvSource& source, const QsaState& state, const ModelGeometry& g,
                            int64_t upto, bool include_index, std::string& error);
// The bytes of each K/V part (k, v, k_scale, v_scale, pooled) a snapshot of `upto` tokens holds: no state read.
bool conversation_kv_part_sizes(const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index,
                                std::array<uint64_t, 5>& sizes, std::string& error);
// Disk sessions: the read limits this session can ever restore - its geometry and layer range, at most
// min(max_tokens, its cells) tokens, `max_checkpoints` checkpoints, the exact running-state sizes and the K/V part
// sizes at that many tokens - so session_file_read refuses an oversized or foreign file before it allocates.
bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& session, const ModelGeometry& g,
                                      const QsaState& draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error);
bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& session, const ModelGeometry& g,
                                      const QsaState* draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error);

struct ConversationStateSizes {
    size_t gdn = 0, ple = 0, tail = 0, dead = 0, block_pos = 0;
};
/// Whole-model sizes: `gdn` covers every GDN layer, the indexer sizes are per QSA layer.
bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& sizes, std::string& error);
/// The state ring's slots (`STRATA_CKPT_VRAM_SLOTS`, at most 16) and the async saves (`STRATA_CKPT_ASYNC=1`) as this
/// run has them: the environment is the default, and the engine's `--ckpt HOST:IMAGES:RING` overrides the pair once at
/// startup (a RING above 0 turns the async saves on too - the ring is filled through them).  The ring without the
/// async path never fills, so the slots only count when the async path is on.
int conversation_vram_slots();
void conversation_vram_slots_set(int slots);
bool conversation_ckpt_async();
void conversation_ckpt_async_set(bool on);
/// The same for one session's layer carve (#216): `gdn` covers its `gdn_alloc` rows; the per-QSA-layer sizes
/// apply to each owned state [qsa_ord0, qsa_ord0 + qsa_alloc).  Rejects an inconsistent carve.  Checkpoints,
/// snapshots and their validation all use this: a session saves and restores only the state it owns.
bool conversation_session_sizes(const ModelGeometry& g, const SessionState& session, ConversationStateSizes& sizes,
                                std::string& error);
bool conversation_checkpoint_validate(const ConversationCheckpoint& checkpoint, const SessionState& session,
                                      const ModelGeometry& g, std::string& error);
bool conversation_checkpoint_save(ConversationCheckpoint& checkpoint, const SessionState& session,
                                  const ModelGeometry& g, std::string& error);
/// STRATA_CKPT_ASYNC=1 (CUDA, opt-in): conversation_checkpoint_save copies the GDN state into a device staging buffer
/// and moves it into the checkpoint's host vector on a background thread (the PCIe copy overlaps what follows: the
/// rest of the prompt, the reply).  This waits for that copy; every reader of a checkpoint's bytes calls it first
/// (restore, snapshot save / restore, the parked copies, the session file, the serve loop at each request).  No-op
/// when nothing is in flight.
/// `only` (non-null): wait only when the copy in flight is into that checkpoint's GDN bytes.
void conversation_checkpoint_join(const void* only = nullptr);
/// STRATA_PARK_ASYNC: waits until the last parked image's K/V has landed in its host buffers (no-op otherwise); the
/// readers of a parked image's K/V call it first, and the image itself before it frees them (SavedConversation::pending).
void conversation_park_join();
/// STRATA_PARK_ASYNC=1 (CUDA, opt-in): between begin and launch, conversation_kv_save copies the device K/V device to
/// device into a VRAM stage (only while 1.5 GB of VRAM stays free beside it; else as before) and records where it
/// goes; launch moves the stage into the host buffers on a background thread (4 MiB pieces through two pinned
/// buffers), so the next prompt starts at once.  conversation_park_join (above) waits for it.
/// begin: false when it is off (the saves then copy as before); `need` is the K/V bytes the saves will copy.
bool conversation_park_async_begin(size_t need);
/// The recorded copies start (the device copies into the stage have landed when it returns); false: a copy failed.
bool conversation_park_async_launch(std::string& error);
/// Abandons a begun park that was not launched (the error paths): nothing was queued to the background.
void conversation_park_async_abandon();
/// STRATA_PARK_VRAM_MIB=N (with STRATA_PARK_ASYNC): a park also keeps the whole K/V of its image in VRAM, in a slot
/// of its own taken at begin while the slots' total stays within N MiB (and 1.5 GB of VRAM stays free), so a restore
/// of that image copies device to device from the slot (conversation_kv_restore / _prefix) instead of host to
/// device, and does not wait for the background copy.  The slot lives as long as the image and its K/V layers
/// (SavedConversation::pending, ConversationKv::pending).  Default 0: off.
/// The tag of the begun park's slot (0: none); kept until the next begin, for the tokens.
uint64_t conversation_park_slot_tag();
/// Frees the slot under `tag` (no-op for 0 or a slot already gone); the caller joined the copy that reads it.
void conversation_park_slot_release(uint64_t tag);
/// VRAM pressure: joins the background copy, then frees every slot and the stage.  Returns the bytes freed (0, and
/// nothing is touched, while STRATA_PARK_VRAM_MIB is unset).
size_t conversation_park_vram_release_all();
/// conversation_park_join, unless every K/V layer of `image` has its slot (the restore then reads no host buffer
/// the background copy could still be filling; a layer that falls back to the host joins for itself).
void conversation_park_join_for(const SavedConversation& image);
bool conversation_checkpoint_restore(const ConversationCheckpoint& checkpoint, SessionState& session,
                                     const ModelGeometry& g, std::string& error);
/// Diagnostic read-back (STRATA_CKPT_TREE_VERIFY=1) after conversation_checkpoint_restore, the device synchronized
/// since: the session's running state, the pooled row of the block being filled and the PLE's last tokens
/// included, byte for byte against the checkpoint's.  Changes nothing.  False with `error` set on a difference.
bool conversation_checkpoint_verify(const ConversationCheckpoint& checkpoint, const SessionState& session,
                                    const ModelGeometry& g, std::string& error);
// conversation_checkpoint_save(from) + conversation_checkpoint_restore(to) of `ids` without a host image, for two
// sessions carved alike on the same device; the caller synchronizes the device before (as for the restore).
// `queued`: the copies are only queued (the private copy stream), and the caller synchronizes the device after too.
bool conversation_checkpoint_copy(const SessionState& from, SessionState& to, const std::vector<int32_t>& ids,
                                  const ModelGeometry& g, std::string& error, bool queued = false);

struct ConversationView {
    const std::vector<int32_t>& ids;
    const std::vector<ConversationImageKey>& images;
    const std::vector<ConversationCheckpoint>& checkpoints;
    bool cvec;
#ifdef STRATA_WITH_LOOP
    uint64_t loop_key = 0;
#endif
};
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session,
                                 const ModelGeometry& g, const QsaState& draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g,
                                         const QsaState& draft, size_t& bytes, std::string& error);
// The capture estimate includes retained capacity and transient segment directories;
// only estimate - reuse.bytes() requires additional physical RAM. Capture consumes
// the uniquely owned reusable buffers, including on failure.
// Caller admits the estimate before invoking capture. Allocation failures propagate
// to the RAM policy; the active session is never modified by capture.
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& session, const ModelGeometry& g,
                                const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr);
// Disk save without capturing the K/V on the host: `meta` gets everything but the K/V (running state copied,
// checkpoints as given by the view), `sources` one streamed source per QSA layer then the draft.  Caller has
// synchronized and must not run the session until the file is written.
bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& session,
                                   const ModelGeometry& g, const QsaState& draft, std::string& error);
bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& session,
                                   const ModelGeometry& g, const QsaState* draft, std::string& error);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState& draft, std::string& error);
/// #2409: true when a restore (or a copy) on CUDA device `device` from the calling thread creates no copy stream: this
/// thread has one for the card or a finished thread left one in the pool. A restore writes into buffers that exist
/// already; a new stream is the one thing it can allocate (see program/conv_cache.hpp restore_fits).
bool conversation_copy_stream_ready(int device);
// Prepared only for an exclusive, host-authoritative whole-session take.
// The incoming image remains untouched until all ranges and allocations pass.
struct ConversationKvSwapLayer {
    const QsaState* state = nullptr;
    ConversationKv* image = nullptr;
    std::array<uint8_t*, 4> active{};
    std::array<size_t, 5> active_bytes{}, incoming_bytes{};
    int format = 0;
    int64_t cells = 0, pooled_rows = 0, page_size = 0;
    ConversationBuffer pooled;
};
struct ConversationSwapPlan {
    std::vector<ConversationKvSwapLayer> layers;
    size_t image_bytes = 0, held_bytes = 0, additional_bytes = 0;
    // Conservative bytes not necessarily reflected in the final RAM sample.
    size_t final_additional_bytes = 0;
};
// The two estimates count shared incoming segments only once, including their
// actual capacity and the temporary directory needed for any growth.
bool conversation_snapshot_swap_prepare(ConversationSwapPlan& plan, SavedConversation& incoming,
                                        const ConversationView& active, const SessionState& session,
                                        const ModelGeometry& g, const QsaState* draft, size_t block_bytes,
                                        std::string& error);
enum class ConversationSwap { unavailable, swapped, transfer_failed };
// The ready callback checks plan.final_additional_bytes against the latest RAM
// sample, as well as the image and held sizes against the cache budget.
// unavailable leaves the incoming image readable and permits the original
// park/restore path. transfer_failed must end the request/process, never retry.
ConversationSwap conversation_snapshot_swap(ConversationSwapPlan& plan, SavedConversation& incoming,
                                            SavedConversation& outgoing, const ConversationView& active,
                                            SessionState& session, const ModelGeometry& g, size_t block_bytes,
                                            const std::function<bool(size_t, size_t)>& ready, std::string& error);

// Internal K/V half of the whole-session operation; the state half owns the
// allocation, synchronization, rollback and running-state restore.
bool conversation_kv_swap_prepare(ConversationSwapPlan& plan, SavedConversation& incoming,
                                  const SessionState& session, const ModelGeometry& g,
                                  const QsaState* draft, int64_t active_tokens, std::string& error);
bool conversation_kv_swap_reserve(ConversationSwapPlan& plan, uint8_t* scratch, size_t block_bytes,
                                  bool& transfer_failed, std::string& error);
void conversation_kv_swap_rollback(ConversationSwapPlan& plan);
bool conversation_kv_swap_exchange(ConversationSwapPlan& plan, const ModelGeometry& g,
                                   int64_t incoming_tokens, uint8_t* scratch, size_t block_bytes,
                                   bool& written, std::string& error);
void conversation_kv_swap_publish(ConversationSwapPlan& plan, SavedConversation& incoming,
                                 SavedConversation& outgoing, const ModelGeometry& g);

enum class ConversationRestore { restored, invalid, transfer_failed };
// Invalid images are rejected before any CUDA call/write. Transfer failure may
// leave partial state: caller MUST NOT continue inference from that session.
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState& draft,
                                                   std::string& error);
// The K/V of the image's first `upto` tokens (main layers and the draft layer), not its running state: the caller
// mounts a checkpoint taken at `upto`.  For a checkpoint of a parked conversation that a new conversation starts
// with, while the parked one stays where it is (ConversationCache::borrows).  Same failure contract as above.
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& session, const ModelGeometry& g,
                                                          const QsaState& draft, std::string& error);

// The same with `draft == nullptr`: an image WITHOUT the draft layer's K/V (kv holds the session's own QSA layers
// only).  A layer split's later stages park this way; the draft ring is saved once, with the first stage's image.
// An image is validated and restored with the same kind of call it was saved with (a K/V layer count mismatch is
// rejected as invalid).
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session, const ModelGeometry& g,
                                 const QsaState* draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                                         size_t& bytes, std::string& error);
// `storage` (optional, STRATA_CKPT_POOL): dropped checkpoints whose vectors the image's running state and checkpoint
// copies go into (their pages are in: no fresh pages to fault); the ones not used are left in it.
// `moved` (optional): checkpoints the caller drops after this, moved into the image after the copies of the view's
// (the image holds the same checkpoints as with all of them in the view; nothing is copied for these)
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& session,
                                const ModelGeometry& g, const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr,
                                std::vector<ConversationCheckpoint>* storage = nullptr,
                                std::vector<ConversationCheckpoint>* moved = nullptr);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error);
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error);
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& session, const ModelGeometry& g,
                                                          const QsaState* draft, std::string& error);

// ---- ckpt-tree v2 (ckpt_tree.hpp): the K/V of one branch, cells [from, upto) of every layer - the session's QSA
// layers, then the draft layer's when `draft` is not null.  A branch holds whole pages, from's own up to the one
// `upto` ends in, and the indexer rows completed inside [from, upto); the cells of the last page past `upto` are
// zeros on the host.  (Pages are the unit: the pool is [page][kv_head][page_size][head_dim], so a page is the
// smallest span that copies as one piece.)
// What a branch of `cells` cells would take at most, every layer together (one page and one row spare); SIZE_MAX
// when the layers' layout is not readable.
size_t conversation_kv_range_bytes(const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                                   int64_t cells, std::string& error);
// The caller synchronized the device before the save.  False: the branch is not whole and the caller drops it.
bool conversation_kv_range_save(ConversationKvRange& range, const SessionState& session, const ModelGeometry& g,
                                const QsaState* draft, int64_t from, int64_t upto, std::string& error);
// A root path's branches, the tree's root first, into the session: of every branch the cells from `from` on - the
// page `from` is in when that is inside the branch, else the branch's first page - and the same for the rows; a
// later branch's pages cover the ones of the branch before it where the two overlap (the last page of a branch is
// the first of the next).  `from` is how far the session's cells already are the request's own tokens and `upto`
// the position the request goes on from: with `from` at or past `upto` nothing is written (every cell the request
// needs is there already).  Same failure contract as conversation_snapshot_restore: invalid touches nothing, and
// transfer_failed must end the process.  The draft ring and the streamed layers' slots are refreshed after the copies.
ConversationRestore conversation_kv_path_restore(const std::vector<const ConversationKvRange*>& path,
                                                 const SessionState& session, const ModelGeometry& g,
                                                 const QsaState* draft, int64_t from, int64_t upto, std::string& error);
// Diagnostic read-back (STRATA_CKPT_TREE_VERIFY=1) after conversation_kv_path_restore, the device synchronized
// since: the cells and pooled rows the restore wrote, of every layer, against the bytes of the branches that wrote
// them (where branches overlap the deeper one wrote last: it is what the cells must equal).  Changes nothing.
// False with `error` set when a byte differs.  `cells` and `rows`: what was compared, of one layer; 0 with nothing
// to compare (`from` at or past `upto`).
bool conversation_kv_path_verify(const std::vector<const ConversationKvRange*>& path, const SessionState& session,
                                 const ModelGeometry& g, const QsaState* draft, int64_t from, int64_t upto,
                                 int64_t& cells, int64_t& rows, std::string& error);

// ---- ckpt-tree v2: the images and the write-back (the design document's §18.8 and §18.9) --------------------------------
//
// An IMAGE is the leading cells of one path of the tree in device memory, page for page where the session's pools have
// them: for every layer (the session's QSA layers, then the draft layer's) each part's pages from cell 0 in a buffer
// of its own, and the indexer's rows from row 0.  A capture copies its branch device to device into the image
// (conversation_kv_mirror_put); the host's branch is written from the image on a background thread (ConversationKvWriter)
// while the request goes on; and a request that comes back through the path copies the image into the session
// (conversation_kv_mirror_get) instead of reading the host tree.  The bytes are the session's own either way, so the
// host's branch comes out as conversation_kv_range_save would have written it.  Only a session whose K/V pools are all in
// device memory (kv_mode 0) can be mirrored.
// The layout of a session's pools for the images: read once, false (with `error`) for a session that cannot be mirrored.
struct ConversationKvLayout {
    int64_t page_size = 0, idx_block = 0, heads = 0;
    std::vector<std::array<size_t, 5>> unit;   ///< [layer][part]: the bytes of one page (parts 0..3) or of one row (part 4); 0: no such part
};
bool conversation_kv_layout(const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                            ConversationKvLayout& layout, std::string& error);
struct ConversationKvMirror {
    std::vector<std::array<void*, 5>> buf;     ///< [layer][part]: device memory, or null
    int64_t pages = 0, rows = 0;               ///< capacity: pages of parts 0..3, rows of part 4
    size_t bytes = 0;                          ///< what is allocated
};
/// What an image with room for `cells` cells takes
size_t conversation_kv_mirror_bytes(const ConversationKvLayout& layout, int64_t cells);
/// An image with room for `cells` cells, when `keep_free_bytes` of VRAM stay free after every buffer of it; false (with
/// `error`, nothing kept) when the card has not that much
bool conversation_kv_mirror_alloc(const ConversationKvLayout& layout, int64_t cells, size_t keep_free_bytes,
                                  ConversationKvMirror& mirror, std::string& error);
/// Only once nothing stages a branch from it (ConversationKvWriter::flush)
void conversation_kv_mirror_free(ConversationKvMirror& mirror);
/// The cells [from, upto) of every layer between the session's pools and the image, whole pages and the indexer's
/// completed rows (the caller synchronized the device before a put).  A get leaves in the session's last page zeros
/// past `upto`, as a branch from the host tree would (the request writes them from `upto` on).  False: nothing more
/// was queued after the failure; the caller synchronizes nothing and drops the image.
bool conversation_kv_mirror_put(const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                                const ConversationKvLayout& layout, const ConversationKvMirror& mirror,
                                int64_t from, int64_t upto, std::string& error);
bool conversation_kv_mirror_get(const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                                const ConversationKvLayout& layout, const ConversationKvMirror& mirror,
                                int64_t from, int64_t upto, std::string& error);

/// The write-back: a capture's branch as a host range whose bytes a background thread copies out of the image
/// (STRATA_CKPT_ASYNC's way: through two pinned 4 MiB pieces, a piece's DMA in flight while the one before is copied
/// into its segment).  stage() sizes the range's buffers as conversation_kv_range_save does and hands the thread the
/// spans; when it returns the range is the caller's and NOT whole - nothing may read it, free it or overwrite the
/// image's cells it was taken from until flush() returned.  The thread takes no lock while it copies, and paces itself
/// while the engine decodes (a piece, then a pause: a DMA beside the decode costs it a few percent).  One writer for a
/// process's tree; destroyed only when no range it staged is alive.
class ConversationKvWriter {
public:
    ConversationKvWriter() = default;
    ~ConversationKvWriter() { stop(); }
    ConversationKvWriter(const ConversationKvWriter&) = delete;
    ConversationKvWriter& operator=(const ConversationKvWriter&) = delete;

    /// The branch [from, upto) of the session, as the image holds it, into `range` (the caller synchronized the device
    /// before: nothing of the request is in flight).  False (with `error`): nothing is staged and `range` is not
    /// touched - the caller takes the branch with conversation_kv_range_save.
    bool stage(ConversationKvRange& range, const SessionState& session, const ModelGeometry& g, const QsaState* draft,
               const ConversationKvLayout& layout, const ConversationKvMirror& mirror, int64_t from, int64_t upto,
               std::string& error);
    /// Returns when every branch staged is written.  Nothing is read into: healthy() says whether they all arrived.
    void flush();
    /// False once a write failed (`why`): a branch the tree holds is not whole, and nothing more is staged
    bool healthy(std::string& why) const;
    /// Whether a branch is staged and not written yet
    bool pending() const;

    struct Figures {
        uint64_t ranges = 0, bytes = 0;     ///< written
        size_t staged = 0;                  ///< branches handed over
        double copy_ms = 0.0;               ///< the thread's time on them
        double wait_ms = 0.0;               ///< what flush() waited in all
        size_t waits = 0;                   ///< flush() calls (the serve loop reads them between requests)
    };
    Figures figures() const;

private:
    struct Span { uint8_t* dst; const uint8_t* src; size_t n; };
    struct Job { const ConversationKvRange* range; std::vector<Span> spans; size_t bytes = 0; };
    bool start(std::string& error);
    void stop();
    void loop();

    mutable std::mutex mu_;
    std::condition_variable wake_, done_;
    std::deque<Job> queue_;
    std::set<const ConversationKvRange*> staged_;
    std::thread th_;
    bool quit_ = false;
    cudaStream_t stream_ = nullptr;
    uint8_t* piece_[2] = {nullptr, nullptr};
    int dev_ = -1;
    std::string error_;
    Figures figures_;
};

} // namespace strata::core
