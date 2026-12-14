// include/strata/program/ckpt_tree_serve.hpp - ckpt-tree v2, the serve loop's side of the tree (core/ckpt_tree.hpp,
// docs/CKPT_TREE.md).
//
// The tree is host memory and knows nothing of the engine.  This is what the serve loop does with it at a request's
// points - where the request starts (§5), what is put back for it (§6), what is taken on the way (§3) and what the
// tree forgets (#879) - and the state the loop keeps beside the tree: the RESIDENT PATH (which path of the tree the
// main session's cells are, and how far along it they are exact) and one CONTEXT per execution (§16): with --batch
// every slot has a resident path of its own.  A context is where a request's captures go and which session they are
// read from: the main session's request has one, and so has each batch slot's.
//
// Header-only and host-only, as the program layer's other pieces.  Everything that touches the device or the loop's
// own pools goes through the caller's host object (Host below), so the decisions run on a fake in the unit test
// (ckpt_tree_serve_test.cpp), and the lines the actions write are what the serve layer's parser reads
// (terminal/serve/ckpt_tree_metrics.py): that test hands its lines to the parser.
//
// Most `ckpt tree:` lines end with `tree: V vertices, N nodes, B MiB`.  The format has a number, kLogFormat: the
// startup line prints it, and the parser says so when an engine's is newer than the one it knows.  A line of a slot's
// context (a capture taken from a batch slot) says so: `ckpt tree (slot N):`.
#pragma once

#include "strata/core/ckpt_tree.hpp"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {
struct QsaState;
struct SessionState;
}  // namespace strata::core

namespace strata::program::ckpt_serve {

using strata::core::ConversationCheckpoint;
using strata::core::ConversationImageKey;
using strata::core::ConversationKvRange;
using strata::core::CkptPoint;
using strata::core::CkptTree;
using strata::core::CkptVertex;
using Clock = std::chrono::steady_clock;

/// The format of the `ckpt tree:` lines (the startup line prints it).  3: the structure dump carries `others` — the
/// batch slots' tips — between `tip` and `n`.  4: the arena's lines and a capture's times by step.  5: the one `--ckpt`
/// flag (the startup line names the budgets and echoes the flag; the role words are compiled in).  6: the structure dump
/// is v2 — a vertex's record carries the state ring's tag its state holds (the webui lights the ring's holders).  An
/// engine of formats 4 to 6 before 2026-12-14 also wrote of a pool of images on the card; the pool went (the design
/// document's §26) and this is still 6: its reader reads the lines that are left.
inline constexpr int kLogFormat = 6;

/// What a mount's K/V copy came to
enum class Restore { ok, invalid, transfer_failed };

/// What came of a mount
enum class Mount { mounted, invalid, transfer_failed, state_failed, differs };

/// What does not go with the tree, as the text that ends `strata serve: --ckpt-tree-mib does not go with` (empty:
/// nothing).  A layer split and a second GPU move the session between stages; the MTP drafter with --batch keeps a
/// draft K/V per slot that is not the main session's, and a vertex's branch has either every layer's cells or none.
inline std::string refusal(bool layer_split, bool multi_gpu, bool mtp_without_batch_mtp) {
    std::string why;
    if (layer_split) why += " a layer split (--layer-split),";
    if (multi_gpu) why += " more than one GPU,";
    if (mtp_without_batch_mtp) why += " --batch and the MTP drafter without --batch-mtp (a slot's draft K/V is not the main session's),";
    return why;
}

/// `--ckpt HOST[:RING]` is the one flag (the engine parses it and fills the fields); everything else is
/// compiled in.  One deployment, one template, one tokenizer: a knob for the role words or the read rate was only a
/// way to configure them wrongly in silence.
struct Config {
    int64_t budget_bytes = 0;                     ///< --ckpt's first number: the tree's budget; 0: the tree is off
    int64_t root_min = 2048;                      ///< --prompt-cache-root: a system block shorter than this gets no root
    int64_t ram_floor_bytes = 2560ll << 20;       ///< --conversation-cache-min-free-mib: what a capture leaves free
    int64_t turn_token = 248045;                  ///< --turn-token
    int64_t page_size = 4;                        ///< the K/V pool's page (the mounted line names the first page moved)
    int32_t image_pad = 248056;                   ///< the placeholder an image's cells are read with: no capture inside one
    double read_rate = 4500.0;                    ///< tokens a second of the prompt read (§7), the template's measured rate
    bool verify = false;                          ///< STRATA_CKPT_VERIFY=1: a mount's read-back, byte for byte
    std::vector<int64_t> tool_roles{13766};       ///< the template's `tool`
    std::vector<int64_t> user_roles{846};         ///< the template's `user`
    std::vector<int64_t> system_roles{8678, 33259};   ///< the template's `system` and `developer`
    int ring_slots = 0;                           ///< --ckpt's second number: the state ring's slots as enabled (0: the ring is off)
    std::string spec;                             ///< the `--ckpt` text, for the startup line

};

/// Whether an environment variable asks (present and not empty and not "0").  The one left to the environment is the
/// read-back's (`STRATA_CKPT_VERIFY`), a regression's switch.
inline bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

/// `--ckpt HOST[:RING]`: one or two colon-separated nonnegative integers.  HOST is the tree's RAM budget in MiB (0: the
/// whole mechanism off - then RING must be absent or 0).  RING is the state ring's slots (0..16; absent: 0, the ring
/// is off).  False with `why` when the text is not of that shape.
inline bool ckpt_spec_parse(const std::string& text, int64_t& host_mib, int64_t& ring, std::string& why) {
    host_mib = 0;
    ring = 0;
    why.clear();
    size_t pos = 0;
    for (int field = 0; field < 2; ++field) {
        const size_t colon = text.find(':', pos);
        const bool last = colon == std::string::npos;
        const std::string part = text.substr(pos, last ? std::string::npos : colon - pos);
        if (!part.empty()) {
            int64_t n = 0;
            for (const char c : part) {
                if (c < '0' || c > '9') { why = "expected a number, got '" + part + "'"; return false; }
                n = n * 10 + (c - '0');
                if (n > (std::numeric_limits<int64_t>::max() >> 20)) { why = "out of range"; return false; }
            }
            if (field == 0) host_mib = n;
            else if (n > 16) { why = "the state ring holds at most 16 slots"; return false; }
            else ring = n;
        } else if (field == 0) {
            why = "the tree's RAM budget in MiB comes first";
            return false;
        }
        if (field == 1 && !last) {
            why = "at most two fields: HOST[:RING]";
            return false;
        }
        if (last) break;
        pos = colon + 1;
    }
    if (host_mib == 0 && ring > 0) {
        why = "--ckpt 0 is the whole mechanism off: a state ring cannot follow it";
        return false;
    }
    return true;
}

/// printf into a string
inline std::string format(const char* f, ...) {
    va_list a;
    va_start(a, f);
    va_list b;
    va_copy(b, a);
    const int n = std::vsnprintf(nullptr, 0, f, b);
    va_end(b);
    std::vector<char> s((size_t) n + 1);
    if (n > 0) std::vsnprintf(s.data(), s.size(), f, a);
    va_end(a);
    return std::string(s.data(), n > 0 ? (size_t) n : (size_t) 0);
}

/// The pictures that start below `pos`, in order
inline std::vector<ConversationImageKey> images_below(const std::vector<ConversationImageKey>& all, int64_t pos) {
    std::vector<ConversationImageKey> v;
    for (const ConversationImageKey& k : all)
        if (k.start < pos) v.push_back(k);
    return v;
}

/// The ids of a list, comma-separated
inline std::string join_ids(const std::vector<int64_t>& ids) {
    std::string s;
    for (const int64_t r : ids) s += s.empty() ? std::to_string(r) : "," + std::to_string(r);
    return s;
}

/// The root's position in a prompt that is read from token 0 (§3.1): the first turn whose role is not the system
/// prompt's, when that turn is at least `root_min` tokens in (a shorter system block is cheaper to read again than to
/// keep a state for).  -1: none.
inline int64_t root_position(const std::vector<int64_t>& ids, int64_t turn_token, const std::vector<int64_t>& system_roles,
                             int64_t root_min) {
    const int64_t n = (int64_t) ids.size();
    if (turn_token < 0 || root_min <= 0) return -1;
    for (int64_t i = 1; i < n - 1; ++i)
        if (ids[(size_t) i] == turn_token &&
            std::find(system_roles.begin(), system_roles.end(), ids[(size_t) i + 1]) == system_roles.end()) {
            if (i >= root_min) return i;
            break;
        }
    return -1;
}

/// The prompt end's position (§3.1): four tokens before the end, for the request's re-send to read to its logits.
/// -1: the last four tokens are not read from `read_from` on (nothing new to keep), or the point sits in an image.
inline int64_t prompt_end_position(const std::vector<int64_t>& ids, int64_t read_from, bool wants_captures, int32_t image_pad) {
    const int64_t n = (int64_t) ids.size();
    if (!wants_captures || n - 4 <= read_from || ids[(size_t) (n - 4)] == image_pad) return -1;
    return n - 4;
}

/// What the main session holds, for the decision of where a request starts
struct Resident {
    bool live_ok = false;                                    ///< its state is exact at the end of what it holds
    const std::vector<int32_t>* tokens = nullptr;            ///< the tokens its cells hold
    const std::vector<ConversationImageKey>* imgs = nullptr; ///< the pictures below them
    int64_t valid = 0;                                       ///< how many of the tokens the cells really hold (a stopped read)
    CkptVertex* end = nullptr;                               ///< the resident path's last capture
};

/// Where a request starts (§5 step 1; `common` is §6's c)
struct Arrival {
    int64_t resume = 0;          ///< how many of the prompt's tokens are reused
    bool from_live = false;      ///< the session's end is where it goes on: nothing is put back
    CkptVertex* node = nullptr;  ///< the node put back for it (null: it is read from token 0).  Under `from_live`: the
                                 ///< resident path's end, when that is a node
    int64_t common = 0;          ///< the cells hold this prompt's first `common` tokens
};

/// §5 step 1 without the device: the deepest node whose tokens and pictures start the prompt and that was read with
/// the request's steering - or the session's end, when the session holds the prompt's start and no node is deeper than
/// what it holds.  The last token is always read: a node at most n - 1 of the tokens is a candidate.  Without the
/// steering (another control vector, another loop mode) nothing is a candidate and nothing of the session's is used.
inline Arrival attach(const CkptTree& tree, const Resident& res, const std::vector<int32_t>& ids,
                      const std::vector<ConversationImageKey>& imgs, bool steer_same, bool cvec, uint64_t loop_key) {
    Arrival a;
    const int64_t n = (int64_t) ids.size();
    if (!steer_same || n < 1) return a;
    const int64_t live_n = res.tokens != nullptr ? (int64_t) res.tokens->size() : 0;   // the cells' tokens, live or not
    const bool have_live = res.live_ok && res.tokens != nullptr && res.imgs != nullptr;
    bool live_prefix = have_live && live_n >= 1 && live_n <= n - 1;
    for (int64_t i = 0; live_prefix && i < live_n; ++i)
        if ((*res.tokens)[(size_t) i] != ids[(size_t) i]) live_prefix = false;
    if (live_prefix) live_prefix = images_below(imgs, live_n) == *res.imgs;
    CkptVertex* const found = tree.find(ids.data(), (size_t) n, imgs, n - 1, cvec, loop_key);
    if (live_prefix && (found == nullptr || found->pos <= live_n)) {
        // the session holds this prompt's start: nothing is mounted; the resident path's last capture, when it is a
        // node at the session's end, is what this request's captures go under
        a.resume = live_n;
        a.from_live = true;
        a.common = live_n;
        a.node = res.end != nullptr && res.end->pos == live_n && res.end->has_state ? res.end : nullptr;
        return a;
    }
    // the cells hold the session's tokens [0, valid), read with the steering they were: this prompt's common prefix
    // with them, cut at a picture that is not the same one (a picture's cells are its embeddings', whatever its tokens)
    if (res.tokens != nullptr) {
        const std::vector<int32_t>& live = *res.tokens;
        const int64_t top = std::min({res.valid, live_n, n});
        for (; a.common < top && live[(size_t) a.common] == ids[(size_t) a.common]; ++a.common) {}
    }
    if (res.imgs != nullptr) {
        for (const ConversationImageKey& k : imgs) {
            if (k.start >= a.common) break;
            bool same = false;
            for (const ConversationImageKey& h : *res.imgs)
                if (h.start == k.start) { same = h.hash == k.hash; break; }
            if (!same) { a.common = k.start; break; }
        }
    }
    a.node = found;
    a.resume = found != nullptr ? found->pos : 0;
    return a;
}

/// What the actions need from the serve loop.  `Host` is any object with these members:
///   size_t state_bytes;          one running state's image without its tokens
///   bool sync();                 the device is idle and well: the copies may start
///   bool save(c, ss);            the running state copied out of the session `ss` into the checkpoint `c`
///   ConversationCheckpoint take();   a dropped checkpoint's vectors (counted as taken from the pool)
///   void give(c);                vectors back (a checkpoint taken and not used)
///   void topup();                the pool's ready checkpoints, in the background
///   bool admit(need);            the RAM floor leaves `need` bytes more
///   size_t kv_bytes(ss, draft, cells, why);     what `cells` of K/V take (SIZE_MAX: none can)
///   bool kv_save(kv, ss, draft, from, upto, why);
///   bool survivable();           a failed copy's memory is (one on an unwell GPU is not)
///   Restore kv_restore(path, ss, draft, from, upto, why);
///   bool state_restore(c, ss);
///   bool kv_verify(path, ss, draft, from, upto, cells, rows, why);
///   bool state_verify(c, ss, why);
/// The session `ss` is the context's; `draft` the draft layer's K/V saved with it (null: none in the branch).
class CkptServe {
public:
    using Log = std::function<void(const std::string&)>;

    /// One execution: where a request's captures go and which session they read
    struct Context {
        strata::core::SessionState* ss = nullptr;   ///< its session (stage 0's)
        const strata::core::QsaState* draft = nullptr;   ///< the draft layer's K/V saved with it (none: no draft layer in the branch)
        CkptVertex* tip = nullptr;                  ///< its last capture: the next one goes under it
        bool cvec = true;                           ///< the steering its captures are read with
        uint64_t loop_key = 0;
    };

    explicit CkptServe(const Config& config, Log log = nullptr)
        : cfg_(config), tree_(cfg_.budget_bytes),
          log_(log ? std::move(log) : [](const std::string& s) { std::fputs(s.c_str(), stderr); }) {
        tree_.set_read_rate(cfg_.read_rate);
    }

    bool on() const { return cfg_.budget_bytes > 0; }
    const Config& config() const { return cfg_; }
    CkptTree& tree() { return tree_; }
    const CkptTree& tree() const { return tree_; }
    void set_drop(CkptTree::Drop drop) { tree_.set_drop(std::move(drop)); }
    /// The host arena's figures, for a line now and then (the tree's K/V segments come out of it)
    void set_arena(std::function<std::string()> arena) { arena_line_ = std::move(arena); }
    /// The startup line's body (`strata serve: ckpt tree: on, ...`), with its newline
    std::string startup_line() const {
        return format("strata serve: ckpt tree: on, tree %lld MiB, state ring %d slots (--ckpt %s); "
                      "log format %d; a tool result is a round of tool or user turns with a tool turn in it (the "
                      "tokenizer's ids %s and %s); the chain of checkpoints and the parked conversations are off\n",
                      (long long) (cfg_.budget_bytes >> 20), cfg_.ring_slots,
                      cfg_.spec.c_str(), kLogFormat, join_ids(cfg_.tool_roles).c_str(),
                      join_ids(cfg_.user_roles).c_str());
    }

    Context& main() { return main_; }
    const Context& main() const { return main_; }
    /// Slot `b`'s (meaningful once admitted: slot_set)
    Context& slot(size_t b) { return slots_[b].cx; }
    const Context& slot(size_t b) const { return slots_[b].cx; }
    int64_t resident_valid() const { return resident_valid_; }
    CkptVertex* resident_end() const { return resident_end_; }
    /// The last capture failed on an unwell GPU (`fail_why`, for the ERR line): its request ends, as for a checkpoint (#3350)
    bool failed() const { return failed_; }
    const std::string& fail_why() const { return fail_why_; }

    /// §4, the request arrives: where it starts (attach), the tree's cleanup at the node it mounts through, and the
    /// main context's steering and tip.  `ids` is the prompt as the tree keeps tokens; `live` what the main session
    /// holds (exact at its end when `live_ok`); `steer_same`: the request's control vector and loop mode are the
    /// session's.
    Arrival arrive(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool live_ok,
                   const std::vector<int32_t>& live, const std::vector<ConversationImageKey>& live_imgs, bool steer_same,
                   bool cvec, uint64_t loop_key) {
        Resident res{live_ok, &live, &live_imgs, resident_valid_, resident_end_};
        const Arrival a = attach(tree_, res, ids, imgs, steer_same, cvec, loop_key);
        main_.cvec = cvec;
        main_.loop_key = loop_key;
        main_.tip = a.from_live ? resident_end_ : a.node;
        // the plain nodes above the one the request mounts through are cleared, and those of the plain segment below
        // it (the captures the request before left under it that this one did not come back through: a reply's
        // generation end when the request mounts the prompt end in front of it; never under a root capture); and that
        // one becomes a boundary when the request goes on from it with something that is not a tool result and it is
        // a generation end's or a prompt end's (a root's is one already)
        const size_t nodes_before = tree_.stats().nodes;
        const bool tool_turn = a.node != nullptr &&
            strata::core::ckpt_tree_last_round_tool(ids.data(), ids.size(), cfg_.turn_token, cfg_.tool_roles, cfg_.user_roles);
        tree_.on_request(a.node, a.node != nullptr && (int64_t) ids.size() > a.node->pos, tool_turn);
        tree_.set_tip(main_.tip);   // (an arrival is a use of the path: its idle time starts again)
        const CkptTree::Stats st = tree_.stats();
        const size_t cleared = nodes_before - st.nodes;
        log_(format("strata serve: ckpt tree: a request of %lld tokens mounts %s (reused %lld; the cells agree to %lld); "
                    "%zu node%s cleared%s; tree: %zu vertices, %zu nodes, %lld MiB\n",
                    (long long) ids.size(),
                    a.from_live ? "the session's end" : a.node != nullptr ? "a node" : "nothing: read from token 0",
                    (long long) a.resume, (long long) a.common, cleared, cleared == 1 ? "" : "s",
                    tool_turn ? "; a tool-result turn, no boundary is kept here" : "", st.vertices, st.nodes,
                    (long long) (st.bytes >> 20)));
        dump();
        return a;
    }

    /// A request continues from a batch slot (its sessions were copied to the main session's): its captures go under
    /// the slot's last capture.  `b`: a slot that has a context
    void continue_from_slot(size_t b) {
        if (b >= slots_.size() || !slots_[b].set) return;
        main_.tip = slots_[b].cx.tip;
        tree_.set_tip(main_.tip);
    }

    /// A mount that could not be made: nothing is in the session, the prompt is read from token 0
    void unmount() {
        main_.tip = nullptr;
        tree_.set_tip(nullptr);
    }

    /// §6: the node `a` mounted into the main session - its running state, and the K/V of [c, p) from its root path
    /// (the page c is in first; a later branch's pages cover the ones of the branch before it where they overlap): the
    /// cells [0, c) already hold this prompt's tokens.  `err` says why on `invalid` and `transfer_failed`.
    template <class Host>
    Mount mount(Host& h, const Arrival& a, std::string& err) {
        CkptVertex* const node = a.node;
        std::vector<CkptVertex*> path;
        CkptTree::path(node, path);
        std::vector<const ConversationKvRange*> ranges;
        ranges.reserve(path.size());
        for (const CkptVertex* v : path) ranges.push_back(v->kv.get());
        const Clock::time_point t0 = Clock::now();
        const Restore rr = h.kv_restore(ranges, *main_.ss, main_.draft, a.common, a.resume, err);
        if (rr == Restore::transfer_failed) {
            log_(format("strata serve: ckpt tree: mounting the node at %lld: the K/V transfer failed: %s\n", (long long) a.resume,
                        err.c_str()));
            return Mount::transfer_failed;
        }
        if (rr == Restore::invalid) {
            log_(format("strata serve: ckpt tree: the node at %lld cannot be mounted (%s): nothing was written, the prompt is "
                        "read from token 0\n",
                        (long long) a.resume, err.c_str()));
            err.clear();
            return Mount::invalid;
        }
        if (!h.state_restore(node->state, *main_.ss)) return Mount::state_failed;
        const int64_t from = (a.common / cfg_.page_size) * cfg_.page_size;   // (the first page the cells did not wholly hold)
        const double ms = since(t0);
        if (a.common < a.resume) {
            log_(format("strata serve: ckpt tree: mounted the node at %lld in %.1f ms: the K/V of [%lld, %lld) (the cells agreed "
                        "to %lld) from %zu branch%s of the host tree where the cells did not hold it, the state with it\n",
                        (long long) a.resume, ms, (long long) from, (long long) a.resume, (long long) a.common, ranges.size(),
                        ranges.size() == 1 ? "" : "es"));
        } else
            log_(format("strata serve: ckpt tree: mounted the node at %lld in %.1f ms: the state with it (the cells agreed to "
                        "%lld: no K/V was moved)\n",
                        (long long) a.resume, ms, (long long) a.common));
        if (!cfg_.verify) return Mount::mounted;
        // STRATA_CKPT_TREE_VERIFY=1: the mount's own check - the cells it wrote and the running state, read back from the
        // device, against the tree's bytes (apart from what the request computes from here)
        const Clock::time_point tv0 = Clock::now();
        std::string kv_why, st_why;
        int64_t cells = 0, rows = 0;
        const bool kv_ok = h.kv_verify(ranges, *main_.ss, main_.draft, a.common, a.resume, cells, rows, kv_why);
        const bool st_ok = kv_ok && h.state_verify(node->state, *main_.ss, st_why);
        if (!st_ok) {
            log_(format("strata serve: ckpt tree: the mount of the node at %lld DIFFERS from the tree: %s\n", (long long) a.resume,
                        kv_ok ? st_why.c_str() : kv_why.c_str()));
            return Mount::differs;
        }
        const double tv_ms = since(tv0);
        const std::string moved = a.common < a.resume
            ? " and the K/V it moved (" + std::to_string(cells) + " cells, " + std::to_string(rows) + " pooled rows, " +
              std::to_string(ranges.size()) + " branches)"
            : "";
        log_(format("strata serve: ckpt tree: verified the node at %lld in %.1f ms: the running state%s equals the tree's\n",
                    (long long) a.resume, tv_ms, moved.c_str()));
        return Mount::mounted;
    }

    /// §3, a capture at `pos` of the tokens [0, pos) of `toks` (their pictures `imgs`) for the context `cx`: the
    /// running state after them and the branch since its last capture, one vertex under that (none: under the tree's
    /// root).  `state`: a running state already on the host to take (a session file's); without, it is copied out of
    /// the context's session, which is at `pos` (nothing of the request is in flight).  The vertex - a node when the
    /// capture went whole (it may be one an earlier request on this path made).  Null: no capture - nothing new to
    /// keep, the budget or the RAM said no, or the copies failed (failed() then says whether the GPU is to blame).
    template <class Host>
    CkptVertex* capture(Host& h, Context& cx, CkptPoint kind, int64_t pos, const std::vector<int32_t>& toks,
                        const std::vector<ConversationImageKey>& imgs, ConversationCheckpoint* state = nullptr) {
        if (cx.ss == nullptr) return nullptr;
        const bool is_main = &cx == &main_;
        const std::string tag = is_main ? std::string() : slot_tag(&cx);
        CkptVertex* const parent = cx.tip != nullptr ? cx.tip : tree_.root();
        if (pos <= parent->pos || pos > (int64_t) toks.size()) return nullptr;
        const uint64_t hash = strata::core::ckpt_path_hash(parent->path_hash, toks.data() + parent->pos, (size_t) (pos - parent->pos));
        CkptVertex* const was_tip = cx.tip;
        // (read as the session is, and with the pictures below `pos`: the same tokens read with other pictures are
        // other cells, and open another vertex)
        CkptVertex* v = tree_.open(parent, pos, hash, cx.cvec, cx.loop_key, strata::core::ckpt_img_sig(imgs, pos));
        if (v == nullptr) return nullptr;
        v->point = kind;
        set_tip(cx, v);   // (the request's path from here on: nothing is pruned through it)
        const bool want_state = !v->has_state, want_kv = v->kv == nullptr;
        const bool fresh = want_state && want_kv;   // (made here: it leaves again when its capture does not go whole)
        ConversationCheckpoint c;
        std::string why;
        auto skip = [&](const std::string& reason) -> CkptVertex* {
            log_(format("strata serve: ckpt tree%s: the capture at %lld is skipped: %s\n", tag.c_str(), (long long) pos, reason.c_str()));
            h.give(std::move(c));   // (a checkpoint taken from the pool and not used; else nothing)
            if (fresh) {
                tree_.close(v);
                cx.tip = parent->parent == nullptr ? nullptr : parent;   // (as the tree's own tip: close's rule)
                if (!is_main) sync_others();
            } else {
                set_tip(cx, was_tip);
            }
            dump();   // (a skip can follow pruning: the shape changed even though the capture did not)
            return nullptr;
        };
        // room first, inside the budget and above the RAM floor: the state's vectors (with its tokens) and the branch's pages
        uint64_t kv_need = 0;
        if (want_kv) kv_need = h.kv_bytes(*cx.ss, cx.draft, pos - parent->pos, why);
        if (kv_need == SIZE_MAX) return skip(why);
        const uint64_t need = (want_state ? (uint64_t) h.state_bytes + (uint64_t) pos * sizeof(int32_t) : (uint64_t) 0) + kv_need;
        // (§7: every tail the budget lets go is a line of the serve log)
        if (!tree_.make_room(
                need, [&](uint64_t bytes) { return h.admit(bytes); }, [&](const CkptTree::PruneInfo& p) {
                    log_(format("strata serve: ckpt tree%s: for the capture at %lld the budget lets a tail go: from the leaf at "
                                "%lld up to %lld, %lld tokens of K/V, %zu node%s, idle %.1f s, %lld MiB\n",
                                tag.c_str(), (long long) pos, (long long) p.leaf_pos, (long long) p.stop_pos, (long long) p.cells,
                                p.nodes, p.nodes == 1 ? "" : "s", p.idle_s, (long long) (p.bytes >> 20)));
                }))
            return skip("the budget or the RAM floor leaves no room for it (" + std::to_string(need >> 20) + " MiB wanted, " +
                        std::to_string((long long) (tree_.bytes() >> 20)) + " of " +
                        std::to_string((long long) (tree_.budget() >> 20)) + " MiB used)");
        const Clock::time_point t0 = Clock::now();
        double sync_ms = 0.0, state_ms = 0.0, kv_ms = 0.0;
        bool ok = true;
        // the step whose copy is under way: a host's function that returns false without a reason is named in the skip's
        // line (nothing is skipped without a word)
        const char* step = "the state's copy";
        if ((want_state && state == nullptr) || want_kv) {
            step = "the device's sync";
            ok = h.sync();   // the device is idle at every capture point: a window, a chunk or the reply is committed
            sync_ms = since(t0);
        }
        if (ok && want_state && state == nullptr) {
            c = h.take();   // (STRATA_CKPT_POOL: a dropped checkpoint's vectors)
            c.ids.assign(toks.begin(), toks.begin() + (std::ptrdiff_t) pos);
            c.imgs = images_below(imgs, pos);
            const Clock::time_point ts = Clock::now();
            step = "the state's copy";
            ok = h.save(c, *cx.ss);
            state_ms = since(ts);
        }
        std::unique_ptr<ConversationKvRange> kv;
        if (ok && want_kv) {
            kv = std::make_unique<ConversationKvRange>();
            const Clock::time_point tk = Clock::now();
            step = "the K/V's copy";
            ok = h.kv_save(*kv, *cx.ss, cx.draft, parent->pos, pos, why);
            kv_ms = since(tk);
        }
        if (!ok) {
            // #3350, as for a checkpoint: a failed copy's memory is survivable, an unwell GPU is not
            failed_ = !h.survivable();
            if (failed_) fail_why_ = ": the GPU is unwell after the capture's copies";
            return skip(!fail_why_.empty() ? fail_why_
                      : !why.empty() ? why : std::string("its state could not be copied out (") + step + " returned false without a reason)");
        }
        if (want_state) {
            if (state != nullptr) {
                c = std::move(*state);
                c.ids.assign(toks.begin(), toks.begin() + (std::ptrdiff_t) pos);   // (a file's live state keeps its tokens apart)
                c.imgs = images_below(imgs, pos);
            }
            tree_.set_state(v, std::move(c));
        }
        if (kv) tree_.set_kv(v, std::move(kv));
        if (kind == CkptPoint::Root) tree_.mark_boundary(v);   // (§3.1: the root starts as the boundary)
        h.topup();
        static const char* const point_name[] = {"the root", "the prompt end", "the generation end", "a stopped request"};
        const CkptTree::Stats st = tree_.stats();
        log_(format("strata serve: ckpt tree%s: captured %s at %lld (%s%s%s) in %.1f ms: sync %.1f, state %.1f, K/V %.1f; "
                    "tree: %zu vertices, %zu nodes, %lld MiB\n",
                    tag.c_str(), point_name[(size_t) kind], (long long) pos, want_kv ? "K/V of the branch" : "no new K/V",
                    want_state ? ", the state" : "", (want_state || want_kv) ? "" : " (it was there)", since(t0), sync_ms, state_ms,
                    kv_ms, st.vertices, st.nodes, (long long) (st.bytes >> 20)));
        // the host arena's figures, now and then (the tree's K/V segments come out of it; a capture is the only step
        // that asks it for room)
        if (arena_line_ && ++arena_tick_ % 32 == 0)
            log_(std::string("strata serve: ckpt tree: the arena: ") + arena_line_() + "\n");
        dump();
        return v;
    }

    /// The main session's request is over and the session is exactly at the end of what it holds (`valid` of its
    /// tokens are really in the cells): the resident path is the main context's tip
    void resident(int64_t valid) {
        resident_valid_ = valid;
        resident_end_ = main_.tip;
    }

    /// A read stopped inside a batched part of the prompt: the cells hold this prompt's first `valid` tokens (a chunk
    /// or a window in flight writes none before it), which a later request on this path keeps; the running state is
    /// nowhere, so the conversation is not continued and nothing is captured
    void stopped_read(int64_t valid) {
        resident(valid);
        log_(format("strata serve: ckpt tree: the stopped read leaves the cells of this prompt's first %lld tokens\n", (long long) valid));
    }

    /// A session file's conversation becomes the main session's (SAVE/RESTORE): the file's checkpoints are a chain's,
    /// not the tree's, and are not the tree's business.  The restored conversation hangs under the deepest node that
    /// starts it (none: the tree's root) - its running state is the file's (`state`), its branch the K/V the session
    /// holds now beyond that node.  The resident path is the capture this takes.
    template <class Host>
    CkptVertex* ingest(Host& h, const std::vector<int32_t>& live, const std::vector<ConversationImageKey>& imgs, bool cvec,
                       uint64_t loop_key, ConversationCheckpoint* state) {
        main_.cvec = cvec;
        main_.loop_key = loop_key;
        main_.tip = tree_.find(live.data(), live.size(), imgs, (int64_t) live.size(), cvec, loop_key);
        tree_.set_tip(main_.tip);
        CkptVertex* const v = capture(h, main_, CkptPoint::Abort, (int64_t) live.size(), live, imgs, state);
        resident((int64_t) live.size());
        return v;
    }

    /// #879: every vertex and node goes (the non-finite logits may sit in any of them)
    void clear_all() {
        tree_.clear_all();
        main_.tip = nullptr;
        resident_end_ = nullptr;
        resident_valid_ = 0;
        for (Slot& s : slots_) {
            s.cx.tip = nullptr;
            s.pending = false;
        }
    }

    /// The tree's shape for the webui (§12.6 step 3): one `structure` line after the tree changed - a capture (its
    /// skips too: pruning may have gone), a request's arrival, a flush.  terminal/serve/ckpt_tree_metrics.py keeps the
    /// latest as /metrics' conversation_cache.tree.structure.
    void dump() { log_(std::string("strata serve: ckpt tree: ") + tree_.structure_dump() + "\n"); }

    // ---- --batch (§16): every slot's request has a context of its own
    //
    // A request that a second one made wait goes on in a slot: it is admitted there (the main session's cells, which
    // read its prompt, are copied into the slot's), decodes in the batch windows and ends there.  The slot's context
    // is the main one's at the admission (the handoff); when the request ends in the slot its generation end is taken
    // from the slot's session, once that is final (slot_end, then slot_capture at a point where no window of the slot
    // is in flight).  The context's tip is never pruned through while the slot holds the conversation (set_others).
    //
    // A request of that conversation may then start in the main session while the slot is deeper than any node: the
    // serve loop copies the slot's sessions back (its own slot_source) and says so (continue_from_slot).

    /// `n` slots
    void resize_slots(size_t n) {
        slots_.resize(n);
        sync_others();
    }
    size_t slots() const { return slots_.size(); }

    /// A request is admitted into slot `b`: its context is the main one's at this moment, its session the slot's
    /// `gen` is the request's identity (BSlot::req_gen); `wants_captures` is the request's (ckpt=0: no capture at
    /// its end)
    void slot_admit(size_t b, strata::core::SessionState& ss, const strata::core::QsaState* draft, bool cvec, uint64_t loop_key,
                    uint64_t gen, bool wants_captures) {
        if (b >= slots_.size()) return;
        Slot& s = slots_[b];
        s.cx = Context{&ss, draft, main_.tip, cvec, loop_key};
        s.set = true;
        s.pending = false;
        s.gen = gen;
        s.wants_captures = wants_captures;
        tree_.touch_path(s.cx.tip);   // (the slot's conversation was used just now)
        sync_others();
    }

    /// The request `gen` of slot `b` ended: its generation end is taken at the next point where the slot's state is
    /// final (slot_capture)
    void slot_end(size_t b, uint64_t gen) {
        if (b >= slots_.size()) return;
        Slot& s = slots_[b];
        s.pending = s.set && s.gen == gen && s.wants_captures;
    }
    /// Slot `b`'s context is the request `gen`'s (the serve loop's BSlot::req_gen: a slot admitted again, or one the
    /// tree was never told of, is not the one whose end is pending)
    bool slot_holds(size_t b, uint64_t gen) const { return b < slots_.size() && slots_[b].set && slots_[b].gen == gen; }
    bool slot_pending(size_t b) const { return b < slots_.size() && slots_[b].pending; }

    /// The generation end of slot `b`'s request, from its session, which holds `toks` exactly (the caller saw the
    /// slot idle, its windows committed, and its conversation not pictures')
    template <class Host>
    CkptVertex* slot_capture(Host& h, size_t b, const std::vector<int32_t>& toks) {
        if (b >= slots_.size()) return nullptr;
        Slot& s = slots_[b];
        s.pending = false;
        if (!s.set || toks.empty()) return nullptr;
        static const std::vector<ConversationImageKey> no_imgs;
        return capture(h, s.cx, CkptPoint::GenerationEnd, (int64_t) toks.size(), toks, no_imgs);
    }

    /// Slot `b` no longer holds its conversation (given up, evicted, overwritten, tainted): its path may be pruned
    void slot_forget(size_t b) {
        if (b >= slots_.size()) return;
        slots_[b] = Slot{};
        sync_others();
    }
    bool slot_set(size_t b) const { return b < slots_.size() && slots_[b].set; }

private:
    struct Slot {
        Context cx;
        bool set = false;         ///< admitted, and not forgotten since
        bool pending = false;     ///< its request ended: the generation end is to be taken
        bool wants_captures = true;
        uint64_t gen = 0;         ///< the request the context belongs to (BSlot::req_gen)
    };

    static double since(const Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
    /// ` (slot N)` for a slot's context, for its lines
    std::string slot_tag(const Context* cx) {
        for (size_t b = 0; b < slots_.size(); ++b)
            if (&slots_[b].cx == cx) return " (slot " + std::to_string(b) + ")";
        return std::string();
    }
    /// A context's last capture.  The main one's is the tree's own tip; the slots' are the others' (never pruned
    /// through), which the tree is told again whenever one changes
    void set_tip(Context& cx, CkptVertex* v) {
        cx.tip = v;
        if (&cx == &main_) tree_.set_tip(v);
        else sync_others();
    }
    void sync_others() {
        std::vector<CkptVertex*> tips;
        for (const Slot& s : slots_)
            if (s.set && s.cx.tip != nullptr) tips.push_back(s.cx.tip);
        tree_.set_others(tips);
    }

    uint64_t arena_tick_ = 0;
    std::function<std::string()> arena_line_;

    Config cfg_;
    CkptTree tree_;
    Log log_;
    Context main_;
    int64_t resident_valid_ = 0;   ///< how many of `live`'s tokens the main session's cells hold
    CkptVertex* resident_end_ = nullptr;   ///< the resident path's last capture (the main context's tip, as the last request left it)
    bool failed_ = false;
    std::string fail_why_;
    std::vector<Slot> slots_;
};

}  // namespace strata::program::ckpt_serve
