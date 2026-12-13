// include/strata/core/ckpt_tree.hpp - ckpt-tree v2, the host half (docs: ckpt-tree-v2设计文档.md).
//
// The conversations an engine has read, kept in host RAM as one tree.  A VERTEX sits at a token position and holds
// the K/V of the cells since its parent (a branch) and, until it is cleared, the running state at that position (a
// NODE).  The engine captures at four kinds of point - the end of the system prompt, four tokens before the end of
// each prompt, the end of each generation, and where a request was stopped - and each capture is one vertex under the
// request's last one.  (The think end was a fifth from 2026-12-07 evening to 2026-12-08 afternoon, §13: the write-back
// mismatch it was built for does not happen at a thinking block's end.)
//
// A node may be a BOUNDARY (§2, §4): it says a user's message mounts here, and three kinds of node can be one - the
// root (born one), a generation end and a prompt end (the next request's verdict makes the last two ones; the prompt
// end was added on 2026-12-11, §13: a user's message behind a write-back seam mounts it, and the edit of that message
// has to mount it again).  The plain nodes above the node the request attaches to are cleared when it arrives, and so
// are those of the plain segment right below it: the captures the request before left under it that this one did not
// come back through (their state goes, the vertex and its K/V stay, so every path from the root stays K/V-complete).
// A stopped position is never a boundary: it lives for one request past its own, which is what resuming after a stop
// needs (§9).  There is no count cap: the budget is the only bound, and pruning scores boundaries like anything else -
// they are stops on the way up, not exemptions (§7).
//
// When the bytes go past the budget, paths lose their tails, the one first whose "idle time / rebuild cost" is
// largest (§7); the path the running request is on is never cut, nor is the path of any other execution context's
// last capture (a batch slot's request, set_others).  CPU only: the copies to and from the device are the caller's
// (the serve loop's, through strata/program/ckpt_tree_serve.hpp and conversation_snapshot.hpp).
#pragma once

#include "strata/core/conversation_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

/// The K/V of cells [cell_lo, cell_hi) for every layer of a session - both ends on page starts - and the indexer's
/// completed rows [row_lo, row_hi).  `layers` are the session's QSA layers in order, then the draft layer's; each
/// holds the parts of that range laid out as the pool's own leading bytes (page cell_lo is the buffer's page 0).
struct ConversationKvRange {
    int64_t cell_lo = 0, cell_hi = 0;
    int64_t row_lo = 0, row_hi = 0;
    std::vector<ConversationKv> layers;
    size_t bytes() const {
        size_t n = layers.capacity() * sizeof(ConversationKv);
        for (const auto& layer : layers) n += layer.bytes();
        return n;
    }
};

/// Where a capture was taken (§3.1).  The numeric order is the structure dump's point code (§12.6) and must not
/// change (4 was the think end; it is gone and is not reused).
enum class CkptPoint { Root, PromptEnd, GenerationEnd, Abort };

/// True when the request's last ROUND is a tool result's (§4): the turns that end the content, back to the turn of
/// a role that is neither a tool's nor a user's (the assistant's, the one that made the calls), with a tool role
/// (`tool_roles`) among them.  A user turn (`user_roles`) stays in the round: a client may write its reminders into
/// the history as user turns after the tool results, and they belong to the round as much as the tool turns do.
/// The last turn token (`turn_token`) belongs to the generation header (`<|im_start|>assistant\n<think>` sits four
/// tokens from the end, five when the header closes the thinking itself), so the one before it opens the last
/// content turn; no content turn at all counts as a user message.  Special tokens cannot appear in message text
/// (the template's encoder runs allow_special=false), so a turn token is a turn boundary exactly, and the verdict
/// does not depend on where the request mounts.  `n` is the prompt's length.
inline bool ckpt_tree_last_round_tool(const int32_t* ids, size_t n, int64_t turn_token,
                                      const std::vector<int64_t>& tool_roles,
                                      const std::vector<int64_t>& user_roles) {
    if (ids == nullptr || n == 0 || turn_token < 0 || tool_roles.empty()) return false;
    const int64_t m = (int64_t) n;
    // the last turn token at or before `from`, -1 when there is none
    const auto turn_at = [&](int64_t from) {
        for (int64_t i = from; i >= 0; --i)
            if ((int64_t) ids[(size_t) i] == turn_token) return i;
        return (int64_t) -1;
    };
    // whether the turn opening at `start` has one of `roles`
    const auto role_is = [&](int64_t start, const std::vector<int64_t>& roles) {
        if (start < 0 || start + 1 >= m) return false;
        const int64_t role = (int64_t) ids[(size_t) (start + 1)];
        return std::find(roles.begin(), roles.end(), role) != roles.end();
    };
    int64_t turn = turn_at(m - 1);
    if (turn == m - 4 || turn == m - 5) turn = turn_at(turn - 1);   // the generation header's: the content turns are before it
    bool tool = false;
    for (; turn >= 0; turn = turn_at(turn - 1)) {
        if (role_is(turn, tool_roles)) tool = true;
        else if (!role_is(turn, user_roles)) break;   // another role's turn: the round ends after it
    }
    return tool;
}

struct CkptVertex {
    int64_t pos = 0;               ///< tokens [0, pos) lead here
    CkptVertex* parent = nullptr;  ///< null for the tree's own root (pos 0: no state, no K/V)
    std::vector<std::unique_ptr<CkptVertex>> children;
    uint64_t path_hash = 0;        ///< of tokens [0, pos)
    uint64_t img_sig = 0;          ///< of the pictures below `pos` (ckpt_img_sig; 0: none): the cells are theirs as
                                   ///< much as the tokens'
    CkptPoint point = CkptPoint::PromptEnd;   ///< the capture that last gave this vertex its state (§12.6's dump reads it)
    bool boundary = false;         ///< a user's message mounts here (§2: root, generation end and prompt end since 2026-12-11)
    bool has_state = false;
    bool cvec = true;              ///< the control vector the state and the K/V were read with
    uint64_t loop_key = 0;         ///< the loop mode they were read with
    ConversationCheckpoint state;
    std::unique_ptr<ConversationKvRange> kv;   ///< cells [parent->pos, pos); none until the capture's K/V is in
    std::chrono::steady_clock::time_point used{};   ///< the last use of a path through here
};

inline constexpr uint64_t kCkptHashSeed = 1469598103934665603ull;
inline constexpr uint64_t kCkptHashMul = 1099511628211ull;

/// The path hash of tokens [0, at + n) from the one of tokens [0, at): the request's prefix hashes come from the same
/// recurrence over its tokens from the seed, so a node's hash is the request's prefix hash at its position.
inline uint64_t ckpt_path_hash(uint64_t parent_hash, const int32_t* tokens, size_t n) {
    uint64_t h = parent_hash;
    for (size_t i = 0; i < n; ++i) h = h * kCkptHashMul + (uint64_t) ((uint32_t) tokens[i] + 1u);
    return h;
}

/// The signature of the pictures below `pos`, in order of position (0: none).  A picture's tokens are placeholders: the
/// same tokens read with other pictures are other cells, and open another vertex (§8) as they are another
/// conversation to `find`.
inline uint64_t ckpt_img_sig(const std::vector<ConversationImageKey>& imgs, int64_t pos) {
    uint64_t h = 0;
    for (const ConversationImageKey& i : imgs) {   // in order of position
        if (i.start >= pos) break;
        h = h * kCkptHashMul + (uint64_t) i.start + 1u;
        h = h * kCkptHashMul + i.hash;
    }
    return h;
}

class CkptTree {
public:
    using Time = std::chrono::steady_clock::time_point;
    /// What becomes of a node's state when the tree lets go of it (the serve loop hands it to its checkpoint pool)
    using Drop = std::function<void(ConversationCheckpoint&&)>;

    explicit CkptTree(int64_t budget_bytes = 0) : root_(new CkptVertex), budget_(std::max<int64_t>(budget_bytes, 0)) {
        root_->path_hash = kCkptHashSeed;
        root_->used = std::chrono::steady_clock::now();
    }
    ~CkptTree() { clear_all(); }
    CkptTree(const CkptTree&) = delete;
    CkptTree& operator=(const CkptTree&) = delete;

    int64_t budget() const { return budget_; }
    void set_budget(int64_t bytes) { budget_ = std::max<int64_t>(bytes, 0); }
    void set_drop(Drop drop) { drop_ = std::move(drop); }
    /// The prompt read's rate, for a pruned tail's rebuild cost
    void set_read_rate(double tokens_per_s) { read_rate_ = tokens_per_s > 0.0 ? tokens_per_s : 1.0; }
    /// Tests only: the tree's clock
    void set_now(Time now) { now_ = now; fake_now_ = true; }

    CkptVertex* root() { return root_.get(); }
    /// The current request's last capture: the next one goes under it, and its path is never pruned
    CkptVertex* tip() const { return tip_; }
    /// The path through `v` was used (a slot's conversation went on): its idle time starts again
    void touch_path(CkptVertex* v) {
        if (v != nullptr) touch(v);
    }
    void set_tip(CkptVertex* v) {
        tip_ = v;
        if (v != nullptr) touch(v);
    }
    /// The last captures of the other execution contexts (ckpt-tree v2 with --batch: each slot's request).  Their
    /// paths are never pruned either: the sessions behind them still hold those conversations.  Nulls are ignored.
    void set_others(const std::vector<CkptVertex*>& tips) {
        others_.clear();
        for (CkptVertex* v : tips)
            if (v != nullptr) others_.push_back(v);
    }
    int64_t bytes() const { return used_; }

    struct Stats {
        size_t vertices = 0, nodes = 0;
        int64_t bytes = 0;
    };
    Stats stats() const;

    /// One log line's body for the webui (§12.6 step 3): `structure v2 now <epoch> rate <r> tip <id> n <k>` followed
    /// by k records `id par point pos flags bytes idle ring_tag` — every vertex but the tree's own root, in DFS
    /// pre-order, with its parent's id (-1: the tree's own root), its capture point, its position, its flags (bit 0:
    /// the state is there), its K/V's bytes, how long the path through it has been idle, and the state ring's tag its
    /// state holds in VRAM (0: the state is in host RAM alone; the webui lights the ring's holders by it). The epoch
    /// anchors `now` to wall time. Between `tip` and `n`, when a batch slot holds a conversation (set_others), an
    /// `others <id>,<id>,...` field: those tips in the same numbering, so the webui lights their paths as live too —
    /// they are never pruned through. After the records, the pool's mirrors: `img m` and, a mirror each, `tip mib` —
    /// the tip in this line's own numbering, so the webui ties a shelf slice to the path it holds (-1 when the tip the
    /// tree let go of is still waiting to be swept), and the mirror's size.
    std::string structure_dump(const std::vector<std::pair<const CkptVertex*, int64_t>>& images = {}) const;

    /// The child of `parent` at `pos` whose tokens hash to `path_hash` and that was read with the same pictures below
    /// `pos` (`img_sig`, ckpt_img_sig) and the same steering (the control vector, the loop mode: each changes every
    /// cell), made when it is not there (no state, no K/V; its pictures and steering are the ones given).  `pos` is
    /// past the parent's.  Null: no such parent, or no position past it.
    CkptVertex* open(CkptVertex* parent, int64_t pos, uint64_t path_hash, bool cvec = true, uint64_t loop_key = 0,
                     uint64_t img_sig = 0);
    /// A vertex that never got its capture (no state, no K/V, no children) leaves again
    void close(CkptVertex* v);

    /// `v`, which has no state, takes one
    void set_state(CkptVertex* v, ConversationCheckpoint&& state);
    /// `v`'s state leaves the tree; the vertex and its K/V stay
    void clear(CkptVertex* v) {
        if (!v->has_state) return;
        ConversationCheckpoint state = std::move(v->state);
        v->has_state = false;
        v->boundary = false;
        used_ -= (int64_t) state.bytes();
        if (drop_) drop_(std::move(state));
    }
    /// `v`, which holds no K/V yet, takes the cells [v->parent->pos, v->pos)
    void set_kv(CkptVertex* v, std::unique_ptr<ConversationKvRange> kv) {
        used_ -= (int64_t) (v->kv ? v->kv->bytes() : 0);
        v->kv = std::move(kv);
        used_ += (int64_t) (v->kv ? v->kv->bytes() : 0);
    }
    /// Makes a node taken at a root capture a boundary (§3.1: the root starts as one)
    void mark_boundary(CkptVertex* v) {
        if (v == nullptr || !v->has_state || v->boundary) return;
        v->boundary = true;
    }

    /// The deepest node whose tokens start `ids` and whose pictures are the request's, read with the same control
    /// vector and loop mode (§5 step 1): at most `limit` of the tokens (the serve loop gives n - 1, the last token is
    /// always read).  nullptr: none, the prompt is read from token 0.
    CkptVertex* find(const int32_t* ids, size_t n, const std::vector<ConversationImageKey>& imgs, int64_t limit,
                     bool cvec, uint64_t loop_key) const;

    /// §4, a request arrives at `n` (nullptr: there is no node at its attach position): the plain nodes above it are
    /// cleared, and those of the plain segment below it too, unless `n` is a root capture (every conversation hangs
    /// under one); and it becomes a boundary when the request goes on from it with something that is not a tool
    /// result (`tool_turn` is the caller's verdict, ckpt_tree_last_round_tool) and it is a generation end or a prompt
    /// end (2026-12-11: a user's message behind a seam mounts the prompt end, and the edit of that message mounts it
    /// again; the prompt end used to live one request only, which lost the second edit - see §4).
    /// The tree does not read the tokens.
    void on_request(CkptVertex* n, bool continues_after, bool tool_turn);

    /// `n` and its ancestors, `n` first, up to (not including) the tree's root
    static void ancestors(CkptVertex* n, std::vector<CkptVertex*>& out);
    /// The root path of `n`: its first vertex after the tree's root up to `n` itself
    static void path(CkptVertex* n, std::vector<CkptVertex*>& out);

    /// A tail the budget let go (§7): the vertices from the leaf at `leaf_pos` up to (not including) the one at `stop_pos`
    struct PruneInfo {
        int64_t leaf_pos = 0, stop_pos = 0;   ///< the leaf; the vertex below the tail (the tree's root: 0)
        int64_t cells = 0;                    ///< the K/V that went, in tokens
        size_t nodes = 0;                     ///< the states that went
        int64_t bytes = 0;                    ///< what went in all
        double idle_s = 0.0;                  ///< since the tail's path was last used
    };

    /// Prunes until `need` more bytes fit the budget and `admit` (the RAM floor; may be null) holds.  False: nothing
    /// more may be pruned, and the caller goes without what it wanted room for.  `on_prune` hears of every tail.
    bool make_room(uint64_t need, const std::function<bool(uint64_t)>& admit,
                   const std::function<void(const PruneInfo&)>& on_prune = nullptr);

    /// Every vertex and node goes (#879: the non-finite logits may sit in any of them)
    void clear_all();

    /// Whether `v` is a vertex of the tree.  False for one that a pruning or a flush let go of: its address is compared
    /// here, never read (what kept it - an image of the path, the serve module - lets go of it in its turn).
    bool holds(const CkptVertex* v) const {
        return v != nullptr && std::find(verts_.begin(), verts_.end(), v) != verts_.end();
    }
    /// Runs right before a pruning or a flush releases a branch's K/V: a branch whose bytes are still on their way
    /// into the host tree (the serve module's write-back) is waited for there, and nothing frees them under the write.
    void set_before_kv_free(std::function<void()> before_kv_free) { before_kv_free_ = std::move(before_kv_free); }

private:
    Time now() const { return fake_now_ ? now_ : std::chrono::steady_clock::now(); }
    /// A branch's K/V is about to be released
    void kv_goes() { if (before_kv_free_) before_kv_free_(); }
    void touch(CkptVertex* v) {
        const Time t = now();
        for (CkptVertex* a = v; a != nullptr; a = a->parent) a->used = t;
    }
    /// One tail by §7's order; false: no tail may go
    bool prune_one(const std::function<void(const PruneInfo&)>* on_prune);
    /// The vertices from `leaf` up to (not including) `stop` go; what they held, in bytes
    int64_t prune(CkptVertex* leaf, CkptVertex* stop);
    /// §4, the plain nodes of the segment below `v`: those of its plain children and, below them, theirs.  A boundary
    /// child is a later round's: it is neither cleared nor entered
    void clear_segment_below(CkptVertex* v);
    static bool images_below_equal(const std::vector<ConversationImageKey>& imgs, int64_t pos,
                                   const std::vector<ConversationImageKey>& node);

    std::unique_ptr<CkptVertex> root_;
    std::vector<CkptVertex*> verts_;   // every vertex but the root (find and the pruning walk them)
    CkptVertex* tip_ = nullptr;
    std::vector<CkptVertex*> others_;   // the other execution contexts' tips (set_others): pruned through never
    int64_t budget_ = 0;
    int64_t used_ = 0;
    double read_rate_ = 4500.0;
    Drop drop_;
    std::function<void()> before_kv_free_;
    Time now_{};
    bool fake_now_ = false;
};

inline CkptVertex* CkptTree::open(CkptVertex* parent, int64_t pos, uint64_t path_hash, bool cvec, uint64_t loop_key,
                                 uint64_t img_sig) {
    if (parent == nullptr || pos <= parent->pos || pos <= 0) return nullptr;
    for (const auto& c : parent->children)
        if (c->pos == pos && c->path_hash == path_hash && c->img_sig == img_sig && c->cvec == cvec &&
            c->loop_key == loop_key)
            return c.get();
    auto v = std::make_unique<CkptVertex>();
    v->pos = pos;
    v->parent = parent;
    v->path_hash = path_hash;
    v->img_sig = img_sig;
    v->cvec = cvec;
    v->loop_key = loop_key;
    v->used = parent->used;
    CkptVertex* p = v.get();
    verts_.push_back(p);
    parent->children.push_back(std::move(v));
    return p;
}

inline void CkptTree::close(CkptVertex* v) {
    if (v == nullptr || v->parent == nullptr || v->has_state || v->kv || !v->children.empty()) return;
        if (tip_ == v) tip_ = v->parent == root_.get() ? nullptr : v->parent;
        for (size_t i = 0; i < others_.size(); ++i)
            if (others_[i] == v) { others_.erase(others_.begin() + (std::ptrdiff_t) i); break; }
        auto& siblings = v->parent->children;
    for (size_t i = 0; i < siblings.size(); ++i)
        if (siblings[i].get() == v) { siblings.erase(siblings.begin() + (std::ptrdiff_t) i); break; }
    for (size_t i = 0; i < verts_.size(); ++i)
        if (verts_[i] == v) { verts_.erase(verts_.begin() + (std::ptrdiff_t) i); break; }
}

inline void CkptTree::set_state(CkptVertex* v, ConversationCheckpoint&& state) {
    clear(v);
    used_ += (int64_t) state.bytes();
    v->state = std::move(state);
    v->has_state = true;
}

inline CkptVertex* CkptTree::find(const int32_t* ids, size_t n, const std::vector<ConversationImageKey>& imgs,
                                  int64_t limit, bool cvec, uint64_t loop_key) const {
    if (limit < 1 || ids == nullptr) return nullptr;
    if ((size_t) limit > n) limit = (int64_t) n;
    if (limit < 1) return nullptr;
    std::vector<uint64_t> h((size_t) limit + 1);
    h[0] = kCkptHashSeed;
    for (size_t i = 0; i < (size_t) limit; ++i) h[i + 1] = h[i] * kCkptHashMul + (uint64_t) ((uint32_t) ids[i] + 1u);
    std::vector<CkptVertex*> cands;
    for (CkptVertex* v : verts_)
        if (v->has_state && v->pos >= 1 && v->pos <= limit && v->path_hash == h[(size_t) v->pos] &&
            v->cvec == cvec && v->loop_key == loop_key)
            cands.push_back(v);
    std::sort(cands.begin(), cands.end(), [](const CkptVertex* a, const CkptVertex* b) { return a->pos > b->pos; });
    for (CkptVertex* v : cands) {
        if (v->state.ids.size() != (size_t) v->pos || !std::equal(v->state.ids.begin(), v->state.ids.end(), ids)) continue;
        if (!images_below_equal(imgs, v->pos, v->state.imgs)) continue;
        return v;
    }
    return nullptr;
}

inline bool CkptTree::images_below_equal(const std::vector<ConversationImageKey>& imgs, int64_t pos,
                                         const std::vector<ConversationImageKey>& node) {
    size_t k = 0;
    for (const ConversationImageKey& i : imgs) {   // both lists are in order of position
        if (i.start >= pos) break;
        if (k >= node.size() || !(node[k] == i)) return false;
        ++k;
    }
    return k == node.size();
}

inline void CkptTree::on_request(CkptVertex* n, bool continues_after, bool tool_turn) {
    if (n == nullptr || n->parent == nullptr) return;
    for (CkptVertex* a = n->parent; a != nullptr && a->parent != nullptr; a = a->parent)
        if (!a->boundary) clear(a);
    // the request before left its captures under `n` (a prompt end, a generation end, a stop) and this one mounts
    // `n` without coming back through them: they are below the mount, not above it
    if (n->point != CkptPoint::Root) clear_segment_below(n);
    // (§4; a prompt end is a boundary's kind too since 2026-12-11: a user's message behind a write-back seam mounts
    // the prompt end, and editing that message again has to mount it again - production lost the second edit)
    if (continues_after && !tool_turn &&
        (n->point == CkptPoint::GenerationEnd || n->point == CkptPoint::PromptEnd))
        n->boundary = true;
    touch(n);
}

inline void CkptTree::clear_segment_below(CkptVertex* v) {
    for (const auto& c : v->children) {
        if (c->boundary) continue;
        clear(c.get());
        clear_segment_below(c.get());
    }
}

inline void CkptTree::ancestors(CkptVertex* n, std::vector<CkptVertex*>& out) {
    for (CkptVertex* a = n; a != nullptr && a->parent != nullptr; a = a->parent) out.push_back(a);
}

inline void CkptTree::path(CkptVertex* n, std::vector<CkptVertex*>& out) {
    ancestors(n, out);
    std::reverse(out.begin(), out.end());
}

inline CkptTree::Stats CkptTree::stats() const {
    Stats s;
    for (const CkptVertex* v : verts_) {
        ++s.vertices;
        if (!v->has_state) continue;
        ++s.nodes;
        s.bytes += (int64_t) v->state.bytes();
    }
    for (const CkptVertex* v : verts_) s.bytes += v->kv ? (int64_t) v->kv->bytes() : 0;
    return s;
}

inline std::string CkptTree::structure_dump(const std::vector<std::pair<const CkptVertex*, int64_t>>& images) const {
    std::vector<const CkptVertex*> order;   // DFS pre-order: a vertex before its children, so a parent's id comes first
    std::unordered_map<const CkptVertex*, int64_t> id_of;
    std::function<void(const CkptVertex*)> visit = [&](const CkptVertex* v) {
        id_of[v] = (int64_t) order.size();
        order.push_back(v);
        for (const auto& c : v->children) visit(c.get());
    };
    for (const auto& c : root_->children) visit(c.get());
    const double epoch = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::ostringstream s;
    s << "structure v2 now " << std::fixed << std::setprecision(3) << epoch << " rate " << read_rate_
      << " tip " << (tip_ != nullptr && id_of.count(tip_) ? id_of[tip_] : -1);
    if (!others_.empty()) {   // --batch: the slots' tips ride along, so the webui lights their paths as live too
        s << " others ";
        for (size_t i = 0; i < others_.size(); ++i)
            s << (i ? "," : "") << (id_of.count(others_[i]) ? id_of[others_[i]] : -1);
    }
    s << " n " << order.size();
    s << std::setprecision(1);
    const Time t = now();
    for (const CkptVertex* v : order) {
        s << " " << id_of[v] << " " << (v->parent != root_.get() ? id_of[v->parent] : -1) << " " << (int) v->point
          << " " << v->pos << " " << (v->has_state ? 1 : 0) << " "
          << (v->kv ? (int64_t) v->kv->bytes() : 0) << " " << std::chrono::duration<double>(t - v->used).count()
          << " " << (v->has_state ? v->state.dev_tag : 0);
    }
    s << " img " << images.size();
    for (const auto& [tip, mib] : images)
        s << " " << (tip != nullptr && id_of.count(tip) ? id_of[tip] : -1) << " " << mib;
    return s.str();
}

inline bool CkptTree::make_room(uint64_t need, const std::function<bool(uint64_t)>& admit,
                                const std::function<void(const PruneInfo&)>& on_prune) {
    for (;;) {
        if (need <= (uint64_t) (budget_ - std::min<int64_t>(used_, budget_)) && (!admit || admit(need)))
            return true;
        if (!prune_one(&on_prune)) return false;
        if (admit) release_free_heap();   // what went is back with the system before the RAM is read again
    }
}

inline bool CkptTree::prune_one(const std::function<void(const PruneInfo&)>* on_prune) {
    if (verts_.empty()) return false;
    std::vector<CkptVertex*> live_path;
    for (CkptVertex* a = tip_; a != nullptr; a = a->parent) live_path.push_back(a);
    for (CkptVertex* o : others_)
        for (CkptVertex* a = o; a != nullptr; a = a->parent) live_path.push_back(a);
    const auto on_live_path = [&](const CkptVertex* a) {
        return std::find(live_path.begin(), live_path.end(), a) != live_path.end();
    };
    struct Cand { CkptVertex *leaf, *stop; int64_t cells; double score; Time newest; };
    Cand best{};
    bool have = false;
    const Time t = now();
    for (CkptVertex* leaf : verts_) {
        if (!leaf->children.empty() || leaf->parent == nullptr) continue;
        Cand c{leaf, nullptr, 0, 0.0, leaf->used};
        Time newest = leaf->used;
        // the tail is the leaf and the plain pass-through vertices above it: it stops below the first fork, the
        // first boundary, or the running request's path (a boundary's own segment is a tail of one once its subtree
        // has gone, §7.3)
        for (CkptVertex* a = leaf; a != nullptr && a->parent != nullptr; a = a->parent) {
            if (a != leaf && (a->children.size() >= 2 || a->boundary)) break;
            if (on_live_path(a)) { c.stop = nullptr; break; }
            c.cells += a->pos - a->parent->pos;
            newest = std::max(newest, a->used);
            c.stop = a->parent;
        }
        if (c.stop == nullptr || c.cells <= 0) continue;
        const double idle = std::chrono::duration<double>(t - newest).count();
        c.score = idle / ((double) c.cells / read_rate_);
        // the largest idle time per second of re-reading, then the longer one; being a boundary plays no part (§7.3)
        if (!have || c.score > best.score || (c.score == best.score && c.cells > best.cells)) {
            best = c;
            best.newest = newest;
            have = true;
        }
    }
    if (!have) return false;
    PruneInfo info;
    info.leaf_pos = best.leaf->pos;
    info.stop_pos = best.stop->pos;
    info.cells = best.cells;
    info.idle_s = std::chrono::duration<double>(t - best.newest).count();
    for (CkptVertex* a = best.leaf; a != nullptr && a != best.stop && a->parent != nullptr; a = a->parent) {
        if (!a->has_state) continue;
        ++info.nodes;
    }
    info.bytes = prune(best.leaf, best.stop);
    if (on_prune != nullptr && *on_prune) (*on_prune)(info);
    return true;
}

inline int64_t CkptTree::prune(CkptVertex* leaf, CkptVertex* stop) {
    int64_t freed = 0;
    std::vector<CkptVertex*> gone;
    for (CkptVertex* a = leaf; a != nullptr && a != stop && a->parent != nullptr; a = a->parent) gone.push_back(a);
    for (CkptVertex* a : gone)
        if (a->kv != nullptr) { kv_goes(); break; }   // (the branches are released below: what writes them has landed)
    for (CkptVertex* a : gone) {
        if (a->has_state) freed += (int64_t) a->state.bytes();
        clear(a);
        if (a->kv) { freed += (int64_t) a->kv->bytes(); used_ -= (int64_t) a->kv->bytes(); a->kv.reset(); }
        auto& siblings = a->parent->children;
        for (size_t i = 0; i < siblings.size(); ++i)
            if (siblings[i].get() == a) { siblings.erase(siblings.begin() + (std::ptrdiff_t) i); break; }
        for (size_t i = 0; i < verts_.size(); ++i)
            if (verts_[i] == a) { verts_.erase(verts_.begin() + (std::ptrdiff_t) i); break; }
    }
    return freed;
}

inline void CkptTree::clear_all() {
    for (CkptVertex* v : verts_)
        if (v->kv != nullptr) { kv_goes(); break; }
    for (CkptVertex* v : verts_) {
        clear(v);
        if (v->kv) { used_ -= (int64_t) v->kv->bytes(); v->kv.reset(); }
    }
    verts_.clear();
    root_->children.clear();
    tip_ = nullptr;
    others_.clear();
    used_ = 0;
}

}  // namespace strata::core
