// src/q4lite/q4_ckpt.hpp - the checkpoint store of `strata-q4-lite --serve` (lane Q4-CKPT): host RAM copies of whole sequences.
//
// The engine keeps ONE resident sequence: its K / V rows, the pooled indexer keys, the recurrent state ...  A prompt that extends it continues from where it stopped;
// anything else empties the engine and reads the prompt again.  Two conversations that alternate on the engine (a session and the background agent that works on the same
// history under another system prompt) then read 100K+ tokens twice per round, and a prompt that branches back behind the resident position (one that is sent again, a turn
// that is asked again from an earlier point) never finds its state: the recurrent state cannot be rewound.
//
// The store keeps a tree of nodes.  A node is one sequence's state at a position p of it:
//   state   the carried state as host bytes (Q4Engine::ckpt_state_export: the GDN layers' S and conv histories, the indexer tails, the PLE history, the drafter's tail)
//   tokens  the sequence's first p tokens
//   segs    host images of the caches of the pages the node's parent does not cover (Q4Engine::ckpt_kv_export: the attention layers' K / V and pooled indexer keys, the
//           drafter's); shared_ptr: the children of an evicted node keep them and restore through them
// The serve loop takes them where they are free (no prefill chunk is split): `prompt` kCkptTail tokens before the prompt's end (a prompt that comes again as it is reads
// those few tokens and has its logits), `tail` when the generation ends (the next request of the conversation and a branch that goes on from the reply start there), and
// `read` when a prefill is cancelled at a chunk boundary (its retry).
//
// A prompt that does not extend the resident sequence is matched against every node: the one whose tokens are a prefix of the prompt with the longest position wins; its
// caches go back into the engine and the prompt is read on from there.  When the resident sequence agrees with the prompt up to that position the rows are already there
// and only the carried state goes back.  Nothing matches: the engine is emptied and reads the prompt from the start, as it always did.
//
// --conversation-cache-mib N caps the host bytes (the flag the other engines' conversation cache takes).  Over the cap the least recently used node goes first; its segments
// move down to its children (a node's caches are the segments along the way down from its root), so an old `prompt` node (a regenerate point nobody uses) goes before the
// tail of a conversation.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace strata::q4lite {

constexpr int kCkptTail = 4;   // a `prompt` node sits this many tokens before the prompt's end

struct CkptSeg {
    int lo = 0, hi = 0;                 // pages [lo, hi), 4 positions each
    std::vector<uint8_t> data;          // Q4Engine::ckpt_kv_export(lo, hi)
};

struct CkptNode {
    enum Kind { Prompt = 1, Tail = 2, Read = 3 };
    int pos = 0, kind = Prompt;
    std::vector<int> tokens;            // the sequence's tokens [0, pos)
    std::vector<uint8_t> state;         // Q4Engine::ckpt_state_export at pos
    std::vector<std::shared_ptr<CkptSeg>> segs;   // the caches of pages [parent->pos / 4, (pos + 3) / 4) in page order; the first ones came from evicted ancestors
    CkptNode* parent = nullptr;
    std::vector<CkptNode*> kids;
    long long used = 0;                 // the LRU clock of its last use
    const char* kind_name() const { return kind == Prompt ? "prompt" : kind == Tail ? "tail" : "read"; }
};

class CkptStore {
public:
    CkptStore(size_t cap_bytes, int min_tokens) : cap_(cap_bytes), min_(min_tokens) {}
    ~CkptStore() { for (CkptNode* n : nodes_) delete n; }   // (a segment goes with its last shared_ptr)
    size_t cap() const { return cap_; }
    size_t bytes() const { return bytes_; }
    int count() const { return static_cast<int>(nodes_.size()); }

    // a new node above `parent` (null: the root of a tree) at `pos`: the state, the tokens [0, pos) and the caches of pages [seg_lo, (pos + 3) / 4) (`seg_data` empty:
    // none).  The least recently used nodes go until the store fits its cap again (the parent may be one of them: the node then hangs under its grandparent with the
    // parent's segments in front of its own); the new node, the youngest, only when nothing else is left (then the result is null and the reason is said once).  The
    // vectors are moved in: no second copy of the caches.
    CkptNode* add(CkptNode* parent, int pos, int kind, std::vector<int>&& tokens, std::vector<uint8_t>&& state, std::vector<uint8_t>&& seg_data, int seg_lo);
    // the node whose tokens are a prefix of `ids` with the longest position: at least min_tokens of them and below ids.size() (a prompt read to its end has no logits to
    // sample from); null when there is none
    CkptNode* find(const std::vector<int>& ids) const;
    // the node whose tokens are exactly toks[0, pos) (a request sent again that generated the same): null when there is none
    CkptNode* find_same(int pos, const std::vector<int>& toks) const;
    // the node and its ancestors were used now
    void touch(CkptNode* n);
    // the segments from the root down to `n`, in the order a restore copies them: together the pages [0, (n->pos + 3) / 4)
    static void path(const CkptNode* n, std::vector<const CkptSeg*>& out);
    std::string report() const;

private:
    struct SegDel {   // the store's byte count is the segments' owner
        CkptStore* store;
        void operator()(CkptSeg* s) const { store->bytes_ -= s->data.size(); delete s; }
    };
    static size_t node_bytes(const CkptNode* n) { return n->state.size() + n->tokens.size() * sizeof(int); }
    void fit(CkptNode* keep);

    size_t cap_, bytes_ = 0;
    int min_;
    long long clock_ = 0;
    std::vector<CkptNode*> nodes_;
    bool warned_ = false;
};

inline CkptNode* CkptStore::add(CkptNode* parent, int pos, int kind, std::vector<int>&& tokens, std::vector<uint8_t>&& state, std::vector<uint8_t>&& seg_data, int seg_lo) {
    CkptNode* n = new CkptNode;
    n->pos = pos;
    n->kind = kind;
    n->parent = parent;
    n->tokens = std::move(tokens);
    n->state = std::move(state);
    if (!seg_data.empty()) {
        std::shared_ptr<CkptSeg> s(new CkptSeg, SegDel{this});
        s->lo = seg_lo;
        s->hi = (pos + 3) / 4;
        s->data = std::move(seg_data);
        bytes_ += s->data.size();
        n->segs.push_back(std::move(s));
    }
    bytes_ += node_bytes(n);
    n->used = ++clock_;
    nodes_.push_back(n);
    if (parent) parent->kids.push_back(n);
    fit(parent);   // the new node is the youngest: it only goes when nothing else is left
    const bool gone = std::find(nodes_.begin(), nodes_.end(), n) == nodes_.end();
    if (gone && !warned_) {
        warned_ = true;
        std::fprintf(stderr, "q4lite ckpt: the cap (%.2f GiB) holds no node of this sequence: --conversation-cache-mib is too small\n", cap_ / 1073741824.0);
    }
    return gone ? nullptr : n;
}

inline CkptNode* CkptStore::find(const std::vector<int>& ids) const {
    CkptNode* best = nullptr;
    const int T = static_cast<int>(ids.size());
    for (CkptNode* n : nodes_) {
        if (n->pos < min_ || n->pos >= T) continue;
        if (best && n->pos <= best->pos) continue;   // it cannot reach further than the best one
        if (std::equal(ids.begin(), ids.begin() + n->pos, n->tokens.begin())) best = n;
    }
    return best;
}

inline CkptNode* CkptStore::find_same(int pos, const std::vector<int>& toks) const {
    for (CkptNode* n : nodes_)
        if (n->pos == pos && std::equal(toks.begin(), toks.begin() + pos, n->tokens.begin())) return n;
    return nullptr;
}

inline void CkptStore::touch(CkptNode* n) {
    for (; n; n = n->parent) n->used = ++clock_;
}

inline void CkptStore::path(const CkptNode* n, std::vector<const CkptSeg*>& out) {
    out.clear();
    for (const CkptNode* a = n; a; a = a->parent)
        for (auto it = a->segs.rbegin(); it != a->segs.rend(); ++it) out.push_back(it->get());
    std::reverse(out.begin(), out.end());
}

inline std::string CkptStore::report() const {
    char b[160];
    std::snprintf(b, sizeof b, "store %d nodes, %.2f GiB of %.2f GiB", count(), bytes_ / 1073741824.0, cap_ / 1073741824.0);
    return b;
}

// the least recently used node goes until the store fits its cap; `keep` stays.  The children of a node that goes keep its segments (they restore through them) and hang
// under its parent from now on.
inline void CkptStore::fit(CkptNode* keep) {
    while (bytes_ > cap_) {
        CkptNode* old = nullptr;
        for (CkptNode* n : nodes_)
            if (n != keep && (!old || n->used < old->used)) old = n;
        if (!old) break;
        char line[220];
        std::snprintf(line, sizeof line, "q4lite ckpt: evict %s pos=%d (%.2f GiB over the cap)", old->kind_name(), old->pos, (bytes_ - cap_) / 1073741824.0);
        for (CkptNode* k : old->kids) {
            k->segs.insert(k->segs.begin(), old->segs.begin(), old->segs.end());
            k->parent = old->parent;
            if (old->parent) old->parent->kids.push_back(k);
        }
        if (old->parent) {
            std::vector<CkptNode*>& v = old->parent->kids;
            v.erase(std::find(v.begin(), v.end(), old));
        }
        bytes_ -= node_bytes(old);
        nodes_.erase(std::find(nodes_.begin(), nodes_.end(), old));
        delete old;
        std::fputs(line, stderr);
        std::fputc('\n', stderr);
    }
}

}  // namespace strata::q4lite
