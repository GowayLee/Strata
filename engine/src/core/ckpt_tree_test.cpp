// ckpt-tree v2's host half (include/strata/core/ckpt_tree.hpp): the §9 scenes of ckpt-tree-v2设计文档.md played on
// the tree the way generate.cpp's serve loop drives it - a request attaches (to the node at the end of what the
// session holds, or to the deepest node that starts its prompt), the plain nodes above go, the boundary kinds of
// node become a boundary or not, the captures hang under the last one - and §7's pruning order, boundaries included by
// their score like anything else.  Header-only, no model.
#include "strata/core/ckpt_tree.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::core;
using Steady = std::chrono::steady_clock;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what.c_str()); }
}

// The template the tests imitate (§4): a turn opens with the turn token and the role token after it; a request's
// prompt ends with the generation header, whose turn token sits four tokens from the end (five when the header's
// assistant word is two tokens), and the verdict looks past it to the turns before
constexpr int32_t kTurn = 248045;      // <|im_start|>
constexpr int32_t kToolRole = 13766;   // tool
constexpr int32_t kUserRole = 8678;    // user (this test's own id, as is the assistant's: only their being distinct matters)
constexpr int32_t kAsstRole = 6789;    // assistant
constexpr int32_t kThink = 248068;     // <think>
const std::vector<int64_t> kRoles{kToolRole};
const std::vector<int64_t> kUserRoles{kUserRole};

using Seq = std::vector<int32_t>;

Seq run(int64_t from, size_t n, int32_t base = 100) {
    Seq v(n);
    for (size_t i = 0; i < n; ++i) v[i] = base + (int32_t) (from + (int64_t) i);
    return v;
}
Seq cat(const Seq& a, const Seq& b) {
    Seq v(a);
    v.insert(v.end(), b.begin(), b.end());
    return v;
}
template<typename... Rest>
Seq cat(const Seq& a, const Seq& b, const Rest&... rest) {
    return cat(cat(a, b), rest...);
}
// the four tokens a prompt that starts a thinking block ends with: <|im_start|>assistant\n<think>
Seq header() { return {kTurn, kAsstRole, 90, kThink}; }
// the same header five tokens from the end (the assistant word of two tokens)
Seq header5() { return {kTurn, kAsstRole, 90, 91, kThink}; }
// a message's turn: its token, its role, two body tokens
Seq user_msg() { return {kTurn, kUserRole, 70, 71}; }
Seq tool_msg() { return {kTurn, kToolRole, 80, 81}; }
Seq asst_msg() { return {kTurn, kAsstRole, 60, 61}; }
// a message with a longer body, so its turn token is not in the header's exemption window
Seq user_long() { return {kTurn, kUserRole, 70, 71, 72, 73}; }
Seq tool_long() { return {kTurn, kToolRole, 80, 81, 82, 83}; };

bool tool_verdict(const Seq& t) { return ckpt_tree_last_round_tool(t.data(), t.size(), kTurn, kRoles, kUserRoles); }

std::string where(const CkptVertex* v) { return v == nullptr ? std::string("none") : std::to_string(v->pos); }
std::string list(const std::vector<int64_t>& v) {
    std::string s;
    for (const int64_t x : v) s += (s.empty() ? "" : " ") + std::to_string(x);
    return s;
}

// The serve loop's use of the tree over one token stream: `held` is what the session holds (its state exact at the
// end), the tree's tip the resident path's last capture
struct Sim {
    CkptTree tree{1 << 30};
    Seq held, prompt;
    CkptVertex* attach = nullptr;  // the node the request mounted through (nullptr: from token 0)
    int dropped = 0;               // node states the tree let go of

    Sim() { tree.set_drop([&](ConversationCheckpoint&& c) { dropped += c.gdn.empty() ? 0 : 1; }); }
    void set_clock(long long s) { tree.set_now(Steady::time_point(Steady::duration(std::chrono::seconds(s)))); }
    /// A capture of the running state after prompt[0, pos), read with the pictures `pics`: a vertex under the last
    /// capture, its K/V the cells since.  nullptr: the position is not past the last capture (the serve loop has no cut
    /// there then)
    CkptVertex* capture(CkptPoint kind, int64_t pos, const std::vector<ConversationImageKey>& pics = {}) {
        CkptVertex* parent = tree.tip() != nullptr ? tree.tip() : tree.root();
        if (pos <= parent->pos) return nullptr;   // (as the serve loop's take: no cut behind the last capture)
        CkptVertex* v = tree.open(parent, pos, ckpt_path_hash(parent->path_hash, prompt.data() + parent->pos,
                                                               (size_t) (pos - parent->pos)), true, 0, ckpt_img_sig(pics, pos));
        if (v == nullptr) return nullptr;
        v->point = kind;   // (the serve loop's take records it on the vertex)
        if (!v->has_state) {
            ConversationCheckpoint c;
            c.ids.assign(prompt.begin(), prompt.begin() + (std::ptrdiff_t) pos);
            c.gdn.assign((size_t) (pos % 7) + 1, 1);
            for (const ConversationImageKey& k : pics) if (k.start < pos) c.imgs.push_back(k);   // (imgs_below)
            tree.set_state(v, std::move(c));
        }
        if (!v->kv) {   // 16 bytes a cell, as a one-layer pool would hold
            auto kv = std::make_unique<ConversationKvRange>();
            kv->cell_lo = parent->pos;
            kv->cell_hi = pos;
            kv->layers.resize(1);
            kv->layers[0].k.resize((size_t) (pos - parent->pos) * 16);
            tree.set_kv(v, std::move(kv));
        }
        if (kind == CkptPoint::Root) tree.mark_boundary(v);
        tree.set_tip(v);
        return v;
    }
    /// A request arrives with `tokens` and its pictures `pics` (§5 step 1, §4): the node it mounts through, as the
    /// serve loop finds it, and the verdict ckpt_tree_last_round_tool gives the appended segment
    void request(const Seq& tokens, const std::vector<ConversationImageKey>& pics = {}) {
        prompt = tokens;
        const int64_t n = (int64_t) tokens.size();
        const bool live = !held.empty() && (int64_t) held.size() <= n - 1 && std::equal(held.begin(), held.end(), tokens.begin());
        if (live) {
            CkptVertex* res = tree.tip();
            attach = res != nullptr && res->pos == (int64_t) held.size() && res->has_state ? res : nullptr;
        } else {
            attach = tree.find(tokens.data(), tokens.size(), pics, n - 1, true, 0);
            tree.set_tip(attach);
        }
        tree.on_request(attach, attach != nullptr && n > attach->pos, tool_verdict(tokens));
    }
    /// The request's reply of `gen` tokens and its end: the generation-end capture, then the session holds it all
    Seq end(size_t gen) {
        if (gen > 0) {
            prompt = cat(prompt, run((int64_t) prompt.size(), gen, 5000));
            capture(CkptPoint::GenerationEnd, (int64_t) prompt.size());
        }
        held = prompt;
        return held;
    }
    // the nodes on v's root path from the tree's root down (the path's first node first)
    std::vector<int64_t> nodes_of(CkptVertex* v) {
        std::vector<CkptVertex*> path;
        CkptTree::path(v, path);
        std::vector<int64_t> out;
        for (const CkptVertex* a : path)
            if (a->has_state) out.push_back(a->pos);
        return out;
    }
    std::vector<int64_t> boundaries_of(CkptVertex* v) {
        std::vector<CkptVertex*> path;
        CkptTree::path(v, path);
        std::vector<int64_t> out;
        for (const CkptVertex* a : path)
            if (a->has_state && a->boundary) out.push_back(a->pos);
        return out;
    }
    CkptVertex* node_at(CkptVertex* from, int64_t pos) {
        std::vector<CkptVertex*> path;
        CkptTree::ancestors(from, path);
        for (CkptVertex* a : path)
            if (a->pos == pos) return a;
        return nullptr;
    }
    /// Whether the vertex at `pos` is still on `v`'s root path with its K/V
    bool holds(CkptVertex* v, int64_t pos) {
        const CkptVertex* a = node_at(v, pos);
        return a != nullptr && a->kv != nullptr;
    }
    CkptVertex* found(const Seq& tokens) {
        return tree.find(tokens.data(), tokens.size(), {}, (int64_t) tokens.size() - 1, true, 0);
    }
};

// §4's verdict, ckpt_tree_last_round_tool, on its own
void last_round_tool() {
    check(!ckpt_tree_last_round_tool(nullptr, 4, kTurn, kRoles, kUserRoles), "verdict: no tokens, no verdict");
    check(!tool_verdict(run(0, 10)), "verdict: a prompt of plain tokens is a user message");
    check(!ckpt_tree_last_round_tool(run(0, 10).data(), 10, -1, kRoles, kUserRoles), "verdict: no turn token known, a user message");
    check(!tool_verdict(run(0, 8)), "verdict: no turn token at all is a user message");

    // the header's turn token sits at m-4; the verdict looks past it to the turns before
    check(!tool_verdict(cat(run(0, 8), user_msg(), header())),
          "verdict: a user message behind the header is not a tool result");
    check(tool_verdict(cat(run(0, 8), tool_msg(), header())),
          "verdict: a tool result behind the header is one");
    check(tool_verdict(cat(run(0, 8), tool_msg(), header5())),
          "verdict: the header five tokens out is exempted the same");
    check(!tool_verdict(cat(run(0, 8), header())), "verdict: a bare header is the first message, a user's");
    check(!tool_verdict(cat(run(0, 8), header5())), "verdict: a bare header five tokens out, the same");

    // a turn token that is the prompt's very last token has no role after it
    check(!tool_verdict(cat(run(0, 8), Seq{kTurn})), "verdict: a turn token at the end has no role to read");

    // without the header the last turn token is judged where it is (a template that ends differently)
    check(tool_verdict(cat(run(0, 8), tool_long())), "verdict: a trailing tool turn of six tokens is one");
    check(!tool_verdict(cat(run(0, 8), user_long())), "verdict: a trailing user turn of six tokens is not");
    check(!tool_verdict(cat(run(0, 8), tool_msg())),
          "verdict: a four-token tail sits in the exemption window (m-4) and reads as a first message");

    // the round: the tool turns and the user turns back to a turn of another role, a tool turn among them makes it
    // a tool result's.  A client's reminder, written into the history as a user turn after the tool results, stays
    // in the round (what the clients in use do after every batch of tool results)
    const Seq sys = run(0, 8);
    check(tool_verdict(cat(sys, tool_msg(), user_msg(), header())),
          "verdict: a user turn after the tool results is still a tool round");
    check(tool_verdict(cat(sys, tool_msg(), tool_msg(), user_msg(), user_msg(), header())),
          "verdict: two batches and two reminders, the same");
    check(tool_verdict(cat(sys, tool_msg(), user_msg(), tool_msg(), header())),
          "verdict: a tool turn after a user turn keeps the round going");
    check(tool_verdict(cat(sys, user_msg(), tool_msg(), header())),
          "verdict: a user turn before the tool turns is in the round");
    check(tool_verdict(cat(sys, tool_msg(), tool_msg(), header())), "verdict: two tool turns, one round");
    check(!tool_verdict(cat(sys, tool_msg(), asst_msg(), header())),
          "verdict: an assistant turn ends the round before it");
    check(!tool_verdict(cat(sys, tool_msg(), asst_msg(), user_msg(), header())),
          "verdict: what follows the assistant turn is the user's own");
    check(!tool_verdict(cat(sys, asst_msg(), user_msg(), header())),
          "verdict: a reminder after a plain reply is a user message");

    // the role lists decide
    const Seq t = cat(sys, tool_msg(), header());
    const Seq tr = cat(sys, tool_msg(), user_msg(), header());
    check(!ckpt_tree_last_round_tool(t.data(), t.size(), kTurn, {}, kUserRoles), "verdict: no tool roles known, no tool round");
    check(!ckpt_tree_last_round_tool(t.data(), t.size(), kTurn, {kUserRole}, kUserRoles),
          "verdict: another tool role list does not match");
    check(!ckpt_tree_last_round_tool(tr.data(), tr.size(), kTurn, kRoles, {}),
          "verdict: without the user roles the reminder ends the round");
    check(ckpt_tree_last_round_tool(tr.data(), tr.size(), kTurn, kRoles, {kUserRole}),
          "verdict: the user role list lets the round through the reminder");
}

// Figure 1 and the agent loop: tool turns leave their node plain, a user message's node makes one
void agent_loop() {
    Sim s;
    Seq r1 = cat(run(0, 10), user_msg(), header());   // a system prompt of 10, a first message, the header
    s.request(r1);
    check(s.attach == nullptr, "agent loop: the first request mounts nothing");
    CkptVertex* root = s.capture(CkptPoint::Root, 10);
    CkptVertex* p1 = s.capture(CkptPoint::PromptEnd, 14);
    Seq seq1 = s.end(6);                     // 24
    CkptVertex* g1 = s.tree.tip();
    check(root != nullptr && root->boundary && root->has_state, "agent loop: the root is captured as the boundary");
    check(p1 != nullptr && p1->pos == 14 && !p1->boundary && g1->pos == 24 && !g1->boundary,
          "agent loop: the prompt end (four tokens left) and the generation end are plain");
    check(s.holds(g1, 14) && s.holds(g1, 10), "agent loop: the path's K/V runs from the root through the prompt end");

    // turn 2: the tool result continues what the session holds
    Seq r2 = cat(seq1, tool_msg(), header());
    s.request(r2);
    check(s.attach == g1, "agent loop: turn 2 attaches to the generation end (" + where(s.attach) + ")");
    check(!p1->has_state && p1->kv != nullptr, "agent loop: turn 1's prompt end is cleared, its K/V stays");
    check(!g1->boundary, "agent loop: a tool result does not make a boundary");
    s.capture(CkptPoint::PromptEnd, 28);
    Seq seq2 = s.end(4);                     // 32
    CkptVertex* g2 = s.tree.tip();
    check(list(s.boundaries_of(g2)) == "10", "agent loop: after a tool turn the root is the path's one boundary (" + list(s.boundaries_of(g2)) + ")");

    // turn 3: another tool result; turn 2's two nodes go
    Seq r3 = cat(seq2, tool_msg(), header());
    s.request(r3);
    check(s.attach == g2, "agent loop: turn 3 attaches to the turn 2 generation end");
    check(list(s.nodes_of(g2)) == "10 36", "agent loop: the nodes of a tool turn are cleared one request later (" + list(s.nodes_of(g2)) + ")");
    check(!g1->has_state && g1->kv != nullptr, "agent loop: turn 1's generation end went with them, its K/V stays");
    s.capture(CkptPoint::PromptEnd, 40);
    Seq seq3 = s.end(4);                     // 48
    CkptVertex* g3 = s.tree.tip();

    // the loop ends: the user's message makes the node it follows a boundary
    Seq r4 = cat(seq3, user_msg(), header());
    s.request(r4);
    check(s.attach == g3 && g3->boundary, "agent loop: a user message makes the node it follows a boundary (" + where(s.attach) + ")");
    check(list(s.nodes_of(g3)) == "10 48", "agent loop: the last tool turn's nodes are cleared (" + list(s.nodes_of(g3)) + ")");
    s.capture(CkptPoint::PromptEnd, 52);
    Seq seq4 = s.end(3);                     // 59
    CkptVertex* g4 = s.tree.tip();

    Seq r5 = cat(seq4, user_msg(), header());
    s.request(r5);
    check(s.attach == g4 && g4->boundary, "agent loop: the second user message makes its node a boundary");
    check(list(s.boundaries_of(g4)) == "10 48 59", "agent loop: the boundaries are the root and the user mounts (" + list(s.boundaries_of(g4)) + ")");
    check(s.tree.stats().nodes == 3, "agent loop: three nodes on the active path: two user mounts and the node of attachment");
    check(s.dropped == 6, "agent loop: six node states were handed over on the way (" + std::to_string(s.dropped) + ")");
}

// The agent loop with a write-back seam (§9, §15.4): the history the client sends back leaves the reply inside its
// generation - the model's tokens and the re-tokenized text part ways at a word seam - so the request falls back to
// the reply's prompt end and reads the reply again.  The prompt end it mounts becomes a boundary when what goes on
// from it is not a tool result (2026-12-11: a prompt end is a boundary's kind, as a generation end is; it used to live
// one request only, which lost the second edit of the message - 88418 -> 88413 in production).  The generation end the
// request passed over is below the mount, not above it: §4's walk down clears it, and the loop leaves one chain
// forward wherever the mount falls back to
void agent_loop_with_a_seam() {
    Sim s;
    Seq r1 = cat(run(0, 10), user_msg(), header());   // 18: the first message
    s.request(r1);
    CkptVertex* root = s.capture(CkptPoint::Root, 10);
    CkptVertex* p1 = s.capture(CkptPoint::PromptEnd, 14);
    Seq seq1 = s.end(24);                              // 42: the reply
    CkptVertex* g1 = s.tree.tip();
    check(g1 != nullptr && g1->parent == p1 && root->has_state && p1->has_state && g1->has_state &&
              s.tree.stats().nodes == 3,
          "seam loop: the first round leaves the root, the prompt end and the generation end");

    // turn 2: the tool result, behind a history that leaves the reply at its 30th token.  A tool result's round does
    // not make the prompt end it mounts a boundary (2026-12-11: a user message's does, see the last turn)
    Seq r2 = cat(Seq(seq1.begin(), seq1.begin() + 30), run(30, 2, 7000), tool_msg(), header());   // 40
    s.request(r2);
    check(s.attach == p1 && !p1->boundary,
          "seam loop: the tool result falls back to the prompt end, which stays plain (" + where(s.attach) + ")");
    check(!g1->has_state && g1->kv != nullptr,
          "seam loop: the generation end it passed over is cleared (it is below the mount), its K/V stays");
    check(root->has_state && s.tree.stats().nodes == 2,
          "seam loop: the root and the mount are the two nodes with a state (" + std::to_string(s.tree.stats().nodes) + ")");
    CkptVertex* p2 = s.capture(CkptPoint::PromptEnd, 36);
    Seq seq2 = s.end(8);                               // 48
    CkptVertex* g2 = s.tree.tip();
    check(p2 != nullptr && p2->parent == p1 && g2 != nullptr && g2->parent == p2 && !g2->boundary,
          "seam loop: the round after the seam hangs under the prompt end it mounted, and its end stays plain");
    check(s.tree.stats().nodes == 4,
          "seam loop: the tree holds the root, the prompt end mounted and the round's two (" +
              std::to_string(s.tree.stats().nodes) + ")");

    // turn 3: the tool result continues the session; the seam round's two prompt ends go one request later
    Seq r3 = cat(seq2, tool_msg(), header());          // 56
    s.request(r3);
    check(s.attach == g2, "seam loop: turn 3 continues the session's end (" + where(s.attach) + ")");
    check(!p1->has_state && p1->kv != nullptr && !p2->has_state && p2->kv != nullptr,
          "seam loop: the seam round's prompt ends are cleared one request later, their K/V stays");
    check(list(s.nodes_of(g2)) == "10 48" && s.tree.stats().nodes == 2,
          "seam loop: the root and the mount are left (" + list(s.nodes_of(g2)) + ", " +
              std::to_string(s.tree.stats().nodes) + ")");

    // the loop ends: the user's message makes the reply's end a boundary
    s.capture(CkptPoint::PromptEnd, 52);
    Seq seq3 = s.end(5);                               // 61
    CkptVertex* g3 = s.tree.tip();
    Seq r4 = cat(seq3, user_msg(), header());          // 69
    s.request(r4);
    check(s.attach == g3 && g3->boundary,
          "seam loop: the user's message makes the reply's end a boundary (" + where(s.attach) + ")");

    // the user's message behind a seam: the request falls back to the prompt end, which becomes a boundary too
    s.capture(CkptPoint::PromptEnd, 65);
    Seq seq4 = s.end(6);                               // 75
    CkptVertex* g4 = s.tree.tip();
    Seq r5 = cat(Seq(seq4.begin(), seq4.begin() + 70), run(70, 3, 7400), user_msg(), header());   // 81
    s.request(r5);
    check(s.attach != nullptr && s.attach->pos == 65 && s.attach->boundary,
          "seam loop: the user's message behind a seam mounts the prompt end, which becomes a boundary (" + where(s.attach) + ")");
    check(!g4->has_state && g4->kv != nullptr, "seam loop: the reply's end it passed over is cleared, its K/V stays");
    check(list(s.boundaries_of(s.tree.tip())) == "10 61 65",
          "seam loop: the boundaries are the root, the earlier user mount and the seam's prompt end (" +
              list(s.boundaries_of(s.tree.tip())) + ")");
}

// §4/§9, the production case of 2026-12-11 (21:01:55): a user's message behind a write-back seam mounts the prompt
// end and makes it a boundary; the same message edited again a few minutes later mounts it again instead of reading
// the whole prompt from the root.  Before this the prompt end lived one request only, and the second edit of an
// 88,413-token prompt read 76,025 tokens from the root (15.6 s)
void seam_edit_mounts_the_prompt_end_again() {
    Sim s;
    Seq r1 = cat(run(0, 10), user_msg(), header());   // 18: message 1
    s.request(r1);
    s.capture(CkptPoint::Root, 10);
    CkptVertex* p1 = s.capture(CkptPoint::PromptEnd, 14);
    Seq seq1 = s.end(24);                              // 42: the reply
    CkptVertex* g1 = s.tree.tip();

    // message 2 behind a seam at the reply's 30th token: the mount is message 1's prompt end, made a boundary
    Seq r2 = cat(Seq(seq1.begin(), seq1.begin() + 30), run(30, 2, 7000), user_msg(), header());   // 40
    s.request(r2);
    check(s.attach == p1 && p1->boundary, "seam edit: message 1's prompt end becomes the boundary");
    check(!g1->has_state && g1->kv != nullptr, "seam edit: the reply the seam passed over is cleared, its K/V stays");
    CkptVertex* p2 = s.capture(CkptPoint::PromptEnd, 36);
    (void) s.end(8);                                   // 48
    CkptVertex* g2 = s.tree.tip();
    check(p2 != nullptr && p2->has_state && g2 != nullptr && g2->has_state,
          "seam edit: the round after the seam leaves both captures with their states");

    // message 2 edited again at the same seam: the mount is the boundary, not the root
    Seq r3 = cat(Seq(seq1.begin(), seq1.begin() + 30), run(30, 3, 7400), user_msg(), header());   // 41
    s.request(r3);
    check(s.attach == p1,
          "seam edit: the second edit mounts message 1's prompt end, a boundary, not the root (" + where(s.attach) + ")");
    check(p1->has_state && p1->boundary && !p2->has_state && p2->kv != nullptr,
          "seam edit: the boundary keeps its state; the round the second edit does not come back through is cleared");
    check(list(s.boundaries_of(s.tree.tip())) == "10 14",
          "seam edit: the boundaries are the root and message 1's prompt end (" + list(s.boundaries_of(s.tree.tip())) + ")");
}

// The agent loop as the clients in use write it: every batch of tool results is followed by the client's own
// reminder, a user turn.  The round is a tool result's all the same (§4's round of tool and user turns): the reply's
// end is never made a boundary by it, and the loop leaves the root and the user mounts, none of its rounds kept
void agent_loop_with_reminders() {
    Sim s;
    Seq r1 = cat(run(0, 10), user_msg(), header());   // 18: the first message
    s.request(r1);
    CkptVertex* root = s.capture(CkptPoint::Root, 10);
    s.capture(CkptPoint::PromptEnd, 14);
    Seq reply = s.end(6);                             // 24
    CkptVertex* g = s.tree.tip();
    check(root != nullptr && g != nullptr && !g->boundary, "reminder loop: the first reply's end is plain");

    for (int round = 2; round <= 4; ++round) {
        // a batch of two results, the client's reminder after it, the header
        const Seq r = cat(reply, tool_msg(), tool_msg(), user_msg(), header());
        s.request(r);
        const std::string tag = "reminder loop, round " + std::to_string(round) + ": ";
        check(s.attach == g && !g->boundary, tag + "the tool results mount the reply's end and make no boundary of it (" + where(s.attach) + ")");
        const std::string kept = list(s.nodes_of(g));
        check(kept == "10 " + std::to_string(g->pos), tag + "the round before's nodes are cleared (" + kept + ")");
        s.capture(CkptPoint::PromptEnd, (int64_t) r.size() - 4);
        reply = s.end(4);
        g = s.tree.tip();
    }

    // the loop ends: the user's message is a round of its own and makes the last reply's end a boundary
    s.request(cat(reply, user_msg(), header()));
    check(s.attach == g && g->boundary, "reminder loop: the user's message makes the last reply's end a boundary (" + where(s.attach) + ")");
    const std::string nodes = list(s.nodes_of(g)), bounds = list(s.boundaries_of(g));
    check(nodes == "10 " + std::to_string(g->pos) && bounds == nodes,
          "reminder loop: the root and the boundary are the nodes left (" + nodes + "; boundaries " + bounds + ")");
    check(s.tree.stats().nodes == 2,
          "reminder loop: nothing of the loop's rounds is kept (" + std::to_string(s.tree.stats().nodes) + ")");
}

// §9 "回改上一条或更早的消息": the request goes back to the first user message's node; the turn after it is a fork.
// The old side keeps its vertex and K/V, and its plain node goes when the rewritten message mounts above it (§4)
void edit_earlier_message() {
    Sim s;
    Seq first = cat(run(0, 10), user_msg(), header());
    s.request(first);
    s.capture(CkptPoint::Root, 10);
    Seq seq = s.end(4);                       // 18: the reply to message 1
    CkptVertex* g1 = s.tree.tip();
    s.request(cat(seq, user_msg(), header()));          // message 2: marks g1
    check(g1->boundary, "edit: the second message makes the first's reply a boundary");
    (void) s.end(4);                          // 26
    CkptVertex* g2 = s.tree.tip();
    Seq again = cat(seq, Seq{kTurn, kUserRole, 70, 72}, header());   // message 2, rewritten after the same reply
    s.request(again);
    check(s.attach == g1, "edit: the rewritten message mounts the first user message's node (" + where(s.attach) + ")");
    check(s.node_at(g2, 34) != nullptr && s.node_at(g2, 22) == g1,
          "edit: both sides of the fork are in the tree (the old reply's end at 34, the fork at 22)");
    check(!g2->has_state && g2->kv != nullptr,
          "edit: the old turn's node is cleared when the rewritten message mounts above it; its vertex and K/V stay");
    (void) s.end(3);
    check(g1->children.size() == 2, "edit: the fork keeps both replies");
    check(s.holds(s.tree.tip(), 22) && s.holds(s.tree.tip(), 10), "edit: the new path's K/V is whole from the root");
}

// §4's walk down stops at a boundary: what hangs under one is a later round of some continuation, and a request that
// mounts above the fork (an edit, a regenerate) does not touch it.  A root capture is never walked down: every
// conversation hangs under it
void segment_stops_at_boundary() {
    Sim s;
    Seq r1 = cat(run(0, 10), user_msg(), header());   // 18
    s.request(r1);
    CkptVertex* root = s.capture(CkptPoint::Root, 10);
    Seq seq1 = s.end(4);                              // 22: the reply to message 1
    CkptVertex* g1 = s.tree.tip();                    // under the root
    s.request(cat(seq1, user_msg(), header()));       // message 2: mounts g1, which becomes a boundary
    CkptVertex* p2 = s.capture(CkptPoint::PromptEnd, 26);
    Seq seq2 = s.end(3);                              // 31
    CkptVertex* g2 = s.tree.tip();                    // under p2
    s.request(cat(seq2, user_msg(), header()));       // message 3: mounts g2, a boundary; p2 above it goes
    CkptVertex* p3 = s.capture(CkptPoint::PromptEnd, 35);
    (void) s.end(2);                                  // 41
    CkptVertex* g3 = s.tree.tip();                    // the old continuation's last round, under the boundary g2
    check(g1->boundary && g2->boundary && g2->has_state && p3->has_state && g3->has_state,
          "segment: two boundaries, and the last round's two nodes under the second");

    // message 2 rewritten: the request mounts the boundary g1, above the fork.  The boundary g2 below is not
    // entered, and the round under it stays
    Seq again = cat(seq1, Seq{kTurn, kUserRole, 70, 72}, header());
    s.request(again);
    check(s.attach == g1, "segment: the rewritten message mounts the boundary (" + where(s.attach) + ")");
    check(!p2->has_state, "segment: the plain prompt end between the boundaries went when message 3 mounted below it");
    check(g2->has_state && g2->boundary && p3->has_state && g3->has_state,
          "segment: the boundary below the mount and the round under it are left alone");
    (void) s.end(3);

    // a new conversation mounts the root: nothing below it goes
    Seq other = cat(run(0, 10), Seq{kTurn, kUserRole, 70, 73}, header());
    s.request(other);
    check(s.attach == root, "segment: the new conversation mounts the root (" + where(s.attach) + ")");
    check(g1->has_state && g2->has_state && p3->has_state && g3->has_state,
          "segment: a mount on a root capture clears nothing below it");
}

// §9 "重新生成上一轮": the request is the last prompt without its reply; it mounts the prompt-end node four tokens
// before its end, and the discarded reply's node below it is cleared (its vertex and K/V stay on the side branch).
// The prompt end becomes a boundary (2026-12-11: a prompt end is a boundary's kind), so a regenerate mounts it again
// and what follows the reply mounts the reply's end, not the prompt end above it
void regenerate() {
    Sim s;
    Seq r1 = cat(run(0, 36), user_msg(), header());   // 44
    s.request(r1);
    s.capture(CkptPoint::Root, 38);
    CkptVertex* p1 = s.capture(CkptPoint::PromptEnd, 40);
    (void) s.end(5);                          // 45
    CkptVertex* g1 = s.tree.tip();
    s.request(r1);                            // the same prompt, without its reply: shorter than what is held
    check(s.attach == p1, "regenerate: the request mounts the prompt-end node (" + where(s.attach) + ")");
    check(p1->boundary, "regenerate: the prompt end becomes a boundary (a prompt end is a boundary's kind since 2026-12-11)");
    check(!g1->has_state && !g1->boundary && g1->kv != nullptr,
          "regenerate: the discarded reply's node is cleared when the regenerate mounts above it; its vertex and K/V stay");
    check(s.tree.tip() == p1, "regenerate: the request's captures go under the prompt-end node");
    check(s.capture(CkptPoint::PromptEnd, 40) == nullptr, "regenerate: a capture at the node of attachment is no cut");
    (void) s.end(7);
    CkptVertex* g2 = s.tree.tip();
    check(p1->children.size() == 2 && g2 != g1 && g2->has_state, "regenerate: the fork keeps both replies, the new one's node whole");

    // the prompt end goes when the next request passes it by: the user's message after the new reply mounts that end
    s.request(cat(s.end(0), user_msg(), header()));
    check(s.attach == g2 && g2->boundary, "regenerate: the message after the new reply mounts its end (" + where(s.attach) + ")");
    check(p1->has_state && p1->boundary && p1->kv != nullptr,
          "regenerate: the prompt end above the node of attachment is the boundary and keeps its state");
}

// §9 "切到另一条路径，再切回" and "新会话": two system prompts that part at token 5, each with its own root; a new
// conversation on either mounts its root
void switch_and_return() {
    Sim s;
    Seq a = run(0, 20), b = a;
    for (size_t i = 5; i < b.size(); ++i) b[i] += 1000;
    Seq r1 = cat(a, user_msg(), header());
    s.request(r1);
    CkptVertex* root_a = s.capture(CkptPoint::Root, 20);
    Seq seq_a = s.end(3);                     // 27
    CkptVertex* ga = s.tree.tip();
    Seq r2 = cat(b, user_msg(), header());
    s.request(r2);                            // shares 5 tokens with what is held: no continuation
    check(s.attach == nullptr, "switch: a conversation with no node reads from token 0");
    CkptVertex* root_b = s.capture(CkptPoint::Root, 20);
    check(root_b != nullptr && root_b != root_a && root_b->parent == root_a->parent && root_b->boundary,
          "switch: the second system prompt gets its own root under the tree's root");
    (void) s.end(6);                          // 33
    CkptVertex* gb = s.tree.tip();
    check(root_a->has_state && root_a->boundary && ga->has_state, "switch: leaving path A touches nothing on it");
    Seq r3 = cat(seq_a, tool_msg(), header());
    s.request(r3);
    check(s.attach == ga, "switch: the return to A mounts A's generation end (" + where(s.attach) + ")");
    check(!ga->boundary, "switch: the tool result does not make the generation end it returns through a boundary");
    (void) s.end(2);                          // 35
    check(gb->has_state && root_b->has_state && s.holds(gb, 20), "switch: B's nodes and K/V wait on their path");
    Seq r4 = cat(b, user_msg(), header());
    s.request(r4);
    check(s.attach == root_b, "new conversation: mounts the root of its system prompt (" + where(s.attach) + ")");
    check(ga->has_state, "new conversation: A's generation end waits on its path for the return (it was not on the way)");
}

// §7.2: two idle side paths lose their tails by idle time over rebuild cost; §7.1: the fork's node and what is
// above it stay, and the running request's path is never cut
void pruning_order() {
    Sim s;
    const Seq sys = run(0, 100);
    s.set_clock(0);
    s.request(cat(sys, user_msg(), header()));
    CkptVertex* root = s.capture(CkptPoint::Root, 100);
    Seq seq1 = s.end(4);                      // 112
    CkptVertex* g1 = s.tree.tip();
    // side path S2 from the root: 20 tokens past it, then a reply; used at 100 s
    s.set_clock(100);
    Seq s2 = cat(sys, run(400, 20), header());
    s.request(s2);
    check(s.attach == root, "pruning: side path S2 mounts the root");
    s.capture(CkptPoint::PromptEnd, 120);
    s2 = s.end(4);                            // 128
    // side path S1 from the root: 9 tokens past it, then a reply; used at 1200 s
    s.set_clock(1200);
    Seq s1 = cat(sys, run(300, 9), header());
    s.request(s1);
    s.capture(CkptPoint::PromptEnd, 113);
    s1 = s.end(4);                            // 121
    // back to the main conversation at 1800 s: S2 has been idle 1700 s over 28 cells, S1 600 s over 21
    s.set_clock(1800);
    s.request(cat(seq1, run(112, 2), header()));
    check(s.attach == g1, "pruning: the main conversation mounts its generation end");
    check(s.found(s2) != nullptr && s.found(s2)->pos == 120 && s.found(s1) != nullptr && s.found(s1)->pos == 113,
          "pruning: both side paths are whole before (their prompt ends are found)");
    const int64_t before = s.tree.bytes();
    s.tree.set_budget(before - 1);            // one byte over: one tail goes
    std::vector<CkptTree::PruneInfo> tails;
    check(s.tree.make_room(1, nullptr, [&](const CkptTree::PruneInfo& p) { tails.push_back(p); }),
          "pruning: one tail makes room");
    check(tails.size() == 1 && tails[0].leaf_pos == 128 && tails[0].stop_pos == 100 && tails[0].cells == 28 &&
              tails[0].nodes == 2 && tails[0].bytes == before - s.tree.bytes(),
          "pruning: the tail that went is reported (S2: its leaf at 128 up to the root, 28 cells, 2 nodes)");
    check(s.tree.bytes() < before, "pruning: the tail's bytes are given back (" + std::to_string(before - s.tree.bytes()) + ")");
    check(s.found(s2) == root, "pruning: S2's tail went first (idle 1700 s over 28 cells: 273214)");
    check(s.found(s1) != nullptr && s.found(s1)->pos == 113, "pruning: S1's tail stays (idle 600 s over 21 cells: 128571)");
    check(g1->has_state && g1->kv != nullptr && s.holds(g1, 100), "pruning: the running request's path is whole");
    check(root->has_state && root->boundary && root->kv != nullptr, "pruning: the fork's node keeps its state and K/V");
    s.tree.set_budget(s.tree.bytes() - 1);
    check(s.tree.make_room(1, nullptr) && s.found(s1) == root && s.tree.bytes() <= s.tree.budget(),
          "pruning: S1's tail goes next");
    s.tree.set_budget(s.tree.bytes() - 1);
    check(!s.tree.make_room(1, nullptr) && g1->has_state && root->has_state && s.tree.tip() == g1,
          "pruning: with only the running request's path left nothing goes");
    check(s.dropped == 4, "pruning: the four nodes of the two tails were handed over (" + std::to_string(s.dropped) + ")");
}

// §7.3 without the cap: being a boundary plays no part in the order - a tail the budget lets go may end at one, and a
// boundary itself goes when its score is the worst on the tree.  The root, born a boundary, is still never a tail
void pruning_boundaries() {
    Sim s;
    const Seq sys = run(0, 100);
    s.set_clock(0);
    s.request(cat(sys, user_msg(), header()));
    CkptVertex* root = s.capture(CkptPoint::Root, 100);
    Seq seq1 = s.end(4);                      // 112
    CkptVertex* g1 = s.tree.tip();
    // side path S1 from the root: a reply a user message then a boundary, and the turn after it (used at 200 s)
    s.set_clock(100);
    s.request(cat(sys, run(300, 20), header()));
    s.capture(CkptPoint::PromptEnd, 120);
    Seq sa = s.end(4);                        // 128
    CkptVertex* ga = s.tree.tip();
    s.set_clock(200);
    s.request(cat(sa, user_msg(), header())); // the user's message: ga takes the mark
    check(s.attach == ga && ga->boundary, "boundaries: the message makes S1's reply node a boundary");
    s.capture(CkptPoint::PromptEnd, 136);
    (void) s.end(2);                          // 142
    // side path S2, never a boundary (used at 100 s): 10 tokens past the root, then a reply
    s.set_clock(100);
    Seq s2 = cat(sys, run(400, 10), header());
    s.request(s2);
    s.capture(CkptPoint::PromptEnd, 114);
    s2 = s.end(4);                            // 122
    // back to the main conversation at 400 s.  The scores: S1's tail past the mark, 10 cells idle 200 s (90000);
    // S2's, 22 cells idle 300 s (61363); the boundary node itself, 32 cells idle 200 s (28125) - the score decides
    // nothing, the idle time per cell does
    s.set_clock(400);
    s.request(cat(seq1, run(112, 2), header()));
    check(s.attach == g1, "boundaries: the main conversation mounts its generation end");
    const Seq s_turn = cat(sa, user_msg(), header());
    check(s.found(s2) != nullptr && s.found(s2)->pos == 114 && s.found(s_turn) == ga,
          "boundaries: both side paths are whole before");
    // first to go: S1's tail past the mark - the highest score, a mark notwithstanding
    s.tree.set_budget(s.tree.bytes() - 1);
    check(s.tree.make_room(1, nullptr) && s.node_at(ga, 142) == nullptr && ga->has_state,
          "boundaries: S1's tail past its boundary goes first (its score is the worst)");
    // next: S2's tail, before the boundary - idle per cell decides
    s.tree.set_budget(s.tree.bytes() - 1);
    check(s.tree.make_room(1, nullptr) && s.found(s2) == root && ga->has_state,
          "boundaries: S2's plain tail goes before S1's boundary");
    // then the boundary itself, its subtree gone: a boundary is a tail of its own
    s.tree.set_budget(s.tree.bytes() - 1);
    check(s.tree.make_room(1, nullptr) && s.found(s_turn) == root &&
              s.found(cat(sys, run(300, 20), header())) == root,
          "boundaries: the boundary goes by its score once its subtree has gone");
    check(root->children.size() == 1 && g1->has_state && s.holds(g1, 100),
          "boundaries: the tree is the running request's path under the root");
    s.tree.set_budget(s.tree.bytes() - 1);
    check(!s.tree.make_room(1, nullptr) && root->has_state && root->boundary,
          "boundaries: the root is never a tail, and nothing else goes");
    check(s.dropped == 6, "boundaries: six node states were handed over (" + std::to_string(s.dropped) + ")");
}

// §16, --batch: the last capture of another execution (a slot's request, set_others) is never pruned through while
// it is the tree's, like the running request's own; once the slot gives its chat up its tail goes like any other's;
// and a vertex that is made and leaves again is not left among the others (its pointer would be nowhere)
void other_paths() {
    Sim s;
    const Seq sys = run(0, 100);
    s.set_clock(0);
    s.request(cat(sys, user_msg(), header()));
    CkptVertex* root = s.capture(CkptPoint::Root, 100);
    Seq seq1 = s.end(4);                          // 112
    CkptVertex* g1 = s.tree.tip();
    // a side path S2, whose request went on in a slot: its generation end is the slot's last capture
    s.set_clock(100);
    Seq s2 = cat(sys, run(400, 20), header());
    s.request(s2);
    s.capture(CkptPoint::PromptEnd, 120);
    s2 = s.end(4);                                // 128
    CkptVertex* const slot_tip = s.tree.tip();
    // back to the main conversation: its path is the tree's own tip, the slot's is another execution's
    s.set_clock(1800);
    s.request(cat(seq1, run(112, 2), header()));
    check(s.attach == g1 && s.tree.tip() == g1, "other paths: the main conversation mounts its generation end, and is the tip");
    s.tree.set_others({slot_tip, nullptr});
    const int64_t before = s.tree.bytes();
    s.tree.set_budget(before - 1);
    check(!s.tree.make_room(1, nullptr) && s.tree.bytes() == before, "other paths: with the slot's path kept nothing goes, though S2 is the worst tail");
    check(slot_tip->has_state && slot_tip->kv != nullptr && s.holds(slot_tip, 100) && s.found(s2) != nullptr && s.found(s2)->pos == 120,
          "other paths: the slot's path is whole");
    // the slot gives its chat up: S2's tail goes first (idle 1700 s over 28 cells)
    s.tree.set_others({});
    std::vector<CkptTree::PruneInfo> tails;
    check(s.tree.make_room(1, nullptr, [&](const CkptTree::PruneInfo& p) { tails.push_back(p); }) && tails.size() == 1 &&
              tails[0].leaf_pos == 128 && tails[0].stop_pos == 100 && tails[0].cells == 28,
          "other paths: once nothing holds it, the slot's tail goes, and it goes first");
    check(s.found(s2) == root && g1->has_state, "other paths: the fork's node and the main conversation's path stay");
    // a capture that is made and leaves again (the skip of a fresh vertex) is not left among the others: the tree
    // drops it with the vertex.  (Under ASan a pointer left here is read by the next pruning.)
    const Seq padded = cat(seq1, run(112, 18, 6000));
    CkptVertex* const gone = s.tree.open(g1, 130, ckpt_path_hash(g1->path_hash, padded.data() + 112, 18));
    check(gone != nullptr && !gone->has_state && gone->kv == nullptr, "other paths: a fresh vertex under the generation end");
    s.tree.set_others({gone});
    s.tree.close(gone);
    s.tree.set_budget(s.tree.bytes() - 1);
    check(!s.tree.make_room(1, nullptr), "other paths: the vertex that left is nobody's path: nothing else goes");
    s.tree.set_others({});
    s.tree.set_budget(s.tree.bytes());
    s.tree.touch_path(nullptr);
    s.tree.touch_path(g1);
    check(g1->has_state && s.tree.tip() == g1 && root->has_state, "other paths: a use of a path is nothing to the tree's shape");
}

// §3.1: four kinds of capture, and the dump's point code of each (§12.6: the webui reads the number; the think end's 4
// is gone with the think end and is not reused)
void point_codes() {
    check((int) CkptPoint::Root == 0 && (int) CkptPoint::PromptEnd == 1 && (int) CkptPoint::GenerationEnd == 2 &&
              (int) CkptPoint::Abort == 3,
          "codes: root 0, prompt end 1, generation end 2, a stopped request 3");
    Sim s;
    Seq r = run(0, 36);
    s.request(r);
    CkptVertex* root = s.capture(CkptPoint::Root, 30);
    CkptVertex* p = s.capture(CkptPoint::PromptEnd, 32);
    CkptVertex* a = s.capture(CkptPoint::Abort, 33);
    (void) s.end(4);                                   // 40: the generation end over the stopped position
    CkptVertex* g = s.tree.tip();
    std::vector<std::string> f;
    std::string w;
    for (std::istringstream in(s.tree.structure_dump()); in >> w;) f.push_back(w);
    auto code_at = [&](int64_t pos) -> long long {
        for (size_t i = 10; i + 7 < f.size(); i += 8)
            if (std::atoll(f[i + 3].c_str()) == pos) return std::atoll(f[i + 2].c_str());
        return -1;
    };
    check(root && p && a && g && code_at(30) == 0 && code_at(32) == 1 && code_at(33) == 3 && code_at(40) == 2,
          "codes: the dump carries each capture's code");
    bool within = f.size() == 10 + 8 * 4 + 2;             // the records, then `img 0`
    for (size_t i = 10; i + 7 < f.size() && f[i] != "img"; i += 8)
        within = within && std::atoll(f[i + 2].c_str()) >= 0 && std::atoll(f[i + 2].c_str()) <= 3;
    check(within, "codes: four records, none of a kind the tree no longer captures (" + std::to_string(f.size()) + ")");
}

// §8: a node's pictures are part of its identity
void pictures() {
    Sim s;
    Seq r = run(0, 60);
    s.request(r);
    CkptVertex* v = s.capture(CkptPoint::Root, 46);
    v->state.imgs = {{30, 111}};
    const std::vector<ConversationImageKey> pic{{30, 111}};
    check(s.tree.find(r.data(), r.size(), pic, 59, true, 0) == v, "pictures: the same picture matches");
    const std::vector<ConversationImageKey> other{{30, 222}};
    check(s.tree.find(r.data(), r.size(), other, 59, true, 0) == nullptr,
          "pictures: the same tokens with other picture embeddings do not match (#2228)");
    const std::vector<ConversationImageKey> more{{30, 111}, {44, 333}};
    check(s.tree.find(r.data(), r.size(), more, 59, true, 0) == nullptr,
          "pictures: a picture below the node's position the node never saw does not match");
    const std::vector<ConversationImageKey> later{{30, 111}, {50, 333}};
    check(s.tree.find(r.data(), r.size(), later, 59, true, 0) == v,
          "pictures: a picture past the node's position is not the node's to compare");
    check(s.tree.find(r.data(), r.size(), pic, 40, true, 0) == nullptr, "pictures: a node past the limit is no candidate");
    check(s.tree.find(r.data(), r.size(), pic, 59, false, 0) == nullptr,
          "pictures: another control vector is another conversation");
    // ... and of what OPENS a vertex (the review of 2026-12-08 found the hole): a capture over cells read with other
    // pictures took the vertex that was there - the same tokens, position and parent - and with that vertex's state
    // gone (a plain node's goes when a request arrives above it; its K/V stays) the other pictures' state then sat
    // on the first pictures' K/V.  A picture's tokens are placeholders, so the tokens alone cannot tell the two apart
    Sim h;
    h.request(r, pic);
    CkptVertex* first = h.capture(CkptPoint::PromptEnd, 56, pic);
    check(first != nullptr && first->state.imgs == pic, "pictures: a capture keeps the pictures its cells were read with");
    h.tree.clear(first);
    h.request(r, other);
    check(h.attach == nullptr, "pictures: the other picture's request mounts nothing and reads from token 0");
    CkptVertex* second = h.capture(CkptPoint::PromptEnd, 56, other);
    check(second != nullptr && second != first,
          "pictures: the same tokens and position read with another picture open another vertex");
    check(second != nullptr && second->has_state && second->state.imgs == other && second->kv != nullptr,
          "pictures: the other picture's capture is whole, on its own vertex");
    check(!first->has_state && first->kv != nullptr, "pictures: the first picture's vertex is as it was: no state, its K/V");
    check(second != nullptr && h.tree.find(r.data(), r.size(), other, 59, true, 0) == second,
          "pictures: the other picture's next request finds its own vertex");
    check(h.tree.open(h.tree.root(), 56, first->path_hash, true, 0, ckpt_img_sig(pic, 56)) == first,
          "pictures: a capture over the first picture's cells opens the first vertex");
}

// the hash the vertices are filed under is the request's prefix hash at their position
void hashes() {
    Sim s;
    Seq r = run(0, 64);
    s.request(r);
    CkptVertex* a = s.capture(CkptPoint::Root, 10);
    CkptVertex* b = s.capture(CkptPoint::PromptEnd, 60);
    check(a->path_hash == ckpt_path_hash(kCkptHashSeed, r.data(), 10), "hash: the root's is the prefix hash at 10");
    check(b->path_hash == ckpt_path_hash(kCkptHashSeed, r.data(), 60), "hash: the next capture's is the prefix hash at 60");
    check(s.found(r) == b, "hash: the deepest node under the limit is found");
    Seq other = r;
    other[59] += 1;
    check(s.found(other) == a, "hash: one token of difference falls back to the root");
    check(s.tree.find(r.data(), r.size(), {}, 10, true, 0) == a, "hash: the limit is inclusive");
}

// §3.1 "中止位置" (§12.5 "请求被中止"), the three stops the machine runs met (§15.3).  A prefill stopped exactly
// where it is captures at the stop, and the retry goes on from there.  Neither a stopped position nor a prompt end
// takes the mark: both live for the one request past their own.  A stop inside a chunk captures nothing, and the
// retry mounts the node it reaches.
void stopped_requests() {
    Sim s;
    Seq r = run(0, 36);                       // the prompt: 36 tokens, its root at 30
    s.request(r);
    (void) s.capture(CkptPoint::Root, 30);
    CkptVertex* p = s.capture(CkptPoint::PromptEnd, 32);
    CkptVertex* a = s.capture(CkptPoint::Abort, 33);   // stopped between two windows, one token past the prompt end
    check(a != nullptr && a->pos == 33 && !a->boundary && a->has_state && a->kv != nullptr,
          "stopped: a stop where the state is exact makes an plain node with the K/V since the last capture");
    check(s.holds(a, 32) && s.holds(a, 30), "stopped: the stopped path's K/V is whole from the root");
    s.held = Seq(r.begin(), r.begin() + 33);  // the session is exactly at the stop
    s.request(r);                             // the retry: the same prompt
    check(s.attach == a, "stopped: the retry continues the session's end from the stopped node (" + where(s.attach) + ")");
    check(!a->boundary, "stopped: a stopped position never becomes a boundary");
    check(!p->has_state && p->kv != nullptr, "stopped: the plain prompt end above it is cleared, its K/V stays");
    (void) s.end(4);                          // 40
    Seq b = cat(run(0, 30), run(900, 5));     // another conversation: the session moves elsewhere
    s.request(b);
    (void) s.end(3);
    s.request(r);                             // the same prompt once more, still without its reply
    check(s.attach == a, "stopped: with the session elsewhere the prompt mounts the stopped node again (" + where(s.attach) + ")");

    // a stop on the chunk's end, where the prompt end was just captured: the capture is no cut
    Sim t;
    Seq q = run(200, 36);
    t.request(q);
    CkptVertex* root = t.capture(CkptPoint::Root, 30);
    CkptVertex* pe = t.capture(CkptPoint::PromptEnd, 32);
    check(t.capture(CkptPoint::Abort, 32) == nullptr && t.tree.stats().nodes == 2,
          "stopped on a node: the capture at the stop is no cut, the tree keeps its two nodes");
    t.held = Seq(q.begin(), q.begin() + 32);
    t.request(q);
    check(t.attach == pe && pe->boundary && root->boundary,
          "stopped on a node: the retry continues the session's end from the prompt end, which becomes the boundary of "
          "a prompt without a tool round (" + where(t.attach) + ")");

    // a stop inside a chunk (S7a): nothing is captured and the session holds nothing the retry can continue
    Sim u;
    Seq w = run(300, 36);
    u.request(w);
    CkptVertex* root2 = u.capture(CkptPoint::Root, 30);
    u.request(w);
    check(u.attach == root2 && u.tree.stats().nodes == 1,
          "stopped inside a chunk: no node for the stop, the retry mounts the root it reaches (" + where(u.attach) + ")");
}

// #879, and a capture that never completes
void clearing() {
    Sim s;
    Seq r = run(0, 64);
    s.request(r);
    s.capture(CkptPoint::Root, 10);
    (void) s.end(5);
    s.tree.clear_all();
    check(s.dropped == 2 && s.tree.bytes() == 0 && s.tree.tip() == nullptr && s.tree.stats().vertices == 0,
          "clearing: every node's state is handed over and nothing is left");
    check(s.found(r) == nullptr, "clearing: nothing is found after");
    s.tree.on_request(nullptr, true, false);
    CkptVertex* bare = s.tree.open(s.tree.root(), 20, ckpt_path_hash(kCkptHashSeed, r.data(), 20));
    s.tree.set_tip(bare);
    s.tree.close(bare);
    check(s.tree.tip() == nullptr && s.tree.stats().vertices == 0, "clearing: a vertex without its capture leaves again");
    check(s.tree.open(s.tree.root(), 0, 1) == nullptr, "clearing: no vertex at the tree root's own position");
}

// The serve module's write-back (the design document's §18.9) fills a branch's host bytes off the request's path: the
// tree says so before a pruning or a flush frees any K/V - while every branch is still there to be waited for - and
// only when K/V goes; and `holds` tells an image of the pool whether the vertex it is bound to is still the tree's
// (a pruned vertex's address is compared, never read)
void before_kv_free() {
    Sim s;
    const Seq sys = run(0, 100);
    s.set_clock(0);
    s.request(cat(sys, user_msg(), header()));
    CkptVertex* root = s.capture(CkptPoint::Root, 100);
    Seq seq1 = s.end(4);                      // 112
    CkptVertex* g1 = s.tree.tip();
    s.set_clock(100);
    Seq s2 = cat(sys, run(400, 20), header());
    s.request(s2);
    s.capture(CkptPoint::PromptEnd, 120);
    s2 = s.end(4);                            // 128
    CkptVertex* const leaf = s.tree.tip();    // S2's generation end, over S2's prompt end: a tail of two branches
    CkptVertex* const p2 = s.node_at(leaf, 120);
    s.set_clock(1800);
    s.request(cat(seq1, run(112, 2), header()));   // back to the main conversation: S2 is idle 1700 s over 28 cells
    check(s.tree.holds(root) && s.tree.holds(g1) && s.tree.holds(leaf) && s.tree.holds(p2) && !s.tree.holds(nullptr) &&
              !s.tree.holds(reinterpret_cast<const CkptVertex*>(&s)),
          "before the K/V goes: the tree's vertices are held, and neither null nor another object's address is");
    int calls = 0;
    std::vector<std::string> seen;   // per call: the bytes counted then, and whether the branches were still held
    const auto held = [&](std::initializer_list<CkptVertex*> vs) {
        std::string out;
        for (const CkptVertex* v : vs) out += v != nullptr && v->kv != nullptr ? "1" : "0";
        return out;
    };
    s.tree.set_before_kv_free([&] {
        ++calls;
        seen.push_back(std::to_string(s.tree.bytes()) + " " + held({root, g1, leaf, p2}));
    });
    const int64_t before = s.tree.bytes();
    s.tree.set_budget(before - 1);            // one byte over: S2's tail goes
    check(s.tree.make_room(1, nullptr, nullptr) && calls == 1 && seen == std::vector<std::string>{std::to_string(before) + " 1111"},
          "before the K/V goes: one call for the one tail, and every branch is still the tree's when it comes");
    check(!s.tree.holds(leaf) && !s.tree.holds(p2) && s.tree.holds(g1) && s.tree.holds(root) && s.tree.bytes() < before,
          "before the K/V goes: the tail went after the call");
    // a flush (#879): one call, the branches all held then
    const int64_t rest = s.tree.bytes();
    s.tree.clear_all();
    check(calls == 2 && seen.back() == std::to_string(rest) + " 1100" && !s.tree.holds(root) && !s.tree.holds(g1) &&
              s.tree.stats().vertices == 0 && s.tree.bytes() == 0,
          "before the K/V goes: the flush says so once, with its branches held");
    // no K/V to free, no call
    s.tree.on_request(nullptr, true, false);
    CkptVertex* const bare = s.tree.open(s.tree.root(), 20, ckpt_path_hash(kCkptHashSeed, sys.data(), 20));
    s.tree.set_tip(bare);
    s.tree.set_budget(0);
    check(!s.tree.make_room(1, nullptr, nullptr) && calls == 2, "before the K/V goes: nothing with K/V to free, no call");
    s.tree.clear_all();
    check(calls == 2 && !s.tree.holds(bare), "before the K/V goes: a bare vertex's going is not said");
    s.tree.set_before_kv_free(nullptr);
}

// §12.6 step 3's structure dump: the shape the webui draws
void dumping() {
    Sim u;
    const std::string empty = u.tree.structure_dump();
    check(empty.rfind("structure v2 now ", 0) == 0 && empty.find(" tip -1 n 0 img 0") != std::string::npos,
          "dumping: an empty tree dumps its header and nothing else");

    Sim s;
    s.set_clock(1000);
    Seq q = run(0, 64);
    s.request(q);                        // cold: the tree has nothing yet
    CkptVertex* const root = s.capture(CkptPoint::Root, 30);
    const Seq full = s.end(6);           // the reply's 6 tokens: the generation-end capture under the root
    Seq q2 = cat(full, user_msg(), header());
    s.request(q2);                       // the user's next message arrives at the generation-end and marks it
    check(root != nullptr, "dumping: the root capture is there");
    s.set_clock(1600);
    const std::string d = s.tree.structure_dump();

    struct Rec { int64_t id, par, point, pos, flags, bytes; double idle; int64_t tag; };
    std::vector<Rec> recs;
    std::vector<std::string> f;
    {
        std::istringstream in(d);
        std::string w;
        while (in >> w) f.push_back(w);
    }
    size_t imgAt = f.size();
    for (size_t i = 10; i + 7 < f.size() && f[i] != "img"; i += 8)
        recs.push_back({std::atoll(f[i].c_str()), std::atoll(f[i + 1].c_str()), std::atoll(f[i + 2].c_str()),
                        std::atoll(f[i + 3].c_str()), std::atoll(f[i + 4].c_str()), std::atoll(f[i + 5].c_str()),
                        std::atof(f[i + 6].c_str()), std::atoll(f[i + 7].c_str())});
    for (size_t i = 10; i < f.size(); ++i)
        if (f[i] == "img") { imgAt = i; break; }
    const size_t n = f.size() >= 10 ? (size_t) std::atoll(f[9].c_str()) : 0;
    check(f.size() >= 10 && f[0] == "structure" && f[1] == "v2" && f[2] == "now" && f[4] == "rate" && f[6] == "tip" &&
              f[8] == "n",
          "dumping: the header's fields are in order");
    check(imgAt < f.size() && f[imgAt] == "img" && f[imgAt + 1] == "0" && f.size() == imgAt + 2 &&
              n == s.tree.stats().vertices,
          "dumping: one record of 8 numbers per vertex and no mirrors on a plain tree (" + std::to_string(f.size()) +
          " fields, " + std::to_string(n) +
          " vertices)");
    auto by_pos = [&](int64_t p) -> const Rec* {
        for (const Rec& r : recs)
            if (r.pos == p) return &r;
        return nullptr;
    };
    const Rec* root_rec = by_pos(30);
    const Rec* gen_rec = by_pos(70);
    check(root_rec && root_rec->par == -1 && root_rec->point == 0 && root_rec->flags == 1 && root_rec->bytes > 0 &&
              root_rec->tag == 0,
          "dumping: the root's record: parent -1, point root, a state, K/V bytes, no ring tag without a ring");
    check(gen_rec && root_rec && gen_rec->par == root_rec->id && gen_rec->point == 2 && gen_rec->flags == 1,
          "dumping: the generation-end hangs under the root and keeps the state the capture gave it");
    check(f.size() >= 10 && gen_rec && f[7] == std::to_string(gen_rec->id),
          "dumping: the tip is the generation-end vertex");
    bool idle_ok = !recs.empty();
    for (const Rec& r : recs)
        idle_ok = idle_ok && r.idle >= 599.0 && r.idle <= 601.0;
    check(idle_ok, "dumping: idle counts from the tree's clock (600 s since the last touch)");
    // --batch: the slots' tips (set_others) ride in the dump between `tip` and `n`, comma-separated, so the webui can
    // light their paths as live too; with no slot holding a conversation the field is not there at all
    s.tree.set_others({root});
    check(s.tree.structure_dump().find(" others " + std::to_string(root_rec->id) + " n ") != std::string::npos,
          "dumping: a batch slot's tip rides in the dump's others field");
    s.tree.set_others({root, s.tree.tip()});
    check(s.tree.structure_dump().find(" others " + std::to_string(root_rec->id) + ",") != std::string::npos,
          "dumping: two slots' tips, comma-separated");
    s.tree.set_others({});
    check(s.tree.structure_dump().find(" others ") == std::string::npos,
          "dumping: no slot holds a conversation: no others field");
}
}  // namespace

int main() {
    last_round_tool();
    agent_loop();
    agent_loop_with_a_seam();
    seam_edit_mounts_the_prompt_end_again();
    agent_loop_with_reminders();
    edit_earlier_message();
    segment_stops_at_boundary();
    regenerate();
    switch_and_return();
    pruning_order();
    pruning_boundaries();
    other_paths();
    point_codes();
    pictures();
    hashes();
    clearing();
    before_kv_free();
    stopped_requests();
    dumping();
    std::printf("ckpt_tree_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
