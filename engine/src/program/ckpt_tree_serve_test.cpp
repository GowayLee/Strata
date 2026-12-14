// ckpt-tree v2's serve side (include/strata/program/ckpt_tree_serve.hpp) on a fake host: where a request starts (§5
// step 1, with a batch slot deeper than the session), what a mount writes (§6), the captures and their skips (§3),
// the resident path, #879's clearing, --batch's contexts (§16: a slot's last capture is never pruned through while
// the slot holds its conversation, and the generation end of a request that ended in a slot is taken from the slot's
// session).  The lines the actions write are checked for what they say; terminal/serve/test_ckpt_tree.py reads this
// test's lines (STRATA_CKPT_SERVE_TEST_LINES=FILE writes them out, the startup line first) with the serve
// layer's parser.
#include "strata/program/ckpt_tree_serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <regex>
#include <string>
#include <utility>
#include <vector>

using namespace strata::core;
using namespace strata::program::ckpt_serve;
using Seq = std::vector<int32_t>;
using Imgs = std::vector<ConversationImageKey>;

namespace {
int checks = 0, failures = 0;
std::vector<std::string> all_lines;   // everything the module under test wrote, every rig's

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what.c_str()); }
}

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
template <typename... Rest>
Seq cat(const Seq& a, const Seq& b, const Rest&... rest) {
    return cat(cat(a, b), rest...);
}
constexpr int32_t kTurn = 248045, kToolRole = 13766, kUserRole = 846, kAsstRole = 6789, kThink = 248068;
Seq header() { return {kTurn, kAsstRole, 90, kThink}; }   // <|im_start|>assistant\n<think>
Seq user_msg() { return {kTurn, kUserRole, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83}; }
Seq tool_msg() { return {kTurn, kToolRole, 80, 81, 82, 83}; }
// a chat's first prompt, 50 tokens: ten of system prompt, the system's own turn (at 10), ten more, the user's turn
// (at 30: the root), its message of fourteen tokens and the generation header.  `base` tells chats apart
Seq first_prompt(int32_t base) {
    return cat(run(0, 10, base), Seq{kTurn, 8678, 1, 1, 1, 1, 1, 1, 1, 1}, run(20, 10, base), user_msg(), header());
}
std::vector<int64_t> wide(const Seq& v) { return std::vector<int64_t>(v.begin(), v.end()); }   // the serve loop's ids
Seq with_reply(const Seq& p, size_t gen, int32_t base) { return cat(p, run((int64_t) p.size(), gen, base + 7000)); }

// A line with its timings taken out, or as a tree dump: the rest is compared for what it says
std::string skeleton(std::string s) {
    static const std::regex number("[0-9]+\\.[0-9]+");
    if (s.rfind("strata serve: ckpt tree: structure v2 now ", 0) == 0) return "strata serve: ckpt tree: structure\n";
    return std::regex_replace(s, number, "#");
}

// The sessions are not read by the module: a buffer stands in for each
struct FakeSession {
    alignas(64) unsigned char pad[256] {};
    SessionState& ss() { return *reinterpret_cast<SessionState*>(pad); }
};

// What the actions need, with nothing behind it
struct FakeHost {
    size_t state_bytes = 1024;
    bool room = true;                       // admit: the RAM floor
    bool kv_ok = true;                      // kv_save
    bool unwell = false;                    // survivable: a failed copy on an unwell GPU
    Restore restore = Restore::ok;
    bool verify_kv = true, verify_state = true;
    int takes = 0, gives = 0, topups = 0, syncs = 0;
    int64_t moved_from = -1, moved_upto = -1;   // what the last mount's copy was asked for

    bool sync() {
        ++syncs;
        return true;
    }
    bool save(ConversationCheckpoint& c, SessionState&) {
        c.gdn.assign(3, 1);
        return true;
    }
    ConversationCheckpoint take() {
        ++takes;
        return ConversationCheckpoint{};
    }
    void give(ConversationCheckpoint&&) { ++gives; }
    void topup() { ++topups; }
    bool admit(uint64_t) { return room; }
    size_t kv_bytes(SessionState&, const QsaState*, int64_t cells, std::string&) { return (size_t) cells * 16 + sizeof(ConversationKv); }
    bool kv_save(ConversationKvRange& kv, SessionState&, const QsaState*, int64_t from, int64_t upto, std::string& why) {
        if (!kv_ok) {
            why = "the K/V pool has no pages for it";
            return false;
        }
        kv.cell_lo = from;
        kv.cell_hi = upto;
        kv.layers.resize(1);
        kv.layers[0].k.resize((size_t) (upto - from) * 16);
        return true;
    }
    bool survivable() { return !unwell; }
    Restore kv_restore(const std::vector<const ConversationKvRange*>&, SessionState&, const QsaState*, int64_t from, int64_t upto,
                       std::string& why) {
        moved_from = from;
        moved_upto = upto;
        if (restore != Restore::ok) why = restore == Restore::invalid ? "its layout is not the session's" : "the copy did not go";
        return restore;
    }
    bool state_restore(const ConversationCheckpoint&, SessionState&) { return true; }
    bool kv_verify(const std::vector<const ConversationKvRange*>& path, SessionState&, const QsaState*, int64_t, int64_t,
                   int64_t& cells, int64_t& rows, std::string& why) {
        cells = 5;
        rows = 2;
        if (!verify_kv) why = "cell 48 of layer 0 differs";
        return verify_kv;
    }
    bool state_verify(const ConversationCheckpoint&, SessionState&, std::string& why) {
        if (!verify_state) why = "the GDN state of layer 3 differs";
        return verify_state;
    }
};

// One serve loop: the module, its host, the main session and two slots'
struct Rig {
    FakeHost host;
    FakeSession main_ss;
    FakeSession slot_ss[2];
    Config cfg;
    CkptServe serve;
    std::vector<std::string> written;   // what the module wrote since this rig was made

    static Config make_config(int64_t budget, bool verify) {
        Config c;
        c.budget_bytes = budget;
        c.verify = verify;
        c.root_min = 20;   // (the prompts here are short: their system block is 30 tokens)
        c.spec = std::to_string(budget >> 20);
        return c;
    }
    explicit Rig(int64_t budget = 1ll << 30, bool verify = false)
        : cfg(make_config(budget, verify)),
          serve(cfg, [this](const std::string& s) { written.push_back(s); all_lines.push_back(s); }) {}
    void set_main() {
        serve.main().ss = &main_ss.ss();
        serve.main().draft = nullptr;
    }
    /// The lines since `from`, as skeletons
    std::vector<std::string> since(size_t from) const {
        std::vector<std::string> v;
        for (size_t i = from; i < written.size(); ++i) v.push_back(skeleton(written[i]));
        return v;
    }
    /// Every line since `from` is `want`'s, in order
    bool lines_are(size_t from, const std::vector<std::string>& want) const {
        const std::vector<std::string> got = since(from);
        bool ok = got.size() == want.size();
        if (!ok) std::fprintf(stderr, "     %zu lines, %zu wanted\n", got.size(), want.size());
        for (size_t i = 0; i < got.size() && i < want.size(); ++i)
            if (got[i] != want[i]) {
                ok = false;
                std::fprintf(stderr, "     line %zu:\n  got   %s  want  %s", i, got[i].c_str(), want[i].c_str());
            }
        return ok;
    }
    /// Some line since this rig was made has `part` in it (a skeleton: `#` is a timing)
    bool says(const std::string& part) const {
        for (size_t i = 0; i < written.size(); ++i)
            if (skeleton(written[i]).find(part) != std::string::npos) return true;
        return false;
    }
};

const std::string kStructure = "strata serve: ckpt tree: structure\n";
const std::string kTree = "strata serve: ckpt tree: ";

// A request's prompt read on the main context from token 0: the arrival, the root (at 30), the prompt end
struct Read {
    CkptVertex *root = nullptr, *tail = nullptr;
};
Read read_from_zero(Rig& r, const Seq& p) {
    Read x;
    const Arrival a = r.serve.arrive(p, {}, false, {}, {}, true, true, 0);
    check(a.resume == 0 && !a.from_live && a.node == nullptr && a.common == 0, "read from token 0: nothing is reused");
    x.root = r.serve.capture(r.host, r.serve.main(), CkptPoint::Root, 30, p, {});
    x.tail = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, (int64_t) p.size() - 4, p, {});
    return x;
}
std::string capture_line(const std::string& tag, const std::string& what, const std::string& tree) {
    return "strata serve: ckpt tree" + tag + ": captured " + what + " in # ms: sync #, state #, K/V #; tree: " + tree + "\n";
}

// ---- the first request: the captures under each other, the lines, a capture of a vertex that has it all
void first_request() {
    Rig r;
    r.set_main();
    const Seq p1 = first_prompt(100);
    const size_t l0 = r.written.size();
    const Read x = read_from_zero(r, p1);
    const Seq live1 = with_reply(p1, 20, 100);
    CkptVertex* const g1 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
    r.serve.resident(70);
    check(x.root != nullptr && x.root->parent == r.serve.tree().root() && x.root->pos == 30 && x.root->boundary &&
              x.root->point == CkptPoint::Root,
          "first request: the root hangs under the tree's own and starts as the boundary");
    check(x.tail != nullptr && x.tail->parent == x.root && x.tail->pos == 46 && !x.tail->boundary &&
              x.tail->point == CkptPoint::PromptEnd,
          "first request: the prompt end hangs under the root, four tokens before the end, and is plain");
    check(g1 != nullptr && g1->parent == x.tail && g1->pos == 70 && g1->has_state && g1->kv != nullptr &&
              g1->state.ids == live1 && g1->kv->cell_lo == 46 && g1->kv->cell_hi == 70 && g1->state.imgs.empty() &&
              g1->point == CkptPoint::GenerationEnd && !g1->boundary,
          "first request: the generation end hangs under the prompt end with the reply's tokens and the branch's cells, and is not a boundary yet");
    check(r.serve.tree().tip() == g1 && r.serve.main().tip == g1 && r.serve.resident_end() == g1 && r.serve.resident_valid() == 70,
          "first request: the tip is the generation end, and the resident path is the session's end");
    check(r.host.takes == 3 && r.host.topups == 3 && r.host.syncs == 3 && r.host.gives == 0, "first request: three states taken, each after a sync, three top-ups");
    check(r.lines_are(l0,
                      {
                          kTree + "a request of 50 tokens mounts nothing: read from token 0 (reused 0; the cells agree to 0); 0 nodes cleared; "
                          "tree: 0 vertices, 0 nodes, 0 MiB\n",
                          kStructure,
                          capture_line("", "the root at 30 (K/V of the branch, the state)", "1 vertices, 1 nodes, 0 MiB"),
                          kStructure,
                          capture_line("", "the prompt end at 46 (K/V of the branch, the state)", "2 vertices, 2 nodes, 0 MiB"),
                          kStructure,
                          capture_line("", "the generation end at 70 (K/V of the branch, the state)", "3 vertices, 3 nodes, 0 MiB"),
                          kStructure,
                      }),
          "first request: the lines");
    // a capture that is not past the context's last one, or past the tokens, is nothing
    check(r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {}) == nullptr &&
              r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 80, live1, {}) == nullptr &&
              r.written.size() == l0 + 8,
          "first request: no capture at or behind the last one, nor past the tokens, and no line");
    // the reply is discarded and read again (the request mounts the prompt end): the vertex at the generation end is
    // there, with its state and its K/V - nothing is copied
    r.serve.main().tip = x.tail;
    r.serve.tree().set_tip(x.tail);
    check(r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {}) == g1 && r.host.takes == 3 && r.host.syncs == 3 &&
              r.serve.main().tip == g1 && r.lines_are(l0 + 8,
                          {
                              capture_line("", "the generation end at 70 (no new K/V (it was there))", "3 vertices, 3 nodes, 0 MiB"),
                              kStructure,
                          }),
          "first request: a capture of a vertex that has it all copies nothing, and takes the context on to it");
}

// ---- the next turns: the session's end, a tool result (no boundary), a user's message (a boundary), the plain nodes
// above the mount go
void the_next_turns() {
    Rig r;
    r.set_main();
    const Seq p1 = first_prompt(100);
    const Read x = read_from_zero(r, p1);
    const Seq live1 = with_reply(p1, 20, 100);
    CkptVertex* const g1 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
    r.serve.resident(70);

    // a tool result: the request goes on from the session's end; the plain node above it loses its state
    const Seq p2 = cat(live1, tool_msg(), header());
    size_t l = r.written.size();
    const Arrival a2 = r.serve.arrive(p2, {}, true, live1, {}, true, true, 0);
    check(a2.from_live && a2.resume == 70 && a2.common == 70 && a2.node == g1, "tool result: the session's end, the generation end its node");
    check(r.serve.tree().tip() == g1 && !g1->boundary && !x.tail->has_state && x.tail->kv != nullptr,
          "tool result: the generation end does not become a boundary; the prompt end above it is cleared to its vertex and K/V");
    check(r.lines_are(l,
                      {
                          "strata serve: ckpt tree: a request of 80 tokens mounts the session's end (reused 70; the cells agree to 70); "
                          "1 node cleared; a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n",
                          kStructure,
                      }),
          "tool result: the line");
    CkptVertex* const p_2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 76, p2, {});
    const Seq live2 = with_reply(p2, 10, 100);
    CkptVertex* const g2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 90, live2, {});
    r.serve.resident(90);
    check(p_2->parent == g1 && g2->parent == p_2, "tool result: this turn's captures hang under the generation end before them");

    // a user's message: the generation end it goes on from becomes a boundary, and the plain nodes above it lose
    // their states (their vertices and K/V stay)
    const Seq p3 = cat(live2, user_msg(), header());
    l = r.written.size();
    const Arrival a3 = r.serve.arrive(p3, {}, true, live2, {}, true, true, 0);
    check(a3.from_live && a3.resume == 90 && a3.node == g2, "user message: the session's end");
    check(g2->boundary && !g1->boundary, "user message: the generation end becomes a boundary, the one before it does not");
    check(!p_2->has_state && p_2->kv != nullptr && !g1->has_state && g1->kv != nullptr && x.root->has_state && g2->has_state,
          "user message: the two plain nodes above the mount are cleared to their vertices and K/V; the root and the mount keep their states");
    check(r.lines_are(l,
                      {
                          "strata serve: ckpt tree: a request of 110 tokens mounts the session's end (reused 90; the cells agree to 90); "
                          "2 nodes cleared; tree: 5 vertices, 2 nodes, 0 MiB\n",
                          kStructure,
                      }),
          "user message: the line counts the two plain nodes cleared");
}

// ---- a request that mounts a node: what the line says of the cells' agreement, what was copied, the ways it fails,
// and the check
void mounts() {
    const Seq p1 = first_prompt(100);
    const Seq live1 = with_reply(p1, 20, 100);
    const Seq p2 = cat(live1, tool_msg(), header());   // 80 tokens: a node at 70 starts it
    const auto tree_with = [&](Rig& r) {
        r.set_main();
        read_from_zero(r, p1);
        r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
    };
    const std::string arrival = "strata serve: ckpt tree: a request of 80 tokens mounts a node (reused 70; the cells agree to ";
    const std::string moved = " of the host tree where the cells did not hold it, the state with it\n";
    {
        // the session held another chat from its first token on: every cell of the branch is copied
        Rig r;
        tree_with(r);
        r.serve.resident(60);
        const Seq other = run(0, 60, 7);
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, true, other, {}, true, true, 0);
        std::string err;
        check(r.serve.mount(r.host, a, err) == Mount::mounted && a.node != nullptr && a.node->pos == 70 && a.common == 0,
              "mount: another chat in the session: mounted from token 70");
        check(r.host.moved_from == 0 && r.host.moved_upto == 70 && err.empty(), "mount: the K/V of [0, 70) was asked for");
        check(r.lines_are(l, {arrival + "0); 1 node cleared; a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n",
                             kStructure, kTree + "mounted the node at 70 in # ms: the K/V of [0, 70) (the cells agreed to 0) from 3 branches" + moved}),
              "mount: the lines");
    }
    {
        // the session held this chat's first 20 tokens and another chat after them: the cells agree to 20, and the
        // copy starts at the page they stop agreeing in
        Rig r;
        tree_with(r);
        r.serve.resident(60);
        const Seq half = cat(Seq(p1.begin(), p1.begin() + 20), run(20, 40, 7));
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, true, half, {}, true, true, 0);
        std::string err;
        r.serve.mount(r.host, a, err);
        check(a.common == 20 && r.host.moved_from == 20 && r.host.moved_upto == 70, "mount: the copy is asked for from the first page the cells did not hold");
        check(r.lines_are(l, {arrival + "20); 1 node cleared; a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n",
                             kStructure,
                             kTree + "mounted the node at 70 in # ms: the K/V of [20, 70) (the cells agreed to 20) from 3 branches" + moved}),
              "mount: the lines");
    }
    {
        // a stopped read left the cells exact to 10 tokens only
        Rig r;
        tree_with(r);
        const size_t l0 = r.written.size();
        r.serve.stopped_read(10);
        check(r.lines_are(l0, {kTree + "the stopped read leaves the cells of this prompt's first 10 tokens\n"}),
              "a stopped read: its line");
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, false, live1, {}, true, true, 0);
        std::string err;
        r.serve.mount(r.host, a, err);
        check(!a.from_live && a.common == 10 && r.host.moved_from == 10 && r.host.moved_upto == 70,
              "mount: the agreement ends at what the cells really hold (a page back)");
        check(r.lines_are(l, {arrival + "10); 1 node cleared; a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n",
                             kStructure, kTree + "mounted the node at 70 in # ms: the K/V of [8, 70) (the cells agreed to 10) from 3 branches" + moved}),
              "mount: the lines");
    }
    {
        // the cells hold the whole node: only the state goes back
        Rig r;
        tree_with(r);
        r.serve.resident(70);
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, false, live1, {}, true, true, 0);
        std::string err;
        r.serve.mount(r.host, a, err);
        check(a.node != nullptr && a.node->pos == 70 && a.common == 70 && r.host.moved_from == 70 && r.host.moved_upto == 70,
              "mount: the cells agree to the node: the copy is asked for nothing");
        check(r.lines_are(l, {arrival + "70); 1 node cleared; a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n",
                             kStructure, kTree + "mounted the node at 70 in # ms: the state with it (the cells agreed to 70: no K/V was moved)\n"}),
              "mount: the lines");
    }
    {
        // the node's layout is not the session's: nothing is written, and the request is read from token 0
        Rig r;
        tree_with(r);
        r.host.restore = Restore::invalid;
        r.serve.resident(60);
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        check(r.serve.mount(r.host, a, err) == Mount::invalid && err.empty(), "mount: an invalid layout says so and leaves the request nothing");
        r.serve.unmount();
        check(r.serve.main().tip == nullptr && r.serve.tree().tip() == nullptr, "mount: unmounted, the tip is none");
        check(r.lines_are(l, {arrival + "0); 1 node cleared; a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n",
                             kStructure,
                             kTree + "the node at 70 cannot be mounted (its layout is not the session's): nothing was written, the prompt is "
                             "read from token 0\n"}),
              "mount: the lines");
    }
    {
        // the copy did not go: the reason stays with the caller
        Rig r;
        tree_with(r);
        r.host.restore = Restore::transfer_failed;
        r.serve.resident(60);
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        check(r.serve.mount(r.host, a, err) == Mount::transfer_failed && err == "the copy did not go", "mount: a failed copy keeps its reason");
        check(r.lines_are(l, {arrival + "0); 1 node cleared; a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n",
                             kStructure, kTree + "mounting the node at 70: the K/V transfer failed: the copy did not go\n"}),
              "mount: the lines");
    }
    {
        // STRATA_CKPT_TREE_VERIFY=1: the mount is read back
        Rig r(1ll << 30, true);
        tree_with(r);
        r.serve.resident(60);
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        check(r.serve.mount(r.host, a, err) == Mount::mounted &&
                  r.lines_are(l, {arrival + "0); 1 node cleared; a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n",
                                  kStructure, kTree + "mounted the node at 70 in # ms: the K/V of [0, 70) (the cells agreed to 0) from 3 branches" + moved,
                                  kTree + "verified the node at 70 in # ms: the running state and the K/V it moved (5 cells, 2 pooled rows, 3 branches) "
                                           "equals the tree's\n"}),
              "mount: the verified line");
    }
    {
        Rig r(1ll << 30, true);
        tree_with(r);
        r.host.verify_state = false;
        r.serve.resident(60);
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        check(r.serve.mount(r.host, a, err) == Mount::differs &&
                  r.lines_are(l, {arrival + "0); 1 node cleared; a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n",
                                  kStructure, kTree + "mounted the node at 70 in # ms: the K/V of [0, 70) (the cells agreed to 0) from 3 branches" + moved,
                                  kTree + "the mount of the node at 70 DIFFERS from the tree: the GDN state of layer 3 differs\n"}),
              "mount: a state that differs");
    }
    {
        Rig r(1ll << 30, true);
        tree_with(r);
        r.host.verify_kv = false;
        r.serve.resident(60);
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        check(r.serve.mount(r.host, a, err) == Mount::differs &&
                  r.lines_are(l, {arrival + "0); 1 node cleared; a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n",
                                  kStructure, kTree + "mounted the node at 70 in # ms: the K/V of [0, 70) (the cells agreed to 0) from 3 branches" + moved,
                                  kTree + "the mount of the node at 70 DIFFERS from the tree: cell 48 of layer 0 differs\n"}),
              "mount: cells that differ");
    }
}

// ---- a capture that does not go: the reasons, and what becomes of the context's tip; and the budget letting a tail go
void skips() {
    const Seq p1 = first_prompt(100);
    const Seq live1 = with_reply(p1, 20, 100);
    const auto tree_with = [&](Rig& r) {
        r.set_main();
        const Read x = read_from_zero(r, p1);
        return x;
    };
    const std::string skip_line = "strata serve: ckpt tree: the capture at 70 is skipped: ";
    {
        // the RAM floor
        Rig r;
        const Read x = tree_with(r);
        r.host.room = false;
        const size_t l = r.written.size();
        const size_t vertices = r.serve.tree().stats().vertices;
        check(r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {}) == nullptr, "skip: the RAM floor says no");
        check(r.serve.main().tip == x.tail && r.serve.tree().tip() == x.tail && r.serve.tree().stats().vertices == vertices,
              "skip: the vertex that was made leaves again, the tip is what it was");
        check(r.host.gives == 1 && !r.serve.failed(), "skip: nothing is kept, and the GPU is not to blame");
        check(r.lines_are(l, {skip_line + "the budget or the RAM floor leaves no room for it (0 MiB wanted, 0 of 1024 MiB used)\n", kStructure}),
              "skip: the line");
    }
    {
        // the K/V's copy failed on a well GPU
        Rig r;
        tree_with(r);
        r.host.kv_ok = false;
        const size_t l = r.written.size();
        check(r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {}) == nullptr && !r.serve.failed(),
              "skip: a failed copy on a well GPU is survivable");
        check(r.lines_are(l, {skip_line + "the K/V pool has no pages for it\n", kStructure}), "skip: the line");
    }
    {
        // the same on an unwell GPU: the request ends
        Rig r;
        tree_with(r);
        r.host.kv_ok = false;
        r.host.unwell = true;
        const size_t l = r.written.size();
        check(r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {}) == nullptr && r.serve.failed() &&
                  r.serve.fail_why() == ": the GPU is unwell after the capture's copies",
              "skip: a failed copy on an unwell GPU fails the request");
        check(r.lines_are(l, {skip_line + ": the GPU is unwell after the capture's copies\n", kStructure}), "skip: the line");
    }
    {
        // the budget: a tail goes first (§7), and the line says which.  A second chat was read from token 0 (its own
        // root and prompt end, the latter plain and nobody's path); chat A's next turn then mounts A's generation end,
        // and its capture needs the room chat B's prompt end takes
        Rig r;
        tree_with(r);
        CkptVertex* const g_a = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        const Seq q = first_prompt(9);
        r.serve.arrive(q, {}, false, {}, {}, true, true, 0);
        CkptVertex* const root_q = r.serve.capture(r.host, r.serve.main(), CkptPoint::Root, 30, q, {});
        CkptVertex* const tail_q = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 46, q, {});
        r.serve.resident(50);
        const Seq p2 = cat(live1, tool_msg(), header());
        const Arrival a = r.serve.arrive(p2, {}, true, q, {}, true, true, 0);
        std::string err;
        r.serve.mount(r.host, a, err);
        check(a.node == g_a && a.common == 0 && r.serve.main().tip == g_a, "budget: A's next turn mounts A's generation end");
        // the capture asks for 1024 bytes of state, 76 tokens' ids, 6 cells of K/V and their layer's record
        const int64_t need = 1024 + 76 * 4 + 6 * 16 + sizeof(ConversationKv);
        const int64_t tail_bytes = (int64_t) tail_q->state.bytes() + (int64_t) tail_q->kv->bytes();
        r.serve.tree().set_budget(r.serve.tree().bytes() - tail_bytes + need);
        CkptVertex* const p_2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 76, p2, {});
        check(p_2 != nullptr && p_2->parent == g_a && r.serve.tree().bytes() <= r.serve.tree().budget(), "budget: the capture went, inside the budget");
        check(r.says(kTree + "for the capture at 76 the budget lets a tail go: from the leaf at 46 up to 30, 16 tokens of K/V, 1 node, idle # s, "),
              "budget: the line names the tail that went");
        // (the vertex that went is not read: it is gone.  What starts chat B's prompt now is its root, a boundary)
        check(root_q->has_state && r.serve.tree().find(q.data(), q.size(), {}, 46, true, 0) == root_q,
              "budget: chat B's prompt end went; its root stays (a boundary is a stop on the way up)");
    }
}

// ---- a session file's conversation: it hangs under the deepest node that starts it, as a stopped request does
void a_restored_session() {
    Rig r;
    r.set_main();
    const Seq p1 = first_prompt(100);
    read_from_zero(r, p1);
    const Seq live1 = with_reply(p1, 20, 100);
    CkptVertex* const g1 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
    const Seq p2 = cat(live1, tool_msg(), header());
    ConversationCheckpoint file_state;
    file_state.gdn.assign(5, 2);
    const size_t l = r.written.size();
    CkptVertex* const v = r.serve.ingest(r.host, p2, {}, true, 0, &file_state);
    check(v != nullptr && v->point == CkptPoint::Abort && v->has_state && v->state.ids == p2 && v->state.gdn.size() == 5 &&
              v->parent == g1,
          "restore: the file's state hangs under the generation end that starts it, with the file's bytes and the tokens given");
    check(r.serve.resident_valid() == 80 && r.serve.resident_end() == v && r.host.takes == 3, "restore: the resident path is this capture, and no state was taken from the pool");
    check(r.lines_are(l, {capture_line("", "a stopped request at 80 (K/V of the branch, the state)", "4 vertices, 4 nodes, 0 MiB"), kStructure}),
          "restore: the line");
    // #879: everything goes
    r.serve.clear_all();
    check(r.serve.tree().stats().vertices == 0 && r.serve.tree().stats().bytes == 0 && r.serve.main().tip == nullptr &&
              r.serve.resident_end() == nullptr && r.serve.resident_valid() == 0 && r.serve.tree().tip() == nullptr,
          "clear: no vertex, no tip, no resident path");
}

// ---- attach without the device: the cases a batch slot brings (a node deeper than the session's end), and the ones
// the session's cells bring (a stopped read, another steering, a changed picture)
void attaching() {
    const Seq p1 = first_prompt(100);
    const Seq live1 = with_reply(p1, 20, 100);
    Rig r;
    r.set_main();
    read_from_zero(r, p1);
    CkptVertex* const g1 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
    const CkptTree& tree = r.serve.tree();
    const Imgs none;
    const Seq longer = with_reply(p1, 30, 100);   // 80 tokens: a next turn of chat A, its 70 first ones the node's
    // the session holds the prompt's first 50 tokens and the tree has chat A's generation end at 70 (a slot's request
    // ended there): the node is deeper than the session, it is mounted, and the cells agree to 50
    Resident res{true, &p1, &none, 50, nullptr};
    Arrival a = attach(tree, res, longer, none, true, true, 0);
    check(!a.from_live && a.resume == 70 && a.common == 50 && a.node == g1, "attach: a node deeper than the session is mounted");
    // the node is where the session ends: nothing is put back
    Resident at_end{true, &live1, &none, 70, g1};
    a = attach(tree, at_end, longer, none, true, true, 0);
    check(a.from_live && a.resume == 70 && a.node == g1 && a.common == 70, "attach: a node at the session's end is the session's end");
    // the resident path's end is not a node there (its state is gone): the session's end, and no node
    at_end.end = nullptr;
    a = attach(tree, at_end, longer, none, true, true, 0);
    check(a.from_live && a.resume == 70 && a.node == nullptr, "attach: the session's end without a node at it");
    // the session holds nothing exact (a stopped read): the node, and the cells agree to what they hold
    Resident stopped{false, &live1, &none, 40, nullptr};
    a = attach(tree, stopped, longer, none, true, true, 0);
    check(!a.from_live && a.resume == 70 && a.node == g1 && a.common == 40, "attach: a stopped session's cells agree to what they hold");
    // another control vector: nothing is a candidate, and the session is not used either
    a = attach(tree, at_end, longer, none, false, false, 0);
    check(!a.from_live && a.resume == 0 && a.node == nullptr && a.common == 0, "attach: another control vector mounts nothing");
    // a picture whose embeddings changed (#2228): no node, and the agreement ends before it
    Imgs now{{5, 11}}, before{{5, 12}};
    Resident pictured{true, &live1, &before, 70, nullptr};
    a = attach(tree, pictured, longer, now, true, true, 0);
    check(!a.from_live && a.resume == 0 && a.node == nullptr && a.common == 5, "attach: a changed picture cuts the agreement at it");
}

// ---- --batch: the slot's context, its capture, its path protected from pruning while the slot holds the chat, and
// the handback
void slots() {
    Rig r;
    r.set_main();
    r.serve.resize_slots(2);
    const Seq p1 = first_prompt(100);             // chat A, 50 tokens
    const Read x = read_from_zero(r, p1);
    const Seq live1 = with_reply(p1, 200, 100);   // its reply goes on in slot 0: 250 tokens
    const size_t l0 = r.written.size();
    r.serve.slot_admit(0, r.slot_ss[0].ss(), nullptr, true, 0, 7, true);
    check(r.serve.slot_set(0) && r.serve.slot(0).tip == x.tail && r.serve.slot(0).ss == &r.slot_ss[0].ss() && !r.serve.slot_set(1),
          "slots: the admission hands the main context's tip to the slot");
    r.serve.slot_end(0, 8);
    check(!r.serve.slot_pending(0), "slots: the end of another request of the slot is not this one's");
    r.serve.slot_end(1, 7);
    check(!r.serve.slot_pending(1), "slots: a slot that was never admitted has nothing pending");
    r.serve.slot_end(0, 7);
    check(r.serve.slot_pending(0), "slots: the request's end is pending");
    check(r.serve.slot_holds(0, 7) && !r.serve.slot_holds(0, 8) && !r.serve.slot_holds(1, 7),
          "slots: the context is the request it was admitted for, and no other's");
    CkptVertex* const g_slot = r.serve.slot_capture(r.host, 0, live1);
    check(g_slot != nullptr && g_slot->parent == x.tail && g_slot->pos == 250 && g_slot->point == CkptPoint::GenerationEnd &&
              r.serve.slot(0).tip == g_slot && !r.serve.slot_pending(0),
          "slots: the generation end hangs under what the admission handed over, and is the slot's tip");
    check(r.serve.main().tip == x.tail && r.serve.tree().tip() == x.tail, "slots: the main context is not moved by a slot's capture");
    check(r.lines_are(l0, {capture_line(" (slot 0)", "the generation end at 250 (K/V of the branch, the state)", "3 vertices, 3 nodes, 0 MiB"),
                           kStructure}),
          "slots: the line says the slot");
    // the request goes on from the slot's sessions in the main one
    r.serve.continue_from_slot(0);
    check(r.serve.main().tip == g_slot && r.serve.tree().tip() == g_slot, "slots: the main context continues from the slot's tip");
    r.serve.main().tip = x.tail;   // (another chat takes the main session)
    r.serve.tree().set_tip(x.tail);
    // chat B, to its generation end, on the main session
    const Seq q = first_prompt(9);
    const Seq live_q = with_reply(q, 10, 9);
    r.serve.arrive(q, {}, false, {}, {}, true, true, 0);
    r.serve.capture(r.host, r.serve.main(), CkptPoint::Root, 30, q, {});
    r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 46, q, {});
    CkptVertex* const g_q = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 60, live_q, {});
    r.serve.resident(60);
    check(r.serve.tree().stats().vertices == 6, "slots: two chats: two roots, two prompt ends, two generation ends");
    // the budget now leaves room for less than chat A's tail.  With the slot holding chat A nothing may go (chat B's
    // is the main context's path), and the capture that needs room is skipped
    const int64_t a_tail = (int64_t) g_slot->state.bytes() + (int64_t) g_slot->kv->bytes();
    r.serve.tree().set_budget(r.serve.tree().bytes() - a_tail / 2);
    const Seq live_q2 = cat(live_q, tool_msg(), header());   // 70 tokens
    r.serve.arrive(live_q2, {}, true, live_q, {}, true, true, 0);
    check(r.serve.main().tip == g_q, "slots: B's next turn goes on from the main context's generation end");
    const size_t l2 = r.written.size();
    check(r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 66, live_q2, {}) == nullptr &&
              r.says(kTree + "the capture at 66 is skipped: the budget or the RAM floor leaves no room for it ("),
          "slots: with nothing that may go, the capture is skipped");
    check(g_slot->has_state && g_slot->kv != nullptr && g_q->has_state, "slots: neither the slot's path nor the main one's went");
    check(!r.says("for the capture at 66 the budget lets a tail go"), "slots: no tail went");
    (void) l2;
    // the slot gives its chat up (evicted, overwritten): its tail may go, and does
    r.serve.slot_forget(0);
    check(!r.serve.slot_set(0) && r.serve.slot(0).tip == nullptr && !r.serve.slot_holds(0, 7), "slots: forgotten");
    CkptVertex* const tail_q2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 66, live_q2, {});
    check(tail_q2 != nullptr && tail_q2->parent == g_q && r.serve.tree().bytes() <= r.serve.tree().budget(),
          "slots: once nothing holds it, the capture went inside the budget");
    check(r.says(kTree + "for the capture at 66 the budget lets a tail go: from the leaf at 250 up to 30, 220 tokens of K/V, 2 nodes, idle # s, "),
          "slots: the line names the slot's tail: its generation end and the prompt end under it, up to the root");
    check(r.serve.tree().stats().vertices == 5, "slots: the two roots, chat B's generation end and prompt end, and the new prompt end");
    // no context, no capture
    check(r.serve.slot_capture(r.host, 1, live1) == nullptr && r.serve.slot_capture(r.host, 0, live1) == nullptr, "slots: no context, no capture");
    r.serve.clear_all();
    check(r.serve.slot(1).tip == nullptr && !r.serve.slot_pending(1), "clear: the slots' contexts are empty too");
}

// ---- the startup line, what does not go with the tree, the two positions
void the_flags() {
    Config c;
    c.budget_bytes = 16384ll << 20;
    c.spec = "16384";
    CkptServe s(c, [](const std::string&) {});
    check(s.startup_line() ==
              "strata serve: ckpt tree: on, tree 16384 MiB, state ring 0 slots (--ckpt 16384); log format " +
              std::to_string(kLogFormat) +
              "; a tool result is a round of tool or "
              "user turns with a tool turn in it (the tokenizer's ids 13766 and 846); the chain of checkpoints and the "
              "parked conversations are off\n",
          "flags: the startup line");
    check(s.on() && !CkptServe(Config{}, [](const std::string&) {}).on(), "flags: the tree is on with a budget, off without");
    check(refusal(false, false, false).empty() &&
              refusal(true, true, true) ==
                  " a layer split (--layer-split), more than one GPU, --batch and the MTP drafter without --batch-mtp (a slot's draft "
                  "K/V is not the main session's),",
          "flags: what does not go with the tree");
    int64_t host = 0, ring = 0;
    std::string why;
    check(ckpt_spec_parse("16384", host, ring, why) && host == 16384 && ring == 0 &&
              ckpt_spec_parse("16384:6", host, ring, why) && host == 16384 && ring == 6 &&
              ckpt_spec_parse("16384:", host, ring, why) && host == 16384 && ring == 0 &&
              ckpt_spec_parse("0", host, ring, why) && host == 0 && ring == 0 &&
              ckpt_spec_parse("4:0", host, ring, why) && host == 4 && ring == 0 &&
              ckpt_spec_parse("16:16", host, ring, why) && host == 16 && ring == 16,
          "flags: the spec parses, a missing ring is 0");
    check(!ckpt_spec_parse("0:6", host, ring, why) && why.find("off") != std::string::npos &&
              !ckpt_spec_parse("16384:17", host, ring, why) && why.find("16") != std::string::npos &&
              !ckpt_spec_parse("12x", host, ring, why) &&
              !ckpt_spec_parse("-1", host, ring, why) &&
              !ckpt_spec_parse(":6", host, ring, why) &&
              !ckpt_spec_parse("", host, ring, why) &&
              !ckpt_spec_parse("99999999999999999", host, ring, why) &&
              !ckpt_spec_parse("16384:6:9", host, ring, why) && why.find("two") != std::string::npos &&
              !ckpt_spec_parse("16384:6:", host, ring, why),
          "flags: the spec refuses a tree off with a ring, a wide ring, junk, overflow and a third field");
    const std::vector<int64_t> p1 = wide(first_prompt(100));
    check(root_position(p1, kTurn, {8678, 33259}, 20) == 30 && root_position(p1, kTurn, {8678, 33259}, 2048) == -1 &&
              root_position(p1, -1, {8678}, 20) == -1 && root_position(p1, kTurn, {8678, 846}, 20) == 46,
          "positions: the root is the first turn of another role than the system's, far enough in");
    check(prompt_end_position(p1, 0, true, 248056) == 46 && prompt_end_position(p1, 46, true, 248056) == -1 &&
              prompt_end_position(p1, 0, false, 248056) == -1,
          "positions: the prompt end is four tokens before the end, when they are read");
    std::vector<int64_t> in_picture = p1;
    in_picture[46] = 248056;
    check(prompt_end_position(in_picture, 0, true, 248056) == -1, "positions: no prompt end inside a picture");
    check(join_ids({1, 22, 333}) == "1,22,333" && join_ids({}).empty(), "the ids of a list, comma-separated");
}
}  // namespace

int main() {
    first_request();
    the_next_turns();
    mounts();
    skips();
    a_restored_session();
    attaching();
    slots();
    the_flags();
    if (const char* out = std::getenv("STRATA_CKPT_SERVE_TEST_LINES")) {
        std::ofstream f(out, std::ios::binary);
        Config on;                       // (the serve loop prints the startup line once it knows the budget)
        on.budget_bytes = 16384ll << 20;
        on.ring_slots = 6;
        on.spec = "16384:6";
        const CkptServe started(on);
        f << started.startup_line();
        for (const std::string& s : all_lines) f << s;
    }
    std::printf("ckpt_tree_serve_test: %d checks, %d failures (%zu lines)\n", checks, failures, all_lines.size());
    return failures == 0 ? 0 : 1;
}
