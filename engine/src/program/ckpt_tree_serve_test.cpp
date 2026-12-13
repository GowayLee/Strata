// ckpt-tree v2's serve side (include/strata/program/ckpt_tree_serve.hpp) on a fake host: where a request starts (§5
// step 1, with a batch slot deeper than the session), what a mount writes (§6), the captures and their skips (§3),
// the resident path, #879's clearing, --batch's contexts (§16: a slot's last capture is never pruned through while
// the slot holds its conversation, and the generation end of a request that ended in a slot is taken from the slot's
// session), and the pool of images with the write-back (§18.8, §18.9).  The lines the actions write are checked for what they say; terminal/serve/test_ckpt_tree.py
// reads this test's lines (STRATA_CKPT_SERVE_TEST_LINES=FILE writes them out, the startup line first) with the serve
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

/// Whether a host buffer holds a byte `v` / is nothing but `v`; and one that makes it all `v`
bool bytes_have(const ConversationBuffer& b, uint8_t v) {
    bool found = false;
    (void) b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t) {
        for (size_t i = 0; i < n; ++i)
            if (p[i] == v) { found = true; return false; }
        return true;
    });
    return found;
}
void bytes_fill(ConversationBuffer& b, uint8_t v) {
    (void) b.visit(0, b.size(), [&](uint8_t* p, size_t n, size_t) {
        std::memset(p, v, n);
        return true;
    });
}

// The sessions are not read by the module: a buffer stands in for each
struct FakeSession {
    alignas(64) unsigned char pad[256] {};
    SessionState& ss() { return *reinterpret_cast<SessionState*>(pad); }
};

// The pool (the design document's §18.8 and §18.9) on a fake: an image is a handle with room for `cells` cells (64
// bytes a cell, so that a short path's image is a whole MiB to the lines); what was put into the images and got out of
// them is counted.  The write-back holds every branch it was given until a flush lands it: its bytes are 0xee on the
// way and 0x11 landed, and the host's read-back refuses a 0xee.  `unwell`: its thread failed a copy - nothing more goes
// by it, and what it held did not land
struct FakePool {
    static constexpr int64_t kCellBytes = 64;
    static constexpr unsigned char kOnTheWay = 0xee, kLanded = 0x11;
    struct Img { int id = 0; int64_t cells = 0; size_t bytes = 0; };
    std::vector<std::unique_ptr<Img>> live;
    int next_id = 1;
    bool card_room = true;   // alloc: the card keeps what the engine's own work needs
    std::optional<int64_t> card_room_bytes;   // what the card can still give an image, kept by the fake (an alloc takes of it, a free
                                              // gives back; negative: below the floor); nullopt: not said, and alloc goes by `card_room` alone
    int alloc_tries = 0;            // the asks, refused or not
    bool put_ok = true, get_ok = true, stage_ok = true, unwell = false;
    int allocs = 0, frees = 0, puts = 0, gets = 0, stages = 0, flushes = 0, arenas = 0;
    int64_t put_from = -1, put_upto = -1, get_from = -1, get_upto = -1;
    int get_id = 0;                           // the image the last get was asked of
    std::vector<std::pair<int, std::pair<int64_t, int64_t>>> held_cells;   // an image, and a branch of it on its way
    static constexpr int64_t kPage = 4;      // (the rig's page: what two captures of a path may share)
    int violations = 0;   // an image written into, or let go, while the write-back still read a branch of it
    std::vector<std::pair<int64_t, int64_t>> put_log;   // every put: [from, upto)
    std::vector<ConversationKvRange*> held;   // staged, not landed
    std::vector<size_t> flush_at;             // the rig's line count when each flush was asked (what came before it)

    size_t have() const {
        size_t n = 0;
        for (const auto& i : live) n += i->bytes;
        return n;
    }
};
using strata::program::ckpt_serve::Pool;

// What the actions need, with nothing behind it: the state's bytes are a marker, the K/V's 16 bytes a cell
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
            why = "the pool has no pages for it";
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
        for (const ConversationKvRange* r : path)   // (the pool: a branch the write-back has not landed is nobody's to read)
            for (const ConversationKv& k : r->layers)
                if (bytes_have(k.k, 0xee)) { why = "a branch is still on its way into the host tree"; return false; }
        return verify_kv;
    }
    bool state_verify(const ConversationCheckpoint&, SessionState&, std::string& why) {
        if (!verify_state) why = "the GDN state of layer 3 differs";
        return verify_state;
    }
};

// One serve loop: the module, its host, the main session and two slots'
struct Rig {
    FakePool pool;   // (first: the serve module's pool functions call into it, and must not outlive it... it outlives `serve`)
    FakeHost host;
    FakeSession main_ss;
    FakeSession slot_ss[2];
    Config cfg;
    CkptServe serve;
    std::vector<std::string> written;   // what the module wrote since this rig was made

    static Config make_config(int64_t budget, bool verify, int64_t image_bytes, int64_t image_min_cells) {
        Config c;
        c.budget_bytes = budget;
        c.verify = verify;
        c.root_min = 20;   // (the prompts here are short: their system block is 30 tokens)
        c.image_bytes = image_bytes;
        c.image_min_cells = image_min_cells;
        c.spec = std::to_string(budget >> 20) + (image_bytes > 0 ? ":" + std::to_string(image_bytes >> 20) : "");
        return c;
    }
    /// `image_bytes` > 0: the pool is on, with a fake behind it (the tests' paths are short: `image_min_cells` is 8 then)
    explicit Rig(int64_t budget = 1ll << 30, bool verify = false, int64_t image_bytes = 0, int64_t image_min_cells = 16384)
        : cfg(make_config(budget, verify, image_bytes, image_min_cells)),
          serve(cfg, [this](const std::string& s) { written.push_back(s); all_lines.push_back(s); }) {
        if (cfg.image_bytes > 0) wire_pool();
    }
    ~Rig() {   // (every rig of the pool's: an image is never written into, nor let go, under the write-back's read)
        if (cfg.image_bytes > 0) check(pool.violations == 0, "pool: no image was written into or let go while the write-back still read a branch of it");
    }
    /// The pool's side of the device, as the serve loop sets it: every call is the fake's
    void wire_pool() {
        Pool p;
        p.bytes = [this](int64_t cells) { return (size_t) cells * FakePool::kCellBytes; };
        p.alloc = [this](int64_t cells, std::string& why) -> void* {
            ++pool.alloc_tries;
            const size_t bytes = (size_t) cells * FakePool::kCellBytes;
            if (!pool.card_room || (pool.card_room_bytes && (*pool.card_room_bytes < 0 || bytes > (size_t) *pool.card_room_bytes))) {
                why = "the card has not " + std::to_string(bytes >> 20) + " MiB more to give";
                return nullptr;
            }
            ++pool.allocs;
            if (pool.card_room_bytes) *pool.card_room_bytes -= (int64_t) bytes;
            pool.live.push_back(std::make_unique<FakePool::Img>(FakePool::Img{pool.next_id++, cells, bytes}));
            return pool.live.back().get();
        };
        p.room = [this]() -> std::optional<int64_t> { return pool.card_room_bytes; };
        p.free = [this](void* image) {
            ++pool.frees;
            const int id = static_cast<FakePool::Img*>(image)->id;
            const int64_t bytes = (int64_t) static_cast<FakePool::Img*>(image)->bytes;
            if (pool.card_room_bytes) *pool.card_room_bytes += bytes;
            for (const auto& h : pool.held_cells)
                if (h.first == id) { ++pool.violations; break; }
            for (size_t i = 0; i < pool.live.size(); ++i)
                if (pool.live[i].get() == image) { pool.live.erase(pool.live.begin() + (std::ptrdiff_t) i); return; }
        };
        p.put = [this](void* image, strata::core::SessionState&, const strata::core::QsaState*, int64_t from, int64_t upto, std::string& why) {
            ++pool.puts;
            pool.put_log.emplace_back(from, upto);
            const int id = static_cast<FakePool::Img*>(image)->id;   // (a capture of the same path shares the last page, no more)
            for (const auto& h : pool.held_cells)
                if (h.first == id && std::min(upto, h.second.second) - std::max(from, h.second.first) > FakePool::kPage)
                    ++pool.violations;
            pool.put_from = from;
            pool.put_upto = upto;
            if (!pool.put_ok) { why = "the copy did not go"; return false; }
            return true;
        };
        p.get = [this](void* image, strata::core::SessionState&, const strata::core::QsaState*, int64_t from, int64_t upto,
                      std::string& why) {
            ++pool.gets;
            pool.get_id = static_cast<FakePool::Img*>(image)->id;
            pool.get_from = from;
            pool.get_upto = upto;
            if (!pool.get_ok) { why = "the copy did not go"; return false; }
            return true;
        };
        p.stage = [this](strata::core::ConversationKvRange& kv, void* image, strata::core::SessionState&, const strata::core::QsaState*,
                         int64_t from, int64_t upto, std::string& why) {
            ++pool.stages;
            if (!pool.stage_ok) { why = "the image does not hold these cells"; return false; }
            if (pool.unwell) { why = "a branch's write-back failed (the copy did not go)"; return false; }
            kv.cell_lo = from;
            kv.cell_hi = upto;
            kv.layers.resize(1);
            kv.layers[0].k.resize((size_t) (upto - from) * 16, FakePool::kOnTheWay);
            pool.held.push_back(&kv);
            pool.held_cells.emplace_back(static_cast<FakePool::Img*>(image)->id, std::make_pair(from, upto));
            return true;
        };
        p.flush = [this] {
            ++pool.flushes;
            pool.flush_at.push_back(written.size());
            pool.held_cells.clear();
            for (ConversationKvRange* kv : pool.held)
                if (!pool.unwell) bytes_fill(kv->layers[0].k, FakePool::kLanded);
            pool.held.clear();
            return !pool.unwell;
        };
        p.arena = [this] {
            ++pool.arenas;
            // (the engine's words: generate.cpp's line of the arena's and the write-back's figures)
            return std::string("16000 MiB resident, 11000 MiB in the tree's branches, 700 of 702 segments out of it; the write-back: "
                               "40 branches, 900 MiB copied in 0.21 s, 3 flushes waited 12 ms in all");
        };
        serve.set_pool(std::move(p));
    }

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
        check(r.lines_are(l, {skip_line + "the pool has no pages for it\n", kStructure}), "skip: the line");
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

// ---- the pool of images and the write-back (the design document's §18.8, §18.9): a capture's branch goes into an
// image of its path and is written back in the background, a request that comes back through the path mounts from the
// image, the pool lets images go by its budget and with their paths, and a write-back that fails takes the tree's nodes
std::string capture_line_p(const std::string& what, const std::string& tree, bool written_back) {
    return "strata serve: ckpt tree: captured " + what + " in # ms: sync #, state #, K/V #, image #" +
           (written_back ? "; the branch's K/V is written back in the background" : "") + "; tree: " + tree + "\n";
}
constexpr int64_t kAnImage = 1ll << 20;   // the fake's image for a path under 8192 cells (16384 cells of room, 64 bytes a cell)
const std::string kMountsNode =
    "strata serve: ckpt tree: a request of 80 tokens mounts a node (reused 70; the cells agree to 0); 1 node cleared; "
    "a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n";
/// A branch the write-back has not landed
bool on_the_way(const CkptVertex* v) {
    return v != nullptr && v->kv != nullptr && !v->kv->layers.empty() && bytes_have(v->kv->layers[0].k, FakePool::kOnTheWay);
}

void the_pool() {
    const Seq p1 = first_prompt(100);
    const Seq live1 = with_reply(p1, 20, 100);
    const Seq p2 = cat(live1, tool_msg(), header());
    {
        // the first request of a chat: the capture at the root makes an image for the path, the three captures go into
        // it device to device, and their branches are the host tree's only once the write-back landed them
        Rig r(1ll << 30, false, 4 * kAnImage, 8);
        r.set_main();
        const size_t l0 = r.written.size();
        const Read x = read_from_zero(r, p1);
        CkptVertex* const g1 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        r.serve.resident(70);
        check(x.root != nullptr && x.tail != nullptr && g1 != nullptr && r.pool.allocs == 1 && r.pool.puts == 3 && r.pool.stages == 3 &&
                  r.pool.flushes == 0,
              "pool: one image is made for the path, the three captures go into it and are handed to the write-back");
        check(x.root->kv->cell_lo == 0 && x.root->kv->cell_hi == 30 && x.tail->kv->cell_lo == 30 && x.tail->kv->cell_hi == 46 &&
                  g1->kv->cell_lo == 46 && g1->kv->cell_hi == 70 && r.host.takes == 3 && r.host.syncs == 3,
              "pool: the branches are the same cells as without the pool, and the states and the syncs are as before");
        check(on_the_way(x.root) && on_the_way(x.tail) && on_the_way(g1) && r.pool.held.size() == 3 && r.pool.have() == (size_t) kAnImage,
              "pool: the three branches are on their way to the host tree (nothing on the host copied them)");
        const CkptServe::PoolFigures f = r.serve.pool_figures();
        check(f.images == 1 && f.image_bytes == (size_t) kAnImage && f.made == 1 && f.grown == 0 && f.evicted == 0 && f.staged == 3 &&
                  f.hits == 0 && f.hit_cells == 0 && !f.writeback_failed,
              "pool: the figures: one image made, three branches staged");
        check(r.lines_are(l0,
                          {kTree + "a request of 50 tokens mounts nothing: read from token 0 (reused 0; the cells agree to 0); 0 nodes cleared; "
                                   "tree: 0 vertices, 0 nodes, 0 MiB\n",
                           kStructure,
                           kTree + "an image of the pool is made for the path up to 0 (1 MiB of room)\n",
                           capture_line_p("the root at 30 (K/V of the branch, the state)", "1 vertices, 1 nodes, 0 MiB", true),
                           kStructure,
                           capture_line_p("the prompt end at 46 (K/V of the branch, the state)", "2 vertices, 2 nodes, 0 MiB", true),
                           kStructure,
                           capture_line_p("the generation end at 70 (K/V of the branch, the state)", "3 vertices, 3 nodes, 0 MiB", true),
                           kStructure}),
              "pool: the lines");
        // #879's clear: the write-back lands what it holds first, and the pool's images go with the tree
        r.serve.clear_all();
        check(r.pool.flushes == 1 && r.pool.held.empty() && r.pool.frees == 1 && r.pool.live.empty() &&
                  r.serve.pool_figures().images == 0 && r.serve.tree().stats().vertices == 0 && r.since(l0 + 9).size() == 0,
              "pool: the clear waits for the write-back once and lets the images go");
    }
    {
        // the chat's next turn after another chat filled the session: the node is mounted from the image, device to
        // device - the host tree is asked for nothing - and STRATA_CKPT_TREE_VERIFY=1 reads the session back against the
        // host tree (what the write-back landed by then); the turn's captures go on into the same image
        Rig r(1ll << 30, true, 4 * kAnImage, 8);
        r.set_main();
        read_from_zero(r, p1);
        CkptVertex* const g1 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        r.serve.resident(60);
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        check(r.serve.mount(r.host, a, err) == Mount::mounted && err.empty() && a.common == 0 && a.resume == 70 && r.pool.gets == 1 &&
                  r.pool.get_from == 0 && r.pool.get_upto == 70 && r.host.moved_from == -1 && r.pool.flushes == 1 && r.pool.held.empty() &&
                  !on_the_way(g1),
              "pool: mounted from the image: the K/V of [0, 70) came out of it, the host tree was asked for nothing, and its "
              "branches had landed first");
        check(r.lines_are(l,
                          {kMountsNode, kStructure,
                           kTree + "mounted the node at 70 in # ms: the K/V of [0, 70) (the cells agreed to 0) from an image of the pool, the "
                                   "state with it\n",
                           kTree + "verified the node at 70 in # ms: the running state and the K/V it moved (5 cells, 2 pooled rows, 3 branches) "
                                   "equals the tree's\n"}),
              "pool: the lines");
        const CkptServe::PoolFigures f = r.serve.pool_figures();
        check(f.hits == 1 && f.hit_cells == 70 && f.made == 1 && f.evicted == 0 && f.grown == 0, "pool: one hit, of the 70 cells");
        const Seq live2 = with_reply(p2, 10, 100);
        CkptVertex* const p_2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 76, p2, {});
        CkptVertex* const g2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 90, live2, {});
        check(p_2 != nullptr && g2 != nullptr && p_2->parent == g1 && g2->parent == p_2 && r.pool.allocs == 1 && r.pool.puts == 5 &&
                  r.pool.put_from == 76 && r.pool.put_upto == 90 && r.serve.pool_figures().staged == 5 && r.serve.pool_figures().made == 1,
              "pool: the turn's captures went into the image it mounted from (none was made)");
    }
    {
        // the cells hold the whole node: nothing is moved, from the image either - not a hit - and the image is the
        // request's from here on
        Rig r(1ll << 30, true, 4 * kAnImage, 8);
        r.set_main();
        read_from_zero(r, p1);
        r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        r.serve.resident(70);
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, false, live1, {}, true, true, 0);
        std::string err;
        r.serve.mount(r.host, a, err);
        check(a.common == 70 && r.pool.gets == 1 && r.pool.get_from == 70 && r.pool.get_upto == 70 && r.pool.flushes == 1 &&
                  r.serve.pool_figures().hits == 0 && r.host.moved_from == -1,
              "pool: the cells agree to the node: the image is asked for nothing (no hit), the host tree for nothing");
        check(r.lines_are(l,
                          {"strata serve: ckpt tree: a request of 80 tokens mounts a node (reused 70; the cells agree to 70); 1 node cleared; "
                           "a tool-result turn, no boundary is kept here; tree: 3 vertices, 2 nodes, 0 MiB\n",
                           kStructure,
                           kTree + "mounted the node at 70 in # ms: the state with it (the cells agreed to 70: no K/V was moved)\n",
                           kTree + "verified the node at 70 in # ms: the running state equals the tree's\n"}),
              "pool: the lines");
        CkptVertex* const p_2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 76, p2, {});
        check(p_2 != nullptr && r.pool.puts == 4 && r.pool.put_from == 70 && r.pool.put_upto == 76 && r.pool.allocs == 1,
              "pool: the next capture goes into the image the mount bound");
    }
    {
        // the image's copy into the session does not go: the host tree is read, and the request goes on
        Rig r(1ll << 30, false, 4 * kAnImage, 8);
        r.set_main();
        read_from_zero(r, p1);
        r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        r.serve.resident(60);
        r.pool.get_ok = false;
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        check(r.serve.mount(r.host, a, err) == Mount::mounted && err.empty() && r.pool.gets == 1 && r.host.moved_from == 0 &&
                  r.host.moved_upto == 70 && r.serve.pool_figures().hits == 0 && r.pool.frees == 1 && r.pool.allocs == 2,
              "pool: an image that could not be copied into the session is let go: the host tree is read instead");
        check(r.lines_are(l,
                          {kMountsNode, kStructure,
                           kTree + "the image of the path could not be copied into the session (the copy did not go): the host tree is read\n",
                           kTree + "mounted the node at 70 in # ms: the K/V of [0, 70) (the cells agreed to 0) from 3 branches of the host tree "
                                   "where the cells did not hold it, the state with it\n",
                           kTree + "an image of the pool is made for the path up to 70 (1 MiB of room)\n"}),
              "pool: the lines");
    }
    {
        // the pool has room for one image, and chat A's is in it.  Chat B's image would be of A's size: the pool's rule
        // (§22) lets no image go for one of its own size, so B's path has none (a line says why) and B's captures take
        // the host tree as they are; A's image stays, and A's next turn is a hit out of it.  Under the old rule (the
        // least recently used goes) the two chats would have traded the pool back and forth here, and neither found
        Rig r(1ll << 30, false, kAnImage, 8);
        r.set_main();
        read_from_zero(r, p1);
        CkptVertex* const g_a = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        r.serve.resident(60);
        const Seq q = first_prompt(9);
        const Seq live_q = with_reply(q, 10, 9);
        const size_t l1 = r.written.size();
        r.serve.arrive(q, {}, true, run(0, 60, 7), {}, true, true, 0);
        CkptVertex* const root_q = r.serve.capture(r.host, r.serve.main(), CkptPoint::Root, 30, q, {});
        check(root_q != nullptr && r.pool.allocs == 1 && r.pool.frees == 0 && r.pool.have() == (size_t) kAnImage && r.pool.puts == 3 &&
                  r.lines_are(l1, {kTree + "a request of 50 tokens mounts nothing: read from token 0 (reused 0; the cells agree to 0); 0 nodes cleared; "
                                            "tree: 3 vertices, 3 nodes, 0 MiB\n",
                                    kStructure,
                                    kTree + "no image with room for 16384 cells (1 MiB): the pool keeps its larger images: 0 MiB of smaller ones "
                                            "would not make room\n",
                                    capture_line_p("the root at 30 (K/V of the branch, the state)", "4 vertices, 4 nodes, 0 MiB", false),
                                    kStructure}),
              "pool: no room for chat B's image of A's size: nothing goes, B's captures take the host tree");
        r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 46, q, {});
        r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 60, live_q, {});
        r.serve.resident(60);
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, true, run(0, 60, 9), {}, true, true, 0);
        std::string err;
        check(r.serve.mount(r.host, a, err) == Mount::mounted && a.node == g_a && r.host.moved_from == -1 && r.pool.gets == 1 &&
                  r.pool.get_from == 0 && r.pool.get_upto == 70,
              "pool: A's next turn mounts from A's image, which B's arrival did not take");
        check(r.lines_are(l,
                          {"strata serve: ckpt tree: a request of 80 tokens mounts a node (reused 70; the cells agree to 0); 1 node cleared; "
                           "a tool-result turn, no boundary is kept here; tree: 6 vertices, 5 nodes, 0 MiB\n",
                           kStructure,
                           kTree + "mounted the node at 70 in # ms: the K/V of [0, 70) (the cells agreed to 0) from an image of the pool, the "
                                   "state with it\n"}),
              "pool: the lines");
        const CkptServe::PoolFigures f = r.serve.pool_figures();
        check(r.pool.allocs == 1 && r.pool.frees == 0 && r.pool.puts == 3 && r.pool.have() == (size_t) kAnImage &&
                  f.evicted == 0 && f.made == 1 && f.hits == 1 && f.images == 1 && f.staged == 3,
              "pool: the figures: one image made, none let go, one hit; B's three branches were the host's");
    }
    {
        // chat B's prompt end is pruned while B's image is in the pool.  The image is nobody's now: a vertex's address
        // is not its own for long, so the image knows its tip by what the tip is - B's next request does not mount from
        // it (its root is what starts B's prompt now), and the image goes with its path when the pool is asked for room
        Rig r(1ll << 30, false, 4 * kAnImage, 8);
        r.set_main();
        read_from_zero(r, p1);
        CkptVertex* const g_a = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        r.serve.resident(50);
        const Seq q = first_prompt(9);
        r.serve.arrive(q, {}, false, {}, {}, true, true, 0);
        CkptVertex* const root_q = r.serve.capture(r.host, r.serve.main(), CkptPoint::Root, 30, q, {});
        CkptVertex* const tail_q = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 46, q, {});
        check(root_q != nullptr && tail_q != nullptr && r.pool.allocs == 2, "pool: chat B's path has an image of its own");
        // the budget now leaves room for A's next capture only through B's prompt end
        const int64_t need = 1024 + 76 * 4 + 6 * 16 + sizeof(ConversationKv);
        const int64_t tail_bytes = (int64_t) tail_q->state.bytes() + (int64_t) tail_q->kv->bytes();
        r.serve.tree().set_budget(r.serve.tree().bytes() - tail_bytes + need);
        r.serve.resident(50);
        const Arrival a = r.serve.arrive(p2, {}, true, q, {}, true, true, 0);
        std::string err;
        r.serve.mount(r.host, a, err);
        check(a.node == g_a && r.pool.gets == 1 && r.pool.get_from == 0 && r.pool.get_upto == 70 && r.pool.flushes == 1,
              "pool: A's next turn mounts from A's image");
        const size_t l = r.written.size();
        CkptVertex* const p_2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 76, p2, {});
        check(p_2 != nullptr && r.pool.allocs == 2 && r.pool.live.size() == 2 &&
                  r.lines_are(l, {kTree + "for the capture at 76 the budget lets a tail go: from the leaf at 46 up to 30, 16 tokens of K/V, 1 node, idle # s, 0 MiB\n",
                                    capture_line_p("the prompt end at 76 (K/V of the branch, the state)", "5 vertices, 4 nodes, 0 MiB", true),
                                    kStructure}),
              "pool: B's prompt end went for the budget; its image waits in the pool for the next one that needs room");
        r.serve.resident(50);
        const Seq q2 = cat(q, tool_msg(), header());
        const Arrival b = r.serve.arrive(q2, {}, true, run(0, 50, 700), {}, true, true, 0);
        std::string why;
        r.serve.mount(r.host, b, why);
        check(b.node == root_q && b.resume == 30 && r.pool.gets == 1 && r.host.moved_from == 0 && r.host.moved_upto == 30 &&
                  r.says(kTree + "an image of the pool goes with its path: up to 46 (1 MiB)\n") &&
                  r.says(kTree + "an image of the pool is made for the path up to 30 (1 MiB of room)\n") && r.pool.allocs == 3 &&
                  r.pool.frees == 1 && r.pool.puts == 7 && r.pool.put_upto == 30 && r.serve.pool_figures().evicted == 1 && r.pool.allocs == 3,
              "pool: B's old image is nobody's (its tip went): not a hit, and it goes with its path");
        (void) why;
    }
    {
        // a pruned vertex's address is the next vertex's (what malloc does with it).  An image whose tip went is not
        // the path's again because something else sits at that address now: the tip is known by what it is (its
        // position, its path's hash, its pictures), so the request that comes back through the new path mounts from
        // the new path's image - not from the one whose tip sat where the new path's end sits
        Rig r(1ll << 30, false, 4 * kAnImage, 8);
        r.set_main();
        const Read x = read_from_zero(r, p1);
        CkptVertex* const g_old = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        const void* const old_address = g_old;
        const Seq live1b = with_reply(p1, 15, 200);   // the reply is discarded; another is made from the prompt end
        r.serve.main().tip = x.tail;
        r.serve.tree().set_tip(x.tail);
        (void) r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 65, live1b, {});
        r.serve.resident(65);
        const Seq p3 = cat(live1b, tool_msg(), header());
        r.serve.arrive(p3, {}, true, live1b, {}, true, true, 0);
        r.serve.tree().set_budget(r.serve.tree().bytes() - (int64_t) g_old->kv->bytes() + 1024 + 71 * 4 + 6 * 16 + sizeof(ConversationKv));
        CkptVertex* const p_3 = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 71, p3, {});
        check(p_3 != nullptr && r.says(kTree + "for the capture at 71 the budget lets a tail go: from the leaf at 70 up to 46, ") &&
                  r.pool.allocs == 2 && r.pool.flushes == 1 && r.pool.flush_at[0] == r.written.size() - 3,
              "pool (the reused address): the discarded reply's node went for the budget (its branch landed first), and its image "
              "is still in the pool");
        r.serve.tree().set_budget(1ll << 30);
        const Seq live3 = with_reply(p3, 9, 100);
        CkptVertex* const g3 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 80, live3, {});
        r.serve.resident(80);
        check(g3 != nullptr && (const void*) g3 == old_address && r.pool.allocs == 2 && r.pool.live.size() == 2,
              "pool (the reused address): the new path's end sits where the old one did, and the old image is still there");
        r.serve.resident(60);   // (another chat filled the session)
        const Seq p5 = cat(live3, tool_msg(), header());
        const Arrival a = r.serve.arrive(p5, {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        check(a.node == g3 && a.resume == 80 && r.serve.mount(r.host, a, err) == Mount::mounted && err.empty() &&
                  r.pool.gets == 1 && r.pool.get_id == 2 && r.pool.get_from == 0 && r.pool.get_upto == 80 &&
                  r.serve.pool_figures().hits == 1,
              "pool (the reused address): mounted from the path's own image, not from the one whose tip's address it has");
    }
    {
        // the first capture past the minimum is not the path's first: the image is made with what the session holds to
        // the capture's parent, and the capture's own branch goes in after it
        Rig r(1ll << 30, false, 8 * kAnImage);   // the default minimum, 16384 cells
        r.set_main();
        read_from_zero(r, p1);
        Seq live = p1;
        while (live.size() < 16400) {
            live = cat(live, run((int64_t) live.size(), 2000, 500));
            r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        }
        check(live.size() == 18050 && r.pool.allocs == 1 && r.pool.put_log.size() == 2 &&
                  r.pool.put_log[0] == std::make_pair((int64_t) 0, (int64_t) 16050) &&
                  r.pool.put_log[1] == std::make_pair((int64_t) 16050, (int64_t) 18050) && r.pool.stages == 1 &&
                  r.says(kTree + "an image of the pool is made for the path up to 16050 (2 MiB of room)\n"),
              "pool: an image made past the path's first captures holds the path up to the capture's parent, then the branch");
    }
    {
        // a request mounts a node below the image's tip (an edit behind a boundary): the image is that path's up to the
        // node again, and the request's captures go into it over what it held beyond - while the boundary above, still
        // a node of its own path, is served from the host tree when its path comes back
        Rig r(1ll << 30, true, 4 * kAnImage, 8);
        r.set_main();
        read_from_zero(r, p1);
        CkptVertex* const g1 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        r.serve.resident(70);
        const Seq p2u = cat(live1, user_msg(), header());                  // the user's next message: the generation end becomes a boundary
        r.serve.arrive(p2u, {}, true, live1, {}, true, true, 0);
        r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 86, p2u, {});
        const Seq live2 = with_reply(p2u, 10, 100);                       // 100 tokens
        CkptVertex* const g2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 100, live2, {});
        r.serve.resident(100);
        const Seq p3 = cat(live2, user_msg(), header());                  // the user's next message: the second one becomes a boundary too
        r.serve.arrive(p3, {}, true, live2, {}, true, true, 0);
        check(g1->boundary && g2 != nullptr && g2->boundary, "pool (a node below the tip): two turns, both generation ends boundaries");
        // the user's message is edited: the request mounts the first generation end (the session holds another chat)
        Seq edited = user_msg();
        edited[3] = 797;
        const Seq p_edit = cat(live1, edited, header());
        r.serve.resident(60);
        const Arrival a = r.serve.arrive(p_edit, {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        check(a.node == g1 && a.resume == 70 && r.serve.mount(r.host, a, err) == Mount::mounted && err.empty() &&
                  r.pool.gets == 1 && r.pool.get_from == 0 && r.pool.get_upto == 70 && r.pool.allocs == 1,
              "pool (a node below the tip): mounted from the image, which held up to the second turn's end");
        CkptVertex* const p_e = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 86, p_edit, {});
        check(p_e != nullptr && p_e->parent == g1 && r.pool.allocs == 1 && r.pool.puts == 6 && r.pool.put_from == 70 &&
                  r.pool.put_upto == 86 && r.pool.gets == 1,
              "pool (a node below the tip): the edited turn's capture went into the same image, over the old turn's cells");
        // the old third turn comes back through the second generation end: the image is the edited path's now
        r.serve.resident(60);
        const Arrival b = r.serve.arrive(p3, {}, true, run(0, 60, 7), {}, true, true, 0);
        check(b.node == g2 && b.resume == 100 && r.serve.mount(r.host, b, err) == Mount::mounted && err.empty() &&
                  r.pool.gets == 1 && r.host.moved_from == 0 && r.host.moved_upto == 100 && r.serve.pool_figures().hits == 1,
              "pool (a node below the tip): the boundary above mounts from the host tree - no image holds its path");
    }
    {
        // a path that outgrew its image: a bigger one is made with what the session holds to the capture's parent and
        // the old one goes; the arena's line comes every 32 captures
        Rig r(1ll << 30, false, 4 * kAnImage, 8);
        r.set_main();
        read_from_zero(r, p1);
        Seq live = p1;
        for (int i = 0; i < 29; ++i) {
            live = cat(live, run((int64_t) live.size(), 400, 300 + i));
            r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        }
        check(r.pool.allocs == 1 && r.pool.live.size() == 1 && r.pool.arenas == 0 && r.serve.pool_figures().grown == 0,
              "pool: 31 captures, all into the one image");
        const size_t l = r.written.size();
        live = cat(live, run((int64_t) live.size(), 5000, 900));
        CkptVertex* const v = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        check(v != nullptr && (int64_t) live.size() == 16650 && r.pool.allocs == 2 && r.pool.frees == 1 && r.pool.live.size() == 1 &&
                  r.pool.live[0]->cells == 32768 && r.pool.put_log.size() == 33 &&
                  r.pool.put_log[31] == std::make_pair((int64_t) 0, (int64_t) 11650) &&
                  r.pool.put_log[32] == std::make_pair((int64_t) 11650, (int64_t) 16650) && r.pool.arenas == 1 &&
                  r.serve.pool_figures().grown == 1 && r.serve.pool_figures().made == 1,
              "pool: the image is grown (2 MiB of room for a path past its 16384 cells), filled with the session up to the parent");
        check(r.since(l).size() == 4 &&
                  r.says(kTree + "the image of the path up to 11650 is grown (2 MiB of room)\n") &&
                  r.says("the generation end at 16650 (K/V of the branch, the state) in # ms: sync #, state #, K/V #, image #; the branch's K/V "
                         "is written back in the background") &&
                  r.says(kTree + "the arena: 16000 MiB resident, 11000 MiB in the tree's branches, 700 of 702 segments out of it; the "
                                 "write-back: 40 branches, 900 MiB copied in # s, 3 flushes waited 12 ms in all; the pool: 1 image, "
                                 "2 of 4 MiB on the card\n"),
              "pool: the lines: the growth, the capture, the arena with the pool's figures (every 32 captures)");
    }
    {
        // the card keeps what the engine's own work needs: no image, and the captures take the host tree as they always did
        Rig r(1ll << 30, false, 4 * kAnImage, 8);
        r.set_main();
        r.pool.card_room = false;
        const size_t l0 = r.written.size();
        const Read x = read_from_zero(r, p1);
        check(x.root != nullptr && x.tail != nullptr && r.pool.allocs == 0 && r.pool.stages == 0 && !on_the_way(x.root) &&
                  r.lines_are(l0, {kTree + "a request of 50 tokens mounts nothing: read from token 0 (reused 0; the cells agree to 0); 0 nodes cleared; "
                                            "tree: 0 vertices, 0 nodes, 0 MiB\n",
                                    kStructure,
                                    kTree + "no image with room for 16384 cells (1 MiB): the card has not 1 MiB more to give\n",
                                    capture_line_p("the root at 30 (K/V of the branch, the state)", "1 vertices, 1 nodes, 0 MiB", false),
                                    kStructure,
                                    kTree + "no image with room for 16384 cells (1 MiB): the card has not 1 MiB more to give\n",
                                    capture_line_p("the prompt end at 46 (K/V of the branch, the state)", "2 vertices, 2 nodes, 0 MiB", false),
                                    kStructure}),
              "pool: no image from the card: the branches are the host tree's, copied as without the pool");
    }
    {
        // the pool's budget is less than one image of the path
        Rig r(1ll << 30, false, kAnImage - 1, 8);
        r.set_main();
        const size_t l0 = r.written.size();
        read_from_zero(r, p1);
        check(r.pool.allocs == 0 &&
                  r.says(kTree + "no image with room for 16384 cells (1 MiB): the pool's 0 MiB are taken\n") && r.since(l0).size() == 8,
              "pool: a budget too small for the path: said in a line, and nothing is made");
    }
    {
        // the image's copy from the session does not go at a capture: the image is let go, and the capture is skipped -
        // the GPU is not to blame
        Rig r(1ll << 30, false, 4 * kAnImage, 8);
        r.set_main();
        const Read x = read_from_zero(r, p1);
        r.pool.put_ok = false;
        const size_t l = r.written.size();
        check(r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {}) == nullptr && !r.serve.failed() &&
                  r.pool.frees == 1 && r.pool.live.empty() && x.tail->kv != nullptr && r.host.gives == 1,
              "pool: an image's copy that did not go costs the image, not the request: the capture is skipped, the GPU is well");
        check(r.lines_are(l, {kTree + "the capture at 70 is skipped: the copy did not go\n", kStructure}), "pool: the line");
    }
    {
        // the write-back declines the branch: the capture copies it out as it always did
        Rig r(1ll << 30, false, 4 * kAnImage, 8);
        r.set_main();
        r.pool.stage_ok = false;
        const size_t l0 = r.written.size();
        const Read x = read_from_zero(r, p1);
        check(x.root != nullptr && r.pool.allocs == 1 && r.pool.puts == 2 && r.pool.stages == 2 && r.pool.held.empty() &&
                  !on_the_way(x.root) && !on_the_way(x.tail) && x.root->kv->layers[0].k.size() == 30 * 16,
              "pool: what the write-back declines, the capture copies out itself");
        check(r.since(l0).size() == 9 && r.says(kTree + "an image of the pool is made for the path up to 0 (1 MiB of room)\n") &&
                  r.says(kTree + "the write-back declines the branch of the capture at 30 (the image does not hold these cells): it is "
                                 "copied out as before\n") &&
                  r.says(kTree + "the write-back declines the branch of the capture at 46 (the image does not hold these cells): it is "
                                 "copied out as before\n") &&
                  r.says(capture_line_p("the root at 30 (K/V of the branch, the state)", "1 vertices, 1 nodes, 0 MiB", false)),
              "pool: the lines: the image, why the write-back declined (a line a capture), and no `written back`");
        check(r.serve.pool_figures().declined == 2, "pool: the declined branches are counted");
    }
    {
        // the write-back failed: a mount finds it before anything is read - nothing half-written stays in the tree - and
        // the prompt is read from token 0
        Rig r(1ll << 30, true, 4 * kAnImage, 8);
        r.set_main();
        read_from_zero(r, p1);
        r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        r.serve.resident(60);
        r.pool.unwell = true;
        const size_t l = r.written.size();
        const Arrival a = r.serve.arrive(p2, {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        check(r.serve.mount(r.host, a, err) == Mount::invalid && err.empty() && r.pool.gets == 0 && r.host.moved_from == -1 &&
                  r.serve.tree().stats().vertices == 0 && r.pool.live.empty() && r.pool.frees == 1 && r.pool.held.empty() &&
                  r.serve.pool_figures().writeback_failed,
              "pool: a write-back that failed is found before anything is read: the tree's nodes and branches go");
        check(r.lines_are(l, {kMountsNode, kStructure,
                             kTree + "a branch's write-back failed: the tree's nodes and branches go too, and the prompt is read from token 0\n",
                             kStructure}),
              "pool: the lines");
    }
    {
        // the write-back failed, and a capture's pruning is what frees a branch: the pruning waits for the write-back
        // first (what it frees has landed, or failed for good), finds it failed, and everything goes
        Rig r(1ll << 30, false, 4 * kAnImage, 8);
        r.set_main();
        const Read x = read_from_zero(r, p1);
        CkptVertex* const g_old = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        // the reply is discarded and another is made from the prompt end: the first reply's node stays as a side path
        const Seq live1b = with_reply(p1, 15, 200);
        r.serve.main().tip = x.tail;
        r.serve.tree().set_tip(x.tail);
        CkptVertex* const g_new = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 65, live1b, {});
        r.serve.resident(65);
        check(g_new != nullptr && g_old->kv != nullptr && r.pool.allocs == 2 && r.pool.held.size() == 4 && r.pool.flushes == 0,
              "pool: the side path's image and this one's, four branches on their way");
        r.pool.unwell = true;
        const Seq p3 = cat(live1b, tool_msg(), header());
        const Arrival a = r.serve.arrive(p3, {}, true, live1b, {}, true, true, 0);
        const int64_t need = 1024 + 71 * 4 + 6 * 16 + sizeof(ConversationKv);
        r.serve.tree().set_budget(r.serve.tree().bytes() - (int64_t) g_old->kv->bytes() + need);
        const size_t l = r.written.size();
        check(a.from_live && r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 71, p3, {}) == nullptr &&
                  !r.pool.flush_at.empty() && r.pool.flush_at[0] == l && r.serve.tree().stats().vertices == 0 &&
                  r.serve.tree().tip() == nullptr && r.serve.main().tip == nullptr && r.pool.live.empty() && r.pool.frees == 2,
              "pool: the pruning waited for the write-back before it freed the branch, found it failed, and everything went");
        check(r.lines_are(l, {kTree + "for the capture at 71 the budget lets a tail go: from the leaf at 70 up to 46, 24 tokens of K/V, 1 node, idle # s, 0 MiB\n",
                             kTree + "a branch's write-back failed: the tree's nodes and branches go too\n",
                             kStructure}),
              "pool: the lines");
    }
    {
        // a session file's conversation becomes the session's while an image holds its path: the next request goes on
        // from the session's end, and its capture binds the path's image again - no image is made
        Rig r(1ll << 30, false, 4 * kAnImage, 8);
        r.set_main();
        read_from_zero(r, p1);
        CkptVertex* const g1 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        ConversationCheckpoint file_state;
        file_state.gdn.assign(5, 2);
        check(r.serve.ingest(r.host, live1, {}, true, 0, &file_state) == nullptr && r.pool.flushes == 0,
              "pool: the file's conversation is the session's (nothing to capture)");
        const Seq p3 = cat(live1, tool_msg(), header());
        const Arrival a = r.serve.arrive(p3, {}, true, live1, {}, true, true, 0);
        const size_t l = r.written.size();
        CkptVertex* const p_3 = r.serve.capture(r.host, r.serve.main(), CkptPoint::PromptEnd, 76, p3, {});
        check(a.from_live && a.node == g1 && p_3 != nullptr && r.pool.allocs == 1 && r.pool.puts == 4 && r.pool.put_from == 70 &&
                  r.pool.put_upto == 76 && r.since(l).size() == 2 && !on_the_way(g1) && on_the_way(p_3),
              "pool: after the file's conversation the path's image is the request's again (rewound to the capture's parent)");
    }
    {
        // a slot's capture is the host tree's, as without the pool (the images mirror the main session alone)
        Rig r(1ll << 30, false, 4 * kAnImage, 8);
        r.set_main();
        r.serve.resize_slots(2);
        const Read x = read_from_zero(r, p1);
        const Seq live1 = with_reply(p1, 200, 100);
        const size_t l0 = r.written.size();
        r.serve.slot_admit(0, r.slot_ss[0].ss(), nullptr, true, 0, 7, true);
        r.serve.slot_end(0, 7);
        CkptVertex* const g_slot = r.serve.slot_capture(r.host, 0, live1);
        check(g_slot != nullptr && g_slot->parent == x.tail && r.pool.puts == 2 && r.pool.stages == 2 && !on_the_way(g_slot),
              "pool: a slot's capture goes to the host tree directly");
        check(r.lines_are(l0, {"strata serve: ckpt tree (slot 0): captured the generation end at 250 (K/V of the branch, the state) in # ms: sync #, "
                              "state #, K/V #, image #; tree: 3 vertices, 3 nodes, 0 MiB\n", kStructure}),
              "pool: the slot's line");
    }
    {
        // a path under the minimum (16384 cells, the default) gets no image: its branches are cheap to copy as they are
        Rig r(1ll << 30, false, 4 * kAnImage);
        r.set_main();
        const Read x = read_from_zero(r, p1);
        r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, 70, live1, {});
        check(r.pool.allocs == 0 && r.pool.puts == 0 && r.pool.stages == 0 && !on_the_way(x.root) && r.host.takes == 3,
              "pool: a short path: no image, nothing staged");
        r.serve.resident(60);
        const Arrival a = r.serve.arrive(p2, {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        r.serve.mount(r.host, a, err);
        check(r.pool.allocs == 0 && r.pool.gets == 0 && r.host.moved_from == 0, "pool: a short path mounts from the host tree, and no image is made for it");
    }
    {
        // the startup line says the pool's budget
        Rig r(1ll << 30, false, 4480ll << 20, 8);
        check(r.serve.startup_line() ==
                  "strata serve: ckpt tree: on, tree 1024 MiB, images 4480 MiB, state ring 0 slots (--ckpt 1024:4480); "
                      "log format " + std::to_string(kLogFormat) +
                      "; a tool result is a round of tool or user turns with a tool turn in it (the tokenizer's ids 13766 "
                      "and 846); the chain of checkpoints and the parked conversations are off\n",
              "pool: the startup line's images clause");
        Config asked;   // asked for, but the card or the layout said no (the engine sets image_bytes back to 0): said as 0
        asked.budget_bytes = 1024ll << 20;
        asked.spec = "1024:4480";
        CkptServe s(asked, [](const std::string&) {});
        check(s.startup_line().find("images 0 MiB") != std::string::npos, "pool: the images clause says 0 without them");
    }
}

// ---- the pool's admission (the design document's §22): a new image takes the place of strictly smaller ones only,
// and when those together would not make room none goes - the path takes the host tree.  The fake's image is 64 bytes
// a cell and its room ceil(cells / 8192) * 8192 + 8192 (image_room): a path under 8,192 cells has 16,384 of room
// (1 MiB), one under 16,384 has 24,576 (1.5 MiB), one under 24,576 has 32,768 (2 MiB), one under 32,768 has 40,960
// (2.5 MiB).  The lines say a room in whole MiB, rounded down (a 1.5 MiB image is \"1 MiB\" to them).  Two paths of
// the production's shape stand in for its two sessions: a long one (A, 2 MiB) and a short one (B, 1.5 MiB); a 3 MiB
// pool holds either alone and not the pair, as 4480 MiB holds neither 3422 + 1665.
namespace {
constexpr int64_t kSmall = 6050, kShort = 12050, kLong = 20050, kHuge = 30050;   // 1, 1.5, 2 and 2.5 MiB of room
constexpr size_t kMiB = 1ull << 20;
/// A chat of `cells` tokens read from token 0, its generation end captured: the capture makes the path's image (with
/// room for the path) and its branch goes into it.  Another chat before it is what makes the session another's
CkptVertex* a_chat(Rig& r, int32_t base, int64_t cells) {
    Seq live = first_prompt(base);
    while ((int64_t) live.size() < cells) live = cat(live, run((int64_t) live.size(), 2000, base + 500));
    (void) r.serve.arrive(live, {}, false, {}, {}, true, true, 0);
    CkptVertex* const g = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
    r.serve.resident((int64_t) live.size());
    return g;
}
/// The chat's next turn (a user message after its reply), mounted: whether the K/V came out of an image
bool mounts_from_image(Rig& r, CkptVertex* g, int32_t base, int64_t cells) {
    Seq live = first_prompt(base);
    while ((int64_t) live.size() < cells) live = cat(live, run((int64_t) live.size(), 2000, base + 500));
    const size_t gets = (size_t) r.pool.gets;
    r.serve.resident(60);   // (another chat filled the session)
    const Arrival a = r.serve.arrive(cat(live, user_msg(), header()), {}, true, run(0, 60, 7), {}, true, true, 0);
    std::string err;
    return a.node == g && r.serve.mount(r.host, a, err) == Mount::mounted && err.empty() && r.pool.gets == gets + 1;
}
const std::string kKeptLarger(const std::string& cells, const std::string& mib, const std::string& smaller) {
    return kTree + "no image with room for " + cells + " cells (" + mib + " MiB): the pool keeps its larger images: " + smaller +
           " MiB of smaller ones would not make room\n";
}
std::string mib(size_t bytes) { return std::to_string(bytes >> 20); }
/// A path's image (2 MiB of room, its tip at 20050) is the pool's with another path's (1.5 MiB); `live` is the path
/// grown past the image's room (33050 tokens), not captured yet
CkptVertex* a_path_past_its_image(Rig& r, Seq& live) {
    (void) a_chat(r, 900, kShort);
    CkptVertex* const g_a = a_chat(r, 100, kLong);
    check(g_a != nullptr && r.pool.allocs == 2 && r.pool.frees == 0 && r.pool.live.size() == 2 && r.pool.have() == 7 * kMiB / 2,
          "covered: the other path's image (1.5 MiB) and the path's (2 MiB) are the pool's");
    live = first_prompt(100);
    while ((int64_t) live.size() < kLong) live = cat(live, run((int64_t) live.size(), 2000, 600));
    live = cat(live, run(kLong, 13000, 800));
    return g_a;
}
/// ... and the growth was refused by the card: the capture took the host tree, and the image stayed as it was
CkptVertex* outgrown(Rig& r, Seq& live) {
    CkptVertex* const g_a = a_path_past_its_image(r, live);
    r.pool.card_room = false;
    CkptVertex* const v = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
    r.pool.card_room = true;
    check(v != nullptr && (int64_t) live.size() == 33050 && v->parent == g_a && r.pool.allocs == 2 && r.pool.frees == 0 &&
              r.pool.live.size() == 2 && r.serve.pool_figures().grown == 0 &&
              r.says(kTree + "no image with room for 49152 cells (3 MiB): the card has not 3 MiB more to give\n"),
          "covered: the card has no room for the growth: the capture takes the host tree, the image stays as it was");
    return v;
}
/// A path's image held the same cells as the one made for the path after it, up to less: it is nobody's now
void the_pool_covered() {
    // A path's image (2 MiB of room, its tip at 20050) is the pool's with another path's (1.5 MiB), in a 5 MiB pool.
    // The path outgrew its image and the card had no room for the bigger one: that capture took the host tree and the
    // image stayed as it was - its tip is above the capture's vertex now.  Whatever image is made for the path next is
    // made for a parent the old tip is above: the old image held the same path's cells, up to less, and goes for the
    // new one before the pool is asked for room (the other path's image is the smaller one: asked first, it would go)
    const std::string a_goes = kTree + "the pool lets an image go: the path up to " + std::to_string(kLong) +
                               " (2 MiB): the image made for the path up to 33050 holds all of it\n";
    const std::string b_made = kTree + "an image of the pool is made for the path up to 33050 (3 MiB of room)\n";
    {
        // the path's next capture is below the vertex the old tip is above: a new image is made for it
        Rig r(1ll << 30, false, 5 * kMiB, 8);
        r.set_main();
        Seq live;
        (void) outgrown(r, live);
        live = cat(live, run((int64_t) live.size(), 1000, 801));
        CkptVertex* const v2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        check(v2 != nullptr && r.pool.allocs == 3 && r.pool.frees == 1 && r.pool.live.size() == 2 && r.pool.live[0]->cells == 24576 &&
                  r.pool.live[1]->cells == 49152 && r.pool.have() == 9 * kMiB / 2 && r.says(a_goes) && r.says(b_made) &&
                  r.serve.pool_figures().evicted == 0 && r.serve.pool_figures().covered == 1,
              "covered: the image made for a capture takes the old one's place; the other path's, the smaller, stays");
    }
    {
        // ... and where the pool has room to spare, nothing is asked to give room: the old image goes all the same,
        // once the new one is made
        Rig r(1ll << 30, false, 8 * kMiB, 8);
        r.set_main();
        Seq live;
        (void) outgrown(r, live);
        live = cat(live, run((int64_t) live.size(), 1000, 801));
        CkptVertex* const v2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        check(v2 != nullptr && r.pool.allocs == 3 && r.pool.frees == 1 && r.pool.live.size() == 2 && r.pool.live[0]->cells == 24576 &&
                  r.pool.live[1]->cells == 49152 && r.pool.have() == 9 * kMiB / 2 && r.says(a_goes) && r.says(b_made) &&
                  r.serve.pool_figures().evicted == 0 && r.serve.pool_figures().covered == 1,
              "covered: with room to spare the old image goes once the new one is made");
    }
    {
        // a request mounts the vertex below the old tip (another chat holds the session): no image holds the vertex's
        // path, the K/V comes up from the host tree, and the image made at the mount is the path's
        Rig r(1ll << 30, false, 5 * kMiB, 8);
        r.set_main();
        Seq live;
        CkptVertex* const v = outgrown(r, live);
        r.serve.resident(60);   // (another chat filled the session)
        const Arrival a = r.serve.arrive(cat(live, user_msg(), header()), {}, true, run(0, 60, 7), {}, true, true, 0);
        std::string err;
        check(a.node == v && !a.from_live && a.resume == 33050 && r.serve.mount(r.host, a, err) == Mount::mounted && err.empty() &&
                  r.pool.gets == 0 && r.pool.allocs == 3 && r.pool.frees == 1 && r.pool.live.size() == 2 &&
                  r.pool.live[0]->cells == 24576 && r.pool.live[1]->cells == 49152 && r.pool.have() == 9 * kMiB / 2 &&
                  r.says(a_goes) && r.says(b_made) && r.serve.pool_figures().evicted == 0 && r.serve.pool_figures().covered == 1,
              "covered: the image made at a mount takes the old one's place; the other path's, the smaller, stays");
    }
}
}  // namespace

void the_pool_admission() {
    {
        // A (2 MiB) is in a 3 MiB pool; B (1.5 MiB) arrives.  B is smaller: it may not take A's place, and the pool has
        // no smaller image to let go - B goes without an image (said in a line), A stays, nothing is let go.  A's next
        // turn is a hit out of its image
        Rig r(1ll << 30, false, 3 * kMiB, 8);
        r.set_main();
        CkptVertex* const g_a = a_chat(r, 100, kLong);
        check(g_a != nullptr && r.pool.allocs == 1 && r.pool.have() == 2 * kMiB, "admission: A's image is made (2 MiB of a 3 MiB pool)");
        const size_t l1 = r.written.size();
        CkptVertex* const g_b = a_chat(r, 900, kShort);
        check(g_b != nullptr && r.pool.allocs == 1 && r.pool.frees == 0 && r.pool.live.size() == 1 && r.pool.puts == 1 &&
                  r.serve.pool_figures().evicted == 0 && r.serve.pool_figures().made == 1 && r.since(l1).size() == 5 &&
                  r.since(l1)[2] == kKeptLarger("24576", "1", "0") &&
                  r.since(l1)[3] == capture_line_p("the generation end at " + std::to_string(kShort) + " (K/V of the branch, the state)",
                                                   "2 vertices, 2 nodes, 0 MiB", false),
              "admission: a smaller image does not take a larger one's place: B goes without, A stays, nothing is let go");
        check(mounts_from_image(r, g_a, 100, kLong) && r.pool.allocs == 1 && r.pool.frees == 0 && r.serve.pool_figures().hits == 1,
              "admission: A's next turn mounts from A's image (B's arrival cost A nothing)");
        const CkptServe::PoolFigures f = r.serve.pool_figures();
        check(f.images == 1 && f.image_bytes == 2 * kMiB && f.made == 1 && f.evicted == 0 && f.hits == 1 && f.grown == 0,
              "admission: the figures: one image made, none let go, one hit");
    }
    {
        // B (1.5 MiB) is in the pool; A (2 MiB) arrives.  A is larger: B goes for it, the one line saying so.  From
        // then on B is the smaller one: its return makes nothing, A stays, and A's turn after it is still a hit
        Rig r(1ll << 30, false, 3 * kMiB, 8);
        r.set_main();
        (void) a_chat(r, 900, kShort);
        check(r.pool.allocs == 1 && r.pool.have() == 3 * kMiB / 2, "admission: B's image is made (1.5 MiB)");
        const size_t l1 = r.written.size();
        CkptVertex* const g_a = a_chat(r, 100, kLong);
        const std::string b_goes = kTree + "the pool lets an image go: the path up to " + std::to_string(kShort) + " (" +
                                   mib(3 * kMiB / 2) + " MiB), for a larger one\n";
        check(g_a != nullptr && r.pool.allocs == 2 && r.pool.frees == 1 && r.pool.live.size() == 1 && r.pool.have() == 2 * kMiB &&
                  r.serve.pool_figures().evicted == 1 && r.serve.pool_figures().made == 2 && r.since(l1).size() == 6 &&
                  r.since(l1)[2] == b_goes && r.since(l1)[3] == kTree + "an image of the pool is made for the path up to 0 (2 MiB of room)\n" &&
                  r.since(l1)[4] == capture_line_p("the generation end at " + std::to_string(kLong) + " (K/V of the branch, the state)",
                                                   "2 vertices, 2 nodes, 0 MiB", true),
              "admission: a larger image takes a smaller one's place: B goes for A");
        const size_t l2 = r.written.size();
        (void) a_chat(r, 950, kShort);   // (a chat of B's size: its path has no image)
        check(r.pool.allocs == 2 && r.pool.frees == 1 && r.pool.live.size() == 1 && r.serve.pool_figures().evicted == 1 &&
                  r.since(l2).size() == 5 && r.since(l2)[2] == kKeptLarger("24576", "1", "0"),
              "admission: the smaller one's return does not trade the pool back");
        check(mounts_from_image(r, g_a, 100, kLong) && r.pool.frees == 1 && r.serve.pool_figures().hits == 1,
              "admission: A's turn after B's return is still a hit");
    }
    {
        // two images of one size: neither takes the other's place (they would trade the pool back and forth, and
        // neither path would ever be found)
        Rig r(1ll << 30, false, 3 * kMiB, 8);
        r.set_main();
        CkptVertex* const g_a = a_chat(r, 100, kLong);
        const size_t l = r.written.size();
        (void) a_chat(r, 300, kLong);
        check(r.pool.allocs == 1 && r.pool.frees == 0 && r.pool.live.size() == 1 && r.serve.pool_figures().evicted == 0 &&
                  r.since(l).size() == 5 && r.since(l)[2] == kKeptLarger("32768", "2", "0"),
              "admission: two of a size: the second goes without, the first stays");
        check(mounts_from_image(r, g_a, 100, kLong) && r.pool.frees == 0, "admission: two of a size: the first is still found");
    }
    {
        // the pool holds a large image and two small ones (2 + 1 + 1 MiB, full); a 1.5 MiB image wants in.  Room is
        // made from the small ones only - both, for one is not 1.5 MiB - and the large one is not touched: it is
        // still found after it
        Rig r(1ll << 30, false, 4 * kMiB, 8);
        r.set_main();
        CkptVertex* const g_a = a_chat(r, 100, kLong);    // 2 MiB
        (void) a_chat(r, 300, kSmall);                     // 1 MiB
        (void) a_chat(r, 500, kSmall);                     // 1 MiB: the pool is full
        check(r.pool.have() == 4 * kMiB && r.pool.live.size() == 3, "admission: 2 + 1 + 1 MiB fill a 4 MiB pool");
        const size_t l = r.written.size();
        (void) a_chat(r, 700, kShort);                    // 1.5 MiB
        const std::string small_goes = kTree + "the pool lets an image go: the path up to " + std::to_string(kSmall) +
                                       " (1 MiB), for a larger one\n";
        check(r.pool.allocs == 4 && r.pool.frees == 2 && r.pool.live.size() == 2 && r.pool.have() == 2 * kMiB + 3 * kMiB / 2 &&
                  r.serve.pool_figures().evicted == 2 && r.since(l).size() == 7 && r.since(l)[2] == small_goes &&
                  r.since(l)[3] == small_goes && r.since(l)[4] == kTree + "an image of the pool is made for the path up to 0 (1 MiB of room)\n",
              "admission: room is made from the small ones, as many as it takes; the large one is not touched");
        check(mounts_from_image(r, g_a, 100, kLong) && r.pool.frees == 2, "admission: the large one is still found after it");
    }
    {
        // a 2.5 MiB image is larger than the 2 MiB one too: both smaller ones may go for it, and do (1 MiB is not
        // 2.5).  This is the rule - a larger image takes the place of a run of smaller ones - not a failure of it
        Rig r(1ll << 30, false, 3 * kMiB, 8);
        r.set_main();
        (void) a_chat(r, 100, kLong);                     // 2 MiB
        (void) a_chat(r, 300, kSmall);                    // 1 MiB: the pool is full
        const size_t l = r.written.size();
        (void) a_chat(r, 700, kHuge);                     // 2.5 MiB
        check(r.pool.allocs == 3 && r.pool.frees == 2 && r.pool.live.size() == 1 && r.pool.have() == 5 * kMiB / 2 &&
                  r.serve.pool_figures().evicted == 2 && r.since(l).size() == 7 &&
                  r.since(l)[2] == kTree + "the pool lets an image go: the path up to " + std::to_string(kSmall) + " (1 MiB), for a larger one\n" &&
                  r.since(l)[3] == kTree + "the pool lets an image go: the path up to " + std::to_string(kLong) + " (2 MiB), for a larger one\n" &&
                  r.since(l)[4] == kTree + "an image of the pool is made for the path up to 0 (2 MiB of room)\n",
              "admission: an image larger than all of them takes the smaller ones' place, the smallest first, as many as it takes");
    }
    {
        // the smaller ones together do not make room: none goes.  (2.5 MiB and 1 MiB in a 4 MiB pool; another 2.5 MiB
        // image wants in: it is not larger than the 2.5 MiB one, so only the 1 MiB image may go - and 1 MiB is not
        // the 2 MiB it would take.  Nothing is let go, and both are still found)
        Rig r(1ll << 30, false, 4 * kMiB, 8);
        r.set_main();
        CkptVertex* const g_h = a_chat(r, 700, kHuge);    // 2.5 MiB
        CkptVertex* const g_s = a_chat(r, 300, kSmall);   // 1 MiB
        check(r.pool.live.size() == 2 && r.pool.have() == 5 * kMiB / 2 + kMiB, "admission: 2.5 MiB and 1 MiB sit in a 4 MiB pool");
        const size_t l = r.written.size();
        (void) a_chat(r, 900, kHuge);                     // another 2.5 MiB
        check(r.pool.allocs == 2 && r.pool.frees == 0 && r.pool.live.size() == 2 && r.serve.pool_figures().evicted == 0 &&
                  r.since(l).size() == 5 && r.since(l)[2] == kKeptLarger("40960", "2", "1"),
              "admission: the smaller ones together would not make room: none of them goes");
        check(mounts_from_image(r, g_h, 700, kHuge) && mounts_from_image(r, g_s, 300, kSmall) && r.pool.frees == 0,
              "admission: nothing was let go, and both are still found");
    }
    {
        // the image let go had a branch on its way to the host tree: it lands first (nothing is read from a freed
        // image), as before the rule - the flush is asked before the line that lets it go
        Rig r(1ll << 30, false, 3 * kMiB, 8);
        r.set_main();
        (void) a_chat(r, 900, kShort);
        check(r.pool.held.size() == 1 && r.pool.flushes == 0, "admission: B's branch is on its way");
        (void) a_chat(r, 100, kLong);
        check(r.pool.frees == 1 && r.pool.flushes == 1 && r.pool.held.size() == 1 && r.pool.violations == 0 &&
                  r.pool.flush_at.size() == 1 && r.says(kTree + "the pool lets an image go: the path up to " + std::to_string(kShort) + " ("),
              "admission: the image let go had its branch landed first; the new image's own is on its way");
    }
    {
        // the pool (3 MiB) holds B (2 MiB) and A's own 1 MiB image; A comes back asking room for 1.5 MiB.  A's image
        // was let go with B's arrival (the session was B's), so this is a NEW image for A's path, not a growth of the
        // old one: the old 1 MiB image still counts.  The shortfall is 2 + 1.5 - 3 = 1.5 MiB; B is larger than what is
        // asked and may not go, and the only image smaller than 1.5 MiB is A's own 1 MiB one, which would not make
        // room - so none goes.  B stays, A's old image stays, and the capture's branch takes the host tree
        Rig r(1ll << 30, false, 3 * kMiB, 8);
        r.set_main();
        (void) a_chat(r, 900, kLong);                      // B: 2 MiB
        (void) a_chat(r, 100, kSmall);                     // A: 1 MiB
        check(r.pool.have() == 3 * kMiB && r.pool.live.size() == 2, "admission: 2 MiB and 1 MiB fill the pool");
        const size_t l = r.written.size();
        (void) a_chat(r, 100, kShort);                     // the same chat again: A asks for room for 1.5 MiB
        check(r.serve.pool_figures().grown == 0 && r.pool.frees == 0 && r.pool.live.size() == 2 && r.pool.have() == 3 * kMiB &&
                  r.pool.allocs == 2 && r.serve.pool_figures().evicted == 0 && r.since(l).size() == 5 &&
                  r.since(l)[2] == kKeptLarger("24576", "1", "1"),
              "admission: 1.5 MiB asked of a full pool of 2 MiB and 1 MiB: the smaller 1 MiB would not make room, none goes");
    }
    {
        // ... and it stops as soon as there is room: the pool (5 MiB) holds 2 + 1 + 1 MiB; a 1.5 MiB image wants in,
        // half a MiB is short, ONE of the 1 MiB images makes that - and the other stays (2 + 1 + 1.5 of 5 MiB after)
        Rig r(1ll << 30, false, 5 * kMiB, 8);
        r.set_main();
        (void) a_chat(r, 100, kLong);                     // 2 MiB
        (void) a_chat(r, 300, kSmall);                    // 1 MiB
        (void) a_chat(r, 500, kSmall);                    // 1 MiB
        check(r.pool.have() == 4 * kMiB && r.pool.live.size() == 3, "admission: 2 + 1 + 1 MiB in a 5 MiB pool");
        const size_t l = r.written.size();
        (void) a_chat(r, 700, kShort);                    // 1.5 MiB
        check(r.pool.allocs == 4 && r.pool.frees == 1 && r.pool.live.size() == 3 && r.pool.have() == 9 * kMiB / 2 &&
                  r.serve.pool_figures().evicted == 1 && r.since(l).size() == 6 &&
                  r.since(l)[2] == kTree + "the pool lets an image go: the path up to " + std::to_string(kSmall) + " (1 MiB), for a larger one\n" &&
                  r.since(l)[3] == kTree + "an image of the pool is made for the path up to 0 (1 MiB of room)\n",
              "admission: it lets go as few as make room, and no more: one 1 MiB image, the other stays");
    }
    {
        // a growth: the image the new one replaces is of no account - neither as room the pool has, nor as one that
        // may go.  B (2 MiB) is in a 4 MiB pool; chat A's path grows in the session, capture by capture, past its
        // image's room (16,384 cells) into a 2 MiB image.  2 + 2 is the pool: nothing is let go - the old 1 MiB image
        // goes only as the new one's replaced one, and B, of the new image's own size, is not touched.  (The old
        // image counted as room the pool has would have made a MiB short of it, and had the old image go "for a
        // larger one" - a line the truth never writes)
        Rig r(1ll << 30, false, 4 * kMiB, 8);
        r.set_main();
        (void) a_chat(r, 900, kLong);                     // B: 2 MiB
        Seq live = first_prompt(100);
        while ((int64_t) live.size() < kSmall) live = cat(live, run((int64_t) live.size(), 2000, 600));
        (void) r.serve.arrive(live, {}, false, {}, {}, true, true, 0);
        (void) r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        check(r.pool.have() == 3 * kMiB && r.pool.live.size() == 2, "admission (growth): 2 MiB and A's 1 MiB sit in a 4 MiB pool");
        const size_t l = r.written.size();
        while ((int64_t) live.size() < 18050) {
            live = cat(live, run((int64_t) live.size(), 2000, 600));
            (void) r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        }
        check(r.serve.pool_figures().grown == 1 && r.pool.frees == 1 && r.pool.allocs == 3 && r.pool.live.size() == 2 &&
                  r.pool.have() == 4 * kMiB && r.serve.pool_figures().evicted == 0 && !r.since(l).empty() &&
                  !r.says("for a larger one") && !r.says("the pool keeps its larger images") &&
                  r.says(kTree + "the image of the path up to " + std::to_string(16050) + " is grown (2 MiB of room)\n"),
              "admission (growth): the replaced image is of no account: 2 + 2 is the pool, nothing let go, B untouched");
        (void) l;
    }
}

// ---- the startup line, what does not go with the tree, the two positions
void the_flags() {
    Config c;
    c.budget_bytes = 16384ll << 20;
    c.spec = "16384";
    CkptServe s(c, [](const std::string&) {});
    check(s.startup_line() ==
              "strata serve: ckpt tree: on, tree 16384 MiB, images 0 MiB, state ring 0 slots (--ckpt 16384); log format " +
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
    int64_t host = 0, images = 0, ring = 0;
    std::string why;
    check(ckpt_spec_parse("16384", host, images, ring, why) && host == 16384 && images == 0 && ring == -1 &&
              ckpt_spec_parse("16384:4480", host, images, ring, why) && host == 16384 && images == 4480 && ring == -1 &&
              ckpt_spec_parse("16384:4480:6", host, images, ring, why) && host == 16384 && images == 4480 && ring == 6 &&
              ckpt_spec_parse("16384::6", host, images, ring, why) && host == 16384 && images == 0 && ring == 6 &&
              ckpt_spec_parse("16384:", host, images, ring, why) && host == 16384 && images == 0 && ring == -1 &&
              ckpt_spec_parse("0", host, images, ring, why) && host == 0 && images == 0 && ring == -1 &&
              ckpt_spec_parse("4:8:0", host, images, ring, why) && host == 4 && images == 8 && ring == 0 &&
              ckpt_spec_parse("16:4480:16", host, images, ring, why) && ring == 16,
          "flags: the spec parses, a missing tail is 0 and a missing ring is the environment's");
    check(!ckpt_spec_parse("0:4480", host, images, ring, why) && why.find("off") != std::string::npos &&
              !ckpt_spec_parse("0::6", host, images, ring, why) &&
              !ckpt_spec_parse("16384:4480:17", host, images, ring, why) && why.find("16") != std::string::npos &&
              !ckpt_spec_parse("12x", host, images, ring, why) &&
              !ckpt_spec_parse("-1", host, images, ring, why) &&
              !ckpt_spec_parse(":4480", host, images, ring, why) &&
              !ckpt_spec_parse("", host, images, ring, why) &&
              !ckpt_spec_parse("99999999999999999", host, images, ring, why) &&
              !ckpt_spec_parse("16384:4480:6:9", host, images, ring, why) && why.find("three") != std::string::npos &&
              !ckpt_spec_parse("16384:4480:6:", host, images, ring, why),
          "flags: the spec refuses a tree off with extras, a wide ring, junk, overflow and a fourth field");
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
const std::string kKeptLargerCard(const std::string& cells, const std::string& mib, const std::string& smaller,
                                  const std::string& card) {
    return kTree + "no image with room for " + cells + " cells (" + mib + " MiB): the pool keeps its larger images: " + smaller +
           " MiB of smaller ones would not make room (the card has " + card + " MiB more to give)\n";
}
/// The card's side is in the rule before anything is let go: the pool asks the host what the card can still give
/// (Pool::room), and the shortfall is the budget's or the card's, whichever is more.  So no image goes for one the
/// card would refuse, and where the card is short, a smaller image goes for the larger one as the rule always had it
void the_pool_card() {
    const std::string a_goes = kTree + "the pool lets an image go: the path up to " + std::to_string(kLong) +
                               " (2 MiB): the image made for the path up to 33050 holds all of it\n";
    const std::string x_goes = kTree + "the pool lets an image go: the path up to " + std::to_string(kShort) +
                               " (1 MiB), for a larger one\n";
    // in a 4 MiB pool the growth's refusal comes by the rule itself (the card gives nothing, and the other path's image
    // is all there is smaller): nothing goes, the image stays as it was; then the card's room comes back
    const auto stale = [](Rig& r, Seq& live) {
        (void) a_path_past_its_image(r, live);
        r.pool.card_room_bytes = 0;
        (void) r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        r.pool.card_room_bytes = 5 * (int64_t) kMiB;
        check(r.pool.frees == 0 && r.pool.live.size() == 2 && r.serve.pool_figures().grown == 0,
              "card: the growth is refused with nothing let go (the card gives nothing, the smaller one would not make room)");
    };
    {
        // the pool has room to spare (3.5 of 8 MiB), the card 1.5 MiB: the new image (3 MiB) is short of 1.5 - the
        // covered image's 2 MiB.  It goes before the card is asked, the other path's stays, the image is made
        Rig r(1ll << 30, false, 8 * kMiB, 8);
        r.set_main();
        Seq live;
        (void) outgrown(r, live);
        r.pool.card_room_bytes = 3 * kMiB / 2;
        live = cat(live, run((int64_t) live.size(), 1000, 801));
        CkptVertex* const v2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        check(v2 != nullptr && r.pool.allocs == 3 && r.pool.frees == 1 && r.pool.live.size() == 2 && r.pool.live[0]->cells == 24576 &&
                  r.pool.live[1]->cells == 49152 && r.pool.card_room_bytes == (int64_t) (kMiB / 2) && r.says(a_goes) &&
                  r.serve.pool_figures().covered == 1 && r.serve.pool_figures().evicted == 0,
              "card: short of what the covered image holds, that one goes for the new one; the other path's stays");
    }
    {
        // ... and where even all the smaller ones (3.5 MiB) would not make room on the card (1 MiB) for 5 MiB: none
        // goes, and the card is not asked
        Rig r(1ll << 30, false, 8 * kMiB, 8);
        r.set_main();
        Seq live;
        CkptVertex* const v = outgrown(r, live);
        r.pool.card_room_bytes = (int64_t) kMiB;
        live = cat(live, run((int64_t) live.size(), 33000, 801));   // 66050: 5 MiB of room
        const size_t l = r.written.size();
        const int tries = r.pool.alloc_tries;
        CkptVertex* const v2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        check(v2 != nullptr && v2->parent == v && r.pool.alloc_tries == tries && r.pool.frees == 0 && r.pool.live.size() == 2 &&
                  r.pool.have() == 7 * kMiB / 2 && r.since(l).size() == 3 && r.since(l)[0] == kKeptLargerCard("81920", "5", "3", "1") &&
                  r.serve.pool_figures().covered == 0 && r.serve.pool_figures().evicted == 0,
              "card: the smaller ones would not make room on the card either: none goes, the card is not asked");
    }
    {
        // a growth the card is 0.5 MiB short of, with another path's 1.5 MiB image the one smaller than it: that one
        // goes for the larger one and the growth is made - not left for a new image to be made beside the old one
        Rig r(1ll << 30, false, 8 * kMiB, 8);
        r.set_main();
        Seq live;
        CkptVertex* const g_a = a_path_past_its_image(r, live);
        r.pool.card_room_bytes = 5 * kMiB / 2;
        CkptVertex* const v = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        check(v != nullptr && v->parent == g_a && r.pool.allocs == 3 && r.pool.frees == 2 && r.pool.live.size() == 1 &&
                  r.pool.live[0]->cells == 49152 && r.says(x_goes) &&
                  r.says(kTree + "the image of the path up to " + std::to_string(kLong) + " is grown (3 MiB of room)\n") &&
                  r.serve.pool_figures().grown == 1 && r.serve.pool_figures().evicted == 1 && r.serve.pool_figures().covered == 0,
              "card: a smaller image makes room on the card for a growth: it goes for the larger one, the growth is made");
    }
    {
        // the card has room (5 MiB) and the 3 MiB budget asks what the one smaller image (the path's own 1 MiB) would
        // not make for a 2 MiB one, the other path's 2 MiB being as large: the rule goes by the budget - none goes, the
        // covered image stays too (the new one is not made), and the line does not blame the card
        Rig r(1ll << 30, false, 3 * kMiB, 8);
        r.set_main();
        (void) a_chat(r, 900, kLong);                       // the other path's: 2 MiB
        (void) a_chat(r, 100, kSmall);                      // the path's: 1 MiB
        r.pool.card_room_bytes = 5 * kMiB;
        Seq live = first_prompt(100);
        while ((int64_t) live.size() < kLong) live = cat(live, run((int64_t) live.size(), 2000, 600));
        (void) r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});   // its growth (2 MiB): refused by the rule
        live = cat(live, run(kLong, 500, 801));             // 20550: a new image asks 2 MiB, the path's old one is covered
        const size_t l = r.written.size();
        const int tries = r.pool.alloc_tries;
        (void) r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        check(r.pool.allocs == 2 && r.pool.alloc_tries == tries && r.pool.frees == 0 && r.pool.live.size() == 2 &&
                  r.since(l).size() == 3 && r.since(l)[0] == kKeptLarger("32768", "2", "1") &&
                  r.serve.pool_figures().covered == 0 && r.serve.pool_figures().evicted == 0,
              "card: with room on the card the budget asks still: none goes, and the line does not blame the card");
    }
    {
        // ... and where the budget's shortfall is met (a 3 MiB image into the 4 MiB pool): both smaller ones go, the
        // covered one first - the card's room is no leave to hold over the budget
        Rig r(1ll << 30, false, 4 * kMiB, 8);
        r.set_main();
        Seq live;
        stale(r, live);
        live = cat(live, run((int64_t) live.size(), 1000, 801));
        CkptVertex* const v2 = r.serve.capture(r.host, r.serve.main(), CkptPoint::GenerationEnd, (int64_t) live.size(), live, {});
        check(v2 != nullptr && r.pool.allocs == 3 && r.pool.frees == 2 && r.pool.live.size() == 1 && r.pool.live[0]->cells == 49152 &&
                  r.pool.have() == 3 * kMiB && r.says(a_goes) && r.says(x_goes) && r.serve.pool_figures().covered == 1 &&
                  r.serve.pool_figures().evicted == 1,
              "card: the budget's shortfall is met though the card has room: both smaller ones go, the covered one first");
    }
    {
        // the card is already 0.5 MiB below its floor (negative room): two 1 MiB images would cover 2 MiB on paper,
        // not the 2.5 MiB the deficit adds - none goes, the card is not asked, and the line says 0 MiB more to give
        Rig r(1ll << 30, false, 8 * kMiB, 8);
        r.set_main();
        (void) a_chat(r, 900, kSmall);
        (void) a_chat(r, 500, kSmall);
        r.pool.card_room_bytes = -(int64_t) (kMiB / 2);
        const int tries = r.pool.alloc_tries;
        CkptVertex* const g = a_chat(r, 100, kLong);
        check(g != nullptr && r.pool.allocs == 2 && r.pool.alloc_tries == tries && r.pool.frees == 0 && r.pool.live.size() == 2 &&
                  r.says(kKeptLargerCard("32768", "2", "2", "0")) && r.serve.pool_figures().evicted == 0 &&
                  r.serve.pool_figures().covered == 0,
              "card: a deficit below the card's floor is in the shortfall: none goes, the card is not asked");
    }
}
}  // namespace

int main() {
    first_request();
    the_next_turns();
    mounts();
    skips();
    a_restored_session();
    attaching();
    the_pool();
    the_pool_admission();
    the_pool_covered();
    the_pool_card();
    slots();
    the_flags();
    if (const char* out = std::getenv("STRATA_CKPT_SERVE_TEST_LINES")) {
        std::ofstream f(out, std::ios::binary);
        Config on;                       // (the serve loop prints the startup line once it knows the budget)
        on.budget_bytes = 16384ll << 20;
        on.ring_slots = 6;
        on.spec = "16384:0:6";
        const CkptServe started(on);
        f << started.startup_line();
        {   // ... and with the pool's budget
            Config imaged = on;
            imaged.image_bytes = 4480ll << 20;
            imaged.spec = "16384:4480:6";
            CkptServe with_images(imaged);
            Pool none;
            none.alloc = [](int64_t, std::string&) -> void* { return nullptr; };
            with_images.set_pool(std::move(none));
            f << with_images.startup_line();
        }
        for (const std::string& s : all_lines) f << s;
    }
    std::printf("ckpt_tree_serve_test: %d checks, %d failures (%zu lines)\n", checks, failures, all_lines.size());
    return failures == 0 ? 0 : 1;
}
