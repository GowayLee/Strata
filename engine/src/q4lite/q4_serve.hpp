// src/q4lite/q4_serve.hpp - `strata-q4-lite --serve`: Strata's engine line protocol over Q4Engine (the same protocol as ling32_serve.hpp / hy4_serve.hip.h).
//
// terminal/serve/server.py (StrataEngine) starts the engine as `strata-q4-lite --serve <args>` with text pipes and talks to it in lines; the tokenizer, the chat template,
// tool-call parsing and the HTTP APIs stay in Python (ids in, ids out): the engine has no tokenizer.
//
//   stdout, at start:      INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=... layers=40 vocab=248320 chunk=N session_reuse=1 tier=A|B|C
//                          vram_ranks=N host_ranks=N ... spec=off images=0 loop=0       then exactly one      READY <max_context> stop
//   stdin, per request:    GEN <max_new> [temperature=F top_p=F top_k=N min_p=F seed=N penalty_repeat=F penalty_freq=F penalty_present=F penalty_last_n=N pen_from=N] id,id,...
//                          (Ling's keys plus min_p / penalty_* / pen_from of the Flash-Next engine; `thinking`, pcie_frac, spec_min_p, prefill_pipe are accepted and ignored;
//                          image=<path> is refused with ERR image: the picture reader is not built yet.)
//   stdout, per request:   [RESUME n]  PP <done> <total> <ms> <tok/s> (per prefill chunk)  T <id> (per token)
//                          STAT prefetch_hit=0 h2d_mb_per_tok=<x> ssd_mb_per_tok=0 decode_tps=<x> prefill_tps=<x>
//                          DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> 0 0 <reused> 0 0
//   stdin, any time:       STOP (end the running request at the next token / chunk boundary: DONE ... cancel)     QUIT (or EOF: free the GPU and exit)
//   errors:                ERR <text>   (a bad request line: the engine stays up; a failed forward: ERR forward: ... and exit 1)
//
// Only protocol lines go to stdout; everything else (the loader's reports, notes about ignored flags) goes to stderr.
//
// Prefix reuse (always on): the KV caches and the GDN / conv state stay between requests.  A prompt that extends the resident tokens (the previous prompt plus what it generated, minus the
// last token that was never fed) continues from there; anything else resets (the recurrent state cannot be rewound).  RESUME n says how many prompt tokens were not read again.
//
// The checkpoint store (--conversation-cache-mib N, q4_ckpt.hpp): with a cap the engine also keeps host RAM copies of the sequences it ran (their caches and carried state, at the ends of
// its prompts and generations).  A prompt that does not extend the resident sequence then continues from the store's longest node whose tokens are a prefix of it (RESUME n
// with that n, the same DONE field), and only reads the rest; without a match it resets as before.
#pragma once

#include "q4_ckpt.hpp"
#include "q4_engine.hpp"
#include "q4_mtp.hpp"
#include "q4_vision.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::q4lite {

struct ServeCfg {
    int max_ctx = 8192, chunk = 256;
    std::string model_base, tier = "A", extra_info;   // extra_info: more key=value words for the INFO line
    int loop_passes = 0;                              // the owner's Loop: T when it is loaded (INFO loop_passes=T; a request's loop_passes=1 runs the stock single pass), 0 = not loaded
    int layers = 40, vocab = 248320;
    std::vector<int> eos = {248046, 248044};          // <|im_end|>, <|endoftext|> (generation_config.json)
    int vram_ranks = 0, host_ranks = 0;
    double h2d_mb_per_tok = 0.0;                      // expert bytes the kernels read from host memory per decoded token (tier B), reported in STAT
    Q4Mtp* mtp = nullptr;                             // the MTP drafter (--mtp): speculative decoding, `spec=mtp` in INFO
    int spec_k = 2;                                   // drafts per round
    int n_embd = 2048;                                // the model width (the picture rows must match it)
    int slots = 1;                                    // --parallel N: batch slots (q4_serve_batch.hpp); 1 = the single-request loop below
    int ckpt_mib = 0;                                 // --conversation-cache-mib N: the checkpoint store's cap of host RAM in MiB (q4_ckpt.hpp); 0 = off
    int ckpt_min = 256;                               // the store takes no node below this many tokens (a short prompt is cheaper to read again than to keep)
    LookupCfg lookup;                                 // host draft sources (--lookup / --num-draft); off by default
    Q4Vision* vision = nullptr;                       // --vision: the picture reader (header checked, weights on the card at the first picture); null = pictures are off (ERR image)
};

namespace serve_detail {

#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline FILE* g_out = nullptr;   // the protocol stream (a dup of the original stdout: every other printf of the process is moved to stderr in serve mode)
inline void proto(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    FILE* o = g_out ? g_out : stdout;
    fputs(buf, o);
    fputc('\n', o);
    fflush(o);
}

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// stdin on its own thread: STOP is seen while a request runs
class LineInput {
    struct State {
        std::atomic<bool> stop{false};
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<std::string> lines;
        bool eof = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();

public:
    std::atomic<bool>& stop = state_->stop;
    void start() {
        std::thread([state = state_] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    state->stop.store(true);
                    continue;
                }
                const bool quit = line == "QUIT";
                std::lock_guard<std::mutex> lk(state->mutex);
                state->lines.push_back(std::move(line));
                state->ready.notify_one();
                if (quit) break;
            }
            std::lock_guard<std::mutex> lk(state->mutex);
            state->eof = true;
            state->ready.notify_all();
        }).detach();
    }
    bool try_next(std::string& out) {   // a line if one is waiting (never blocks)
        std::lock_guard<std::mutex> lk(state_->mutex);
        if (state_->lines.empty()) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
    bool at_eof() {   // stdin is closed and every line was taken
        std::lock_guard<std::mutex> lk(state_->mutex);
        return state_->eof && state_->lines.empty();
    }
    bool next(std::string& out) {   // false at EOF with nothing left
        std::unique_lock<std::mutex> lk(state_->mutex);
        state_->ready.wait(lk, [this] { return !state_->lines.empty() || state_->eof; });
        if (state_->lines.empty()) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
};

struct GenReq {
    int max_new = 0;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    bool has_image = false;
    std::vector<std::string> images;   // image=<path> keys (percent-decoded), in prompt order
    int loop_passes = 0;       // GEN loop_passes=N (0: not given)
    std::vector<int> ids;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
};

// a picture path as the protocol writes it: %20 is a space, %25 a percent sign (any %XX is decoded)
inline std::string pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() + 0 && std::isxdigit(static_cast<unsigned char>(s[i + 1])) && std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            o += static_cast<char>(std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
            i += 2;
        } else {
            o += s[i];
        }
    }
    return o;
}

// "GEN <max_new> [k=v ...] <ids>"
inline bool parse_gen(const std::string& line, GenReq& r, std::string& err) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() < 3 || w[0] != "GEN") {
        err = "expected: GEN <max_new> [key=value ...] <ids>";
        return false;
    }
    char* e = nullptr;
    const long mn = std::strtol(w[1].c_str(), &e, 10);
    if (*e || mn < 0) {
        err = "bad max_new";
        return false;
    }
    r.max_new = static_cast<int>(mn);
    for (size_t k = 2; k + 1 < w.size(); ++k) {
        const size_t eq = w[k].find('=');
        if (eq == std::string::npos) {
            err = "bad key " + w[k];
            return false;
        }
        const std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        const double d = std::atof(val.c_str());
        if (key == "image") { r.has_image = true; r.images.push_back(pct_decode(val)); }
        else if (key == "temperature") r.temperature = static_cast<float>(d);
        else if (key == "top_p") r.top_p = static_cast<float>(d);
        else if (key == "top_k") { const int tk = static_cast<int>(d); r.top_k = (tk <= 0 || tk > 64) ? 64 : tk; }
        else if (key == "min_p") r.min_p = static_cast<float>(d);
        else if (key == "seed") r.seed = static_cast<uint64_t>(std::strtoull(val.c_str(), nullptr, 10));
        else if (key == "penalty_repeat") r.pen_repeat = static_cast<float>(d);
        else if (key == "penalty_freq") r.pen_freq = static_cast<float>(d);
        else if (key == "penalty_present") r.pen_present = static_cast<float>(d);
        else if (key == "penalty_last_n") r.pen_last_n = static_cast<int>(d);
        else if (key == "pen_from") r.pen_from = static_cast<int>(d);
        else if (key == "loop_passes") r.loop_passes = static_cast<int>(d);
        else if (key == "loop_cd_omega" || key == "loop_cd_thinking") continue;   // the owner's Loop has its own </think> gate: nothing to set per request
        else if (key == "thinking" || key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") continue;   // not ours (the template is Python-side) / tuning keys of other engines
        else {
            err = "unsupported key " + key;
            return false;
        }
    }
    const std::string& ids = w.back();
    size_t p = 0;
    while (p < ids.size()) {
        char* ee = nullptr;
        const long v = std::strtol(ids.c_str() + p, &ee, 10);
        if (ee == ids.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        r.ids.push_back(static_cast<int>(v));
        p = static_cast<size_t>(ee - ids.c_str());
        if (p < ids.size() && ids[p] == ',') ++p;
    }
    return true;
}

inline bool finite_row(const float* lg, int V) {
    for (int i = 0; i < V; i += 97)
        if (!std::isfinite(lg[i])) return false;
    return true;
}

// llama-style penalties over the window of the sequence so far (repeat: divide a positive / multiply a negative logit; then minus freq * count and minus present once)
inline void apply_penalties(float* lg, int V, const GenReq& q, const std::vector<int>& seq, std::vector<int>& cnt_scratch) {
    if (!q.has_penalty() || q.pen_last_n == 0) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    cnt_scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) cnt_scratch.push_back(seq[i]);
    std::sort(cnt_scratch.begin(), cnt_scratch.end());
    for (size_t a = 0; a < cnt_scratch.size();) {
        size_t b = a;
        while (b < cnt_scratch.size() && cnt_scratch[b] == cnt_scratch[a]) ++b;
        float& x = lg[cnt_scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

// greedy: the first index of the maximum.  Sampling: the top-k (<= 64, sorted by logit, ties by index), softmax(/T), the min_p and top-p cuts (the token that crosses is kept), renormalise, draw.
inline int pick(const float* lg, int V, const GenReq& q, std::mt19937_64& rng) {
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        return best;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    int idx[64];
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {   // insertion into a sorted list of the K best (descending value, ascending index on ties)
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
        val[p] = x;
        idx[p] = i;
    }
    double pr[64], z = 0;
    for (int i = 0; i < n; ++i) { pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature); z += pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {   // relative to the best candidate (pr[0] == 1)
        int c2 = 1;
        while (c2 < n && pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    double r = std::uniform_real_distribution<double>(0, zc)(rng);
    for (int i = 0; i < cut; ++i) { r -= pr[i]; if (r <= 0) return idx[i]; }
    return idx[cut - 1];
}

// Pictures of a GEN request: one image=<path> key per <|image_pad|> placeholder (inside <|vision_start|> ... <|vision_end|>); the engine encodes them, expands the run and builds the M-RoPE table.
// Returns 1: a picture request (q.ids expanded, mp built, the IMG lines sent); 0: text; -1: an ERR line was sent and the request is over.
inline int pictures_prepare(const Q4Engine& E, const ServeCfg& cfg, GenReq& q, MmPrompt& mp) {
    const int img_tok = cfg.vision ? cfg.vision->cfg().image_token : 248056;
    if (!q.has_image && std::find(q.ids.begin(), q.ids.end(), img_tok) == q.ids.end()) return 0;
    if (!q.has_image) { proto("ERR image: 0 files for the image placeholders"); return -1; }
    if (!cfg.vision || !E.mm_enabled()) { proto("ERR image: this engine runs without its picture reader (start it with --vision Qwen4-35B-A3B-Vision.strata; pictures are off)"); return -1; }
    if (cfg.loop_passes >= 2 && q.loop_passes != 1) { proto("ERR image: pictures with the Loop are not supported yet (send loop_passes=1)"); return -1; }
    std::string ierr;
    if (!cfg.vision->build(q.ids, q.images, cfg.max_ctx, cfg.n_embd, mp, ierr)) { proto("ERR image: %s", ierr.c_str()); return -1; }
    for (size_t i = 0; i < mp.tokens.size(); ++i) proto("IMG %zu %d", i + 1, mp.tokens[i]);
    std::fprintf(stderr, "[vision] %zu picture(s), %zu picture rows, encoded in %.2f s (%s%s)\n", mp.tokens.size(), mp.emb.size() / static_cast<size_t>(mp.D), mp.encode_ms / 1000.0,
                 cfg.vision->backend().c_str(), mp.any_cpu ? ", CPU for at least one" : "");
    q.ids = mp.ids;
    return 1;
}

// The device M-RoPE table for this request: a picture request's own; a text request puts the identity back when the last one left a picture's (the resident cells were rotated by that picture's
// positions: the caller then starts from an empty context).  `dirty` follows the table.  Returns true when the table was changed back (the caller drops its resident conversation).
inline bool mm_table_for(Q4Engine& E, bool mm_req, const MmPrompt& mp, bool& dirty, std::string& err, bool& failed) {
    failed = false;
    if (mm_req) {
        if (!E.set_mm_positions(mp.table.data(), static_cast<int>(mp.table.size() / 3), err)) { failed = true; return false; }
        dirty = true;
        return false;
    }
    if (dirty) {
        if (!E.set_mm_positions(nullptr, 0, err)) { failed = true; return false; }
        dirty = false;
        return true;
    }
    return false;
}

// the picture rows of the prefill chunk done .. done+n go to the engine's next forward() (rows of text tokens stay null)
inline void chunk_rows(Q4Engine& E, const MmPrompt& mp, int done, int n, std::vector<const float*>& crow) {
    crow.assign(static_cast<size_t>(n), nullptr);
    bool any = false;
    for (int i = 0; i < n; ++i) { crow[static_cast<size_t>(i)] = mp.row[static_cast<size_t>(done + i)]; any = any || crow[static_cast<size_t>(i)] != nullptr; }
    E.set_embd_rows(any ? crow.data() : nullptr);
}

}  // namespace serve_detail

// The serve loop; the engine is initialised (model loaded) and idle.  Returns the process exit code.
inline int q4_serve(Q4Engine& E, const ServeCfg& cfg) {
    using namespace serve_detail;
    const int V = cfg.vocab, max_ctx = cfg.max_ctx;
    proto("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d host_ranks=%d spec=%s images=%d loop=%d%s%s",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str(), cfg.vram_ranks, cfg.host_ranks, cfg.mtp ? "mtp" : "off", cfg.vision && E.mm_enabled() ? 1 : 0, cfg.loop_passes >= 2 ? 1 : 0,
          cfg.loop_passes >= 2 ? (" loop_passes=" + std::to_string(cfg.loop_passes)).c_str() : "", cfg.extra_info.c_str());
    proto("READY %d stop", max_ctx);

    LineInput in;
    in.start();
    std::string line, err;
    bool mm_dirty = false;     // the device M-RoPE table holds a picture request's positions
    bool res_bypass = false;   // the Loop mode the resident state was built in (a request of the other mode reads its prompt again)
    std::vector<int> tok;      // the tokens of the resident state (the last request's prompt and what it generated)
    int fed = 0;               // positions of tok whose KV / state is resident (== E.pos() when valid)
    std::vector<float> lg;
    std::vector<int> cnt;
    std::unique_ptr<SpecDecoder> spec;
    if (cfg.mtp) spec.reset(new SpecDecoder(E, *cfg.mtp, cfg.spec_k));
    if (spec && cfg.lookup.enabled()) {
        spec->set_lookup(cfg.lookup, static_cast<size_t>(max_ctx) + 4096);
        std::string werr;
        if (cfg.lookup.warm && !spec->warm(werr)) { proto("ERR lookup warm-up: %s", werr.c_str()); return 1; }
        std::fprintf(stderr, "q4-lite: host drafts on (lookup min match %d, max window %d, numeric digit0 %d)\n", cfg.lookup.min_match, cfg.lookup.max_t, cfg.lookup.digit0);
    }
    auto is_eos = [&](int t) { return std::find(cfg.eos.begin(), cfg.eos.end(), t) != cfg.eos.end(); };

    // ---- the checkpoint store (q4_ckpt.hpp): host RAM copies of the sequences that ran, for a prompt that does not extend the resident one
    std::unique_ptr<CkptStore> store;
    if (cfg.ckpt_mib > 0) {
        if (E.ckpt_supported()) {
            store.reset(new CkptStore(static_cast<size_t>(cfg.ckpt_mib) << 20, cfg.ckpt_min));
            std::fprintf(stderr, "q4lite ckpt: store of %d MiB, nodes from %d tokens%s\n", cfg.ckpt_mib, cfg.ckpt_min, cfg.mtp ? ", the drafter's caches included" : "");
        } else {
            std::fprintf(stderr, "q4lite ckpt: --conversation-cache-mib ignored: this engine keeps more than one sequence or runs the owner's Loop\n");
        }
    }
    const bool ckpt_verify = store && std::getenv("STRATA_Q4_CKPT_VERIFY") != nullptr;   // tests: a restored sequence is read back and compared with its node
    CkptNode* base = nullptr;   // the store's node the resident state continues from: the one a request restored, or the last one it saved (null: a fresh sequence)
    // a node for the resident state at `pos` (the tokens [0, pos) of `toks`): the carried state and the caches of the pages `base` does not cover; it becomes the new base.
    // Nothing below ckpt_min tokens, nothing at or below the base (that state is in the store already), nothing the store holds token for token (a request sent again
    // that generated the same: its node is only used again).  A node that cannot be taken must not cost the request: the store is dropped from then on (a sticky CUDA
    // error ends the engine at its next forward anyway).
    auto ckpt_save = [&](int pos, int kind, const std::vector<int>& toks) {
        if (!store || pos < cfg.ckpt_min || pos <= (base ? base->pos : 0)) return;
        if (CkptNode* same = store->find_same(pos, toks)) {
            store->touch(same);
            return;
        }
        const double t0 = now_s();
        try {
            std::vector<uint8_t> state, seg;
            std::vector<int> ids(toks.begin(), toks.begin() + pos);
            const int lo = base ? base->pos / 4 : 0;
            if (!E.ckpt_state_export(state, cfg.mtp, err) || !E.ckpt_kv_export(lo, (pos + 3) / 4, seg, cfg.mtp, err)) throw std::runtime_error(err);
            const size_t seg_bytes = seg.size();
            const char* name = kind == CkptNode::Prompt ? "prompt" : kind == CkptNode::Tail ? "tail" : "read";
            base = store->add(base, pos, kind, std::move(ids), std::move(state), std::move(seg), lo);
            std::fprintf(stderr, "q4lite ckpt: save %s pos=%d (%.1f MiB of caches, %.0f ms; %s)\n", name, pos, seg_bytes / 1048576.0, (now_s() - t0) * 1000.0,
                         store->report().c_str());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "q4lite ckpt: a node of %d tokens was not kept (%s): the store is dropped\n", pos, e.what());
            base = nullptr;
            store.reset();
        }
    };
    // the image of the caches of pages [0, (pos + 3) / 4) of `n`'s sequence out of the segments along its path
    auto ckpt_image = [&](const CkptNode* n, std::vector<uint8_t>& image) -> bool {
        std::vector<const CkptSeg*> segs;
        CkptStore::path(n, segs);
        std::vector<AttnSpan> spans(segs.size());
        for (size_t i = 0; i < segs.size(); ++i) spans[i] = AttnSpan{segs[i]->lo, segs[i]->hi, segs[i]->data.data()};
        return E.ckpt_kv_assemble(spans.data(), static_cast<int>(spans.size()), (n->pos + 3) / 4, image, cfg.mtp, err);
    };
    // STRATA_Q4_CKPT_VERIFY: right after the restore the engine reads back as the node.  The caches are compared with the image the restore took, and the drafter's
    // part of that image is built once more here, page by page out of the tails of the segments (a segment is the layers' blocks and then the drafter's): the
    // engine's assembly and this comparison used to share the image, so an image put together wrongly read back as right.
    auto ckpt_check = [&](const CkptNode* n, const std::vector<uint8_t>& image) {
        std::vector<uint8_t> state, back;
        bool ok = E.ckpt_state_export(state, cfg.mtp, err) && state == n->state && E.ckpt_kv_export(0, (n->pos + 3) / 4, back, cfg.mtp, err) && back == image;
        const char* how = ok ? "the restored sequence reads back as it was saved" : "MISMATCH of the engine with the image";
        if (ok && cfg.mtp) {
            std::vector<const CkptSeg*> segs;
            CkptStore::path(n, segs);
            const int pg1 = (n->pos + 3) / 4;
            const size_t nm = E.ckpt_kv_bytes(0, pg1, nullptr);
            const AttnKvLayout full = cfg.mtp->ckpt_kv_layout(0, pg1);
            const uint8_t* part = image.data() + nm;   // the image's drafter part
            // a page (and its pooled row) is in the image as the LAST segment that stores it wrote it: a segment re-stores the page its parent ended in
            auto owner = [&](int x, bool row) -> const CkptSeg* {
                const CkptSeg* s = nullptr;
                for (const CkptSeg* c : segs)
                    if (c->lo <= x && (row ? x <= c->hi : x < c->hi)) s = c;
                return s;
            };
            for (int p = 0; p <= pg1 && ok; ++p) {
                const bool row = p == pg1;   // the loop's last step is the spare slot's row pg1
                const CkptSeg* s = owner(p, row);
                if (!s) { ok = false; break; }
                const AttnKvLayout ls = cfg.mtp->ckpt_kv_layout(s->lo, s->hi);
                const uint8_t* blk = s->data.data() + s->data.size() - ls.total;   // the drafter's block: the last bytes of the segment
                if (row) ok = std::equal(blk + ls.pooled_off + static_cast<size_t>(p - s->lo) * ls.row_bytes, blk + ls.pooled_off + static_cast<size_t>(p - s->lo + 1) * ls.row_bytes, part + full.pooled_off + static_cast<size_t>(p) * full.row_bytes);
                else
                    for (int j = 0; j < full.n_pools && ok; ++j)
                        ok = std::equal(blk + ls.pool_off[j] + static_cast<size_t>(p - s->lo) * ls.page_bytes[j], blk + ls.pool_off[j] + static_cast<size_t>(p - s->lo + 1) * ls.page_bytes[j],
                                        part + full.pool_off[j] + static_cast<size_t>(p) * full.page_bytes[j]);
            }
            if (!ok) how = "MISMATCH: the drafter's part of the image is not what the segments hold";
        }
        std::fprintf(stderr, "q4lite ckpt: verify pos=%d: %s\n", n->pos, how);
    };
    // STRATA_Q4_CKPT_DEBUG: fingerprints of the sequence at points of a request (two runs of one prompt that should agree can be compared line by line)
    const bool ckpt_debug = std::getenv("STRATA_Q4_CKPT_DEBUG") != nullptr;
    auto fnv = [](const uint8_t* p, size_t n) { uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; } return h; };
    // the fingerprints at one point of a request: the first token's logits, the carried state, and the caches of the WHOLE pages below the position (target layers and
    // the drafter apart): the cells of the last, partly written page are left out (nothing valid sits there yet, and they are where two runs may differ)
    auto ckpt_finger = [&](const char* what) {
        std::vector<uint8_t> state, kv;
        const int pg = E.pos() / 4;
        if (!E.ckpt_state_export(state, cfg.mtp, err) || !E.ckpt_kv_export(0, pg, kv, cfg.mtp, err)) { std::fprintf(stderr, "q4lite ckpt: debug %s: export failed (%s)\n", what, err.c_str()); return; }
        const size_t nd = cfg.mtp ? cfg.mtp->ckpt_kv_bytes(0, pg) : 0;
        std::fprintf(stderr, "q4lite ckpt: debug %s pos=%d logits=%016llx state=%016llx kv=%016llx drafter=%016llx\n", what, E.pos(),
                     static_cast<unsigned long long>(lg.empty() ? 0 : fnv(reinterpret_cast<const uint8_t*>(lg.data()), lg.size() * 4)),
                     static_cast<unsigned long long>(fnv(state.data(), state.size())), static_cast<unsigned long long>(fnv(kv.data(), kv.size() - nd)),
                     static_cast<unsigned long long>(nd ? fnv(kv.data() + kv.size() - nd, nd) : 0));
    };
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;
        GenReq q;
        std::string perr;
        if (!parse_gen(line, q, perr)) {
            proto("ERR %s", perr.c_str());
            continue;
        }
        in.stop.store(false);
        // ---- pictures: one image=<path> key per <|image_pad|> placeholder (inside <|vision_start|> ... <|vision_end|>); the engine encodes them, expands the run, builds the M-RoPE table.  No prefix reuse, no MTP for such a request.
        const double t_pic0 = now_s();
        MmPrompt mp;
        bool mm_req = false;
        {
            const int pr = pictures_prepare(E, cfg, q, mp);
            if (pr < 0) continue;
            mm_req = pr > 0;
        }
        bool bypass = false;   // the owner's Loop: loop_passes=1 = the stock single pass, loop_passes=T (or none) = the loop
        if (q.loop_passes != 0) {
            if (q.loop_passes == 1) bypass = cfg.loop_passes >= 2;
            else if (q.loop_passes != cfg.loop_passes) { proto("ERR loop_passes: 1 or %d (the loaded --loop), got %d", cfg.loop_passes >= 2 ? cfg.loop_passes : 1, q.loop_passes); continue; }
        }
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); continue; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); continue; }
        bool bad_id = false;
        for (int t : q.ids) bad_id = bad_id || t < 0 || t >= V;
        if (bad_id) { proto("ERR token id out of range (vocab %d)", V); continue; }
        std::mt19937_64 rng(q.seed ? q.seed : std::random_device{}());
        const int room = max_ctx - T0 - 1;
        const int limit = std::min(q.max_new, std::max(0, room));
        const double t_req = now_s();

        // ---- the M-RoPE table: a picture request has its own; the first text request after one puts the identity back and starts from an empty context (the resident cells were rotated by the picture's positions)
        // (before any reuse: a text request that follows a picture one starts from an empty context, so the checkpoint store is matched against with `fed` already at 0)
        { bool mf = false; if (mm_table_for(E, mm_req, mp, mm_dirty, err, mf)) { tok.clear(); fed = 0; } if (mf) { proto("ERR image: %s", err.c_str()); return 1; } }
        // ---- prefix reuse: the resident sequence, then the checkpoint store
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(tok.size()), T0);
            while (common < m && tok[common] == q.ids[common]) ++common;
        }
        int start = 0;
        if (!mm_req && fed > 0 && E.pos() == fed && common >= fed && fed < T0) start = fed;   // the resident state is a prefix of this prompt (never for a picture request)
        if (start > 0 && bypass != res_bypass) start = 0;
        CkptNode* hit = nullptr;   // the store's node this prompt continues from
        // A picture request also matches against the store: its expanded prompt agrees with a text node up to the first <|image_pad|>, and that prefix is plain text in
        // the picture's M-RoPE table too (the picture rows come later).  The store never KEEPS a picture request's nodes (the guards at the saves below): rows of picture
        // tokens sit in the picture's M-RoPE positions, which the store's text-only restore cannot put back.
        if (start == 0 && store) {
            hit = store->find(q.ids);
            if (hit) {
                // The resident rows [0, hit->pos) already are this prompt's rows when the resident sequence agrees that far (a branch back behind its position): then
                // only the carried state goes back.  Else the caches come out of the node's segments.
                const bool rows_there = fed > 0 && E.pos() == fed && common >= hit->pos && (!spec || spec->drafter_pos() >= hit->pos);
                std::vector<uint8_t> image;
                const double tc = now_s();
                bool ok = rows_there || ckpt_image(hit, image);
                if (ok) ok = E.ckpt_load(hit->state, hit->pos, rows_there ? nullptr : &image, cfg.mtp, err);
                if (ok) {
                    if (spec) spec->ckpt_restored(hit->pos);
                    start = hit->pos;
                    fed = start;
                    base = hit;
                    store->touch(hit);
                    std::vector<const CkptSeg*> segs;   // more than one: ancestors of the node were evicted and left their caches to it
                    CkptStore::path(hit, segs);
                    std::fprintf(stderr, "q4lite ckpt: restore %s pos=%d for a prompt of %d (%s, %.0f ms; %zu segments; %s)\n", hit->kind_name(), hit->pos, T0,
                                 rows_there ? "the rows were resident" : "caches copied back", (now_s() - tc) * 1000.0, segs.size(), store->report().c_str());
                    if (ckpt_verify && !rows_there) ckpt_check(hit, image);
                } else {
                    // the engine may hold a mix of two sequences now: it is emptied below like after any miss
                    std::fprintf(stderr, "q4lite ckpt: the restore of pos=%d failed (%s): the store is dropped and the prompt is read from the start\n", hit->pos, err.c_str());
                    hit = nullptr;
                    base = nullptr;
                    store.reset();
                }
            }
        }
        if (start == 0) {
            E.reset();
            fed = 0;
            base = nullptr;
        } else if (!hit && store && base) {
            store->touch(base);   // the resident sequence is used again: its nodes stay over the others
        }
        if (cfg.loop_passes >= 2) { E.set_loop_bypass(bypass); res_bypass = bypass; }
        if (spec && !hit) spec->resume_at(start);   // keeps the drafter only when it covers exactly the resident positions (a restored node set its own)
        tok.assign(q.ids.begin(), q.ids.end());
        if (start > 0) proto("RESUME %d", start);

        // ---- prefill, in chunks
        const double t0 = mm_req ? t_pic0 : now_s();   // the prompt time of a picture request includes encoding the pictures
        std::vector<const float*> crow;
        int done = start;
        bool cancelled = false;
        int last_off = 0, last_n = 0;   // the last prefill chunk: the drafter's rows need it once the first token is known
        const int cut = T0 - kCkptTail;   // the checkpoint store's `prompt` node: a prompt that comes again as it is reads its last kCkptTail tokens from there
        lg.clear();
        while (done < T0) {
            int n = std::min(cfg.chunk, T0 - done);
            if (store && !mm_req && done + n == T0 && cut > done) n = cut - done;   // the last chunk ends kCkptTail tokens early; the node is taken at its end (picture requests take no node)
            const bool last = done + n >= T0;
            if (!last) E.hint_next(q.ids.data() + done + n, std::min(cfg.chunk, T0 - done - n));   // the engine gathers the next chunk's PLE rows while the GPU runs this one
            if (mm_req) chunk_rows(E, mp, done, n, crow);   // the picture rows of this chunk replace the token embeddings
            if (!E.forward(q.ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            if (spec && !mm_req) {
                if (last) { last_off = done; last_n = n; }
                else if (!spec->chunk(q.ids.data() + done, n, done, q.ids[done + n], err)) {
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
            }
            done += n;
            fed = done;
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (store && !mm_req && done == cut && !last) ckpt_save(done, CkptNode::Prompt, q.ids);   // never for a picture request (see the store note above)
            if (!last && in.stop.load()) { cancelled = true; break; }
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (ckpt_debug) ckpt_finger("prefill-end");
        if (cancelled) {
            if (store && !mm_req) ckpt_save(fed, CkptNode::Read, q.ids);   // what was read stays: its retry (and a longer prompt) continue from here (a picture request keeps nothing: its rows are in the picture's M-RoPE positions)
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (fed - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            continue;
        }

        // ---- decode
        int made = 0;
        long spec_offered = 0, spec_accepted = 0;
        SpecStats sstats;   // this request's rounds: DONE reports offered / accepted drafts, SPEC the window statistics
        bool have_stats = false;
        const char* finish = "length";
        const double t1 = now_s();
        while (made < limit) {
            if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
            apply_penalties(lg.data(), V, q, tok, cnt);
            const int next = pick(lg.data(), V, q, rng);
            tok.push_back(next);
            ++made;
            proto("T %d", next);
            if (is_eos(next)) { finish = "stop"; break; }
            if (in.stop.load()) { finish = "cancel"; break; }
            if (made >= limit) break;
            if (spec && !mm_req && made == 1) {
                // speculative rounds for the rest of the request (the first token above came from the prefill logits through the normal sampler)
                SpecSampling sp;
                sp.temperature = q.temperature; sp.top_p = q.top_p; sp.min_p = q.min_p; sp.top_k = q.top_k; sp.seed = q.seed;
                sp.pen_repeat = q.pen_repeat; sp.pen_freq = q.pen_freq; sp.pen_present = q.pen_present; sp.pen_last_n = q.pen_last_n; sp.pen_from = q.pen_from;
                SpecDecoder::DecodeEnd end = SpecDecoder::DecodeEnd::Done;
                have_stats = true;
                if (!spec->start(q.ids.data() + last_off, last_n, last_off, next, err)) {
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
                if (ckpt_debug) ckpt_finger("drafter-start");
                if (!spec->decode(tok, made, limit, sp, rng,
                                  [&](int t) {
                                      proto("T %d", t);
                                      if (is_eos(t)) { finish = "stop"; return false; }
                                      if (in.stop.load()) { finish = "cancel"; return false; }
                                      return true;
                                  },
                                  [&]() { if (in.stop.load()) { finish = "cancel"; return true; } return false; }, &sstats, end, err)) {
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
                for (int j = 0; j < 8; ++j) { spec_offered += sstats.tried[j]; spec_accepted += sstats.accepted[j]; }   // MTP windows (the default path: unchanged) ...
                spec_offered += sstats.ext_drafted; spec_accepted += sstats.ext_accepted;                                // ... plus the drafts of host windows (--lookup / --num-draft)
                fed = E.pos();
                if (end != SpecDecoder::DecodeEnd::NeedPlain) break;
                // no room for another window: feed the pending token and finish one token at a time
                if (!E.forward(&tok.back(), 1, 1, &lg, err)) {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
                fed = E.pos();
                continue;
            }
            if (!E.forward(&next, 1, 1, &lg, err)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            fed = E.pos();
        }
        const double decode_ms = (now_s() - t1) * 1000.0;
        if (std::string(finish) == "nonfinite") {   // drop the cached state: the next request reads its prompt from the start
            tok.clear();
            fed = 0;
            E.reset();
            if (spec) spec->reset();
            base = nullptr;
        } else if (store && !mm_req) ckpt_save(fed, CkptNode::Tail, tok);   // the sequence up to what it generated: the next request of it, and a branch from the reply, start here
        // (never for a picture request: its tail sits in the picture's M-RoPE positions, and the store's nodes are text-only)
        if (have_stats && sstats.rounds > 0)   // spec rounds of this request: tokens kept, window widths, tokens that came from host drafts ("forced"), per source rounds / drafted / accepted
            proto("SPEC rounds=%ld tokens=%ld width=%ld forced=%ld ext_rounds=%ld ext_drafted=%ld mtp_rounds=%ld mtp_drafted=%ld mtp_accepted=%ld lk_rounds=%ld lk_drafted=%ld lk_accepted=%ld num_rounds=%ld num_drafted=%ld num_accepted=%ld verify_ms=%.1f",
                  sstats.rounds, sstats.tokens, sstats.width_sum, sstats.ext_accepted, sstats.ext_rounds, sstats.ext_drafted, sstats.src_rounds[0], sstats.src_drafted[0], sstats.src_accepted[0],
                  sstats.src_rounds[1], sstats.src_drafted[1], sstats.src_accepted[1], sstats.src_rounds[2], sstats.src_drafted[2], sstats.src_accepted[2], sstats.verify_ms);
        if (have_stats && sstats.rounds > 0 && sstats.src_rounds[0] > 0) {   // MTP chain: acceptance per depth (accepted/tried over the MTP rounds, comma separated)
            std::string d;
            for (int j = 0; j < 8 && sstats.tried[j] > 0; ++j) d += (j ? "," : "") + std::to_string(sstats.accepted[j]) + "/" + std::to_string(sstats.tried[j]);
            proto("SPEC2 depth=%s", d.c_str());
        }
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f", cfg.h2d_mb_per_tok, made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              T0 - start > 0 ? (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f %.1f %s %ld %ld %d 0 0", made, T0, prompt_ms, decode_ms, finish, spec_accepted, spec_offered, start);
        (void)t_req;
    }
    return 0;
}

}  // namespace strata::q4lite
