#include "strata/core/conversation_snapshot.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"
#include "conversation_layers.hpp"
#include "conversation_trace.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
struct Layout {
    int format;
    int64_t cells, pooled_rows, page_size;
    size_t data, scales, pooled, value_data, value_scales;
};

bool valid_extent(const QsaState& st, int64_t upto, std::string& error) {
    const int64_t page = strata::kernels::qsa_real_shapes().page_size;
    if (upto < 0 || upto > st.max_cells || upto > std::numeric_limits<int64_t>::max() - (page - 1)) {
        error = "conversation snapshot: invalid K/V extent";
        return false;
    }
    return true;
}

bool layout(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, Layout& l, std::string& error) {
    if (!valid_extent(st, upto, error)) return false;
    if (st.kv_hybrid && (st.kv_mode == 2 || st.kv_q4 || st.kv_int8)) {   // a streamed one reads its host copy
        error = "conversation snapshot: hybrid K8V4 cannot be a ring and needs distinct format flags";
        return false;
    }
    const auto s = strata::kernels::qsa_real_shapes();
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    if (g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim > INT32_MAX || g.idx_key_dim <= 0 ||
        (st.kv_q4 && g.head_dim % 32) || (int8_keys && !st.kv_q4 && g.head_dim % 64)) {
        error = "conversation snapshot: invalid K/V geometry";
        return false;
    }
    const int64_t cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const size_t per = st.kv_q4 ? (size_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                              : (size_t) g.head_dim * (int8_keys ? 1 : 2);
    // Include the moving spare row, not only completed blocks. The checkpoint
    // restore reconstructs that row when rewinding to an earlier prefix.
    const int64_t pooled = index && upto > 0 ? upto / s.idx_block + 1 : 0;
    // Format 3 identifies snapshot K8V4 only; never pass it to the block movers.  Rotated INT8 K/V (#293,
    // STRATA_KV_ROT=1) is another format too (+16): its bytes mean nothing to a state that does not rotate, so a
    // snapshot or prompt checkpoint taken with the rotation never restores into one without it, nor the reverse.
    // (Q4_0 is always rotated: nothing to tell apart; without the rotation the format is the one it always was.)
    const int rotated = st.kv_rot && !st.kv_q4 && !st.kv_hybrid ? 16 : 0;
#if defined(STRATA_KV_FP8)
    // --kv fp8 (E4M3 bytes in the INT8 layout) is a format of its own (+32): an INT8 state never restores an FP8 image, nor the reverse
    const int fp8 = st.kv_int8 && strata::kernels::kv_fp8_enabled() ? 32 : 0;
#else
    const int fp8 = 0;
#endif
    l = {(st.kv_hybrid ? 3 : qsa_kv_format(st)) + rotated + fp8, cells, pooled, s.page_size, 0, 0, 0, 0, 0};
    using conversation_detail::product;
    if (!product(l.data, {(uint64_t) cells, (uint64_t) g.n_head_kv, per}) ||
        !product(l.scales, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                           int8_keys && !st.kv_q4 ? (uint64_t) (g.head_dim / 64) * 2 : 0}) ||
        !product(l.pooled, {(uint64_t) pooled, (uint64_t) g.idx_key_dim, sizeof(float)})) {
        error = "conversation snapshot: K/V byte count overflow";
        return false;
    }
    l.value_data = l.data;
    l.value_scales = l.scales;
    if (st.kv_hybrid) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   (uint64_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)})) {
            error = "conversation snapshot: hybrid V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    }
    return true;
}

std::array<void*, 5> pools(const QsaState& st, bool resident = false) {
    const bool host = st.kv_mode != 0 && !resident;
    if (st.kv_hybrid)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q4 : st.v_q4, host ? st.host.k_scale : st.k_scale,
                nullptr, st.idx_pooled};
    if (st.kv_q4)
        return {host ? st.host.k_q4 : st.k_q4, host ? st.host.v_q4 : st.v_q4, nullptr, nullptr, st.idx_pooled};
    if (st.kv_int8)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q : st.v_q,
                host ? st.host.k_scale : st.k_scale, host ? st.host.v_scale : st.v_scale, st.idx_pooled};
    return {host ? st.host.k_pool : st.k_pool, host ? st.host.v_pool : st.v_pool, nullptr, nullptr, st.idx_pooled};
}

bool valid(const QsaState& st, const Layout& l, int64_t upto, std::string& error) {
    if (upto < 0 || upto > st.max_cells || st.n_pages < 0 || l.cells / l.page_size > st.n_pages ||
        st.kv_mode < 0 || st.kv_mode > 2 || st.n_slots <= 0 ||
        (st.kv_mode == 0 && st.n_slots < st.n_pages) ||
        l.pooled_rows > st.idx_pooled_rows || (st.kv_mode != 0 && !st.host.present())) {
        error = "conversation snapshot: invalid K/V extent or missing authoritative host pool";
        return false;
    }
    if (st.kv_mode == 1) {
        const auto& m = st.map;
        if (m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !m.page_table || !m.slot_block ||
            !m.slot_stamp || !m.slot_ref || !m.ctl || !m.miss_block || !m.miss_slot) {
            error = "conversation snapshot: invalid streaming map";
            return false;
        }
    }
    if (st.kv_mode == 2 && (!st.page_table ||
        (st.kv_q4 ? !st.k_q4 || !st.v_q4 : st.kv_int8 ? !st.k_q || !st.v_q || !st.k_scale || !st.v_scale
                                                    : !st.k_pool || !st.v_pool))) {
        error = "conversation snapshot: invalid draft ring";
        return false;
    }
    return true;
}

// STRATA_PARK_VRAM_MIB=N (with STRATA_PARK_ASYNC): a park also keeps the whole K/V of its image in VRAM, in a slot
// of its own, while the slots' total stays within N MiB; a restore of that image copies from the slot device to
// device (~1 ms) instead of from the host buffers over PCIe, and needs no wait for the background copy.  A slot is
// released with the image or its K/V layers (their tokens), or all at once under VRAM pressure
// (conversation_park_vram_release_all).  Host thread only; the background copy only reads a slot's bytes, and every
// reuse or free of one comes after a join (conversation_park_async_begin, release_all).
struct VramKvSlot {
    void* p = nullptr;
    size_t cap = 0, used = 0;
    uint64_t tag = 0;   // 0: free (kept for reuse by size)
    int dev = -1;
    struct Part { uint64_t tag; size_t part, offset, bytes; };   // one layer's part (k, v, k_scale, v_scale, pooled)
    std::vector<Part> parts;
};
struct VramKv {
    std::vector<std::unique_ptr<VramKvSlot>> slots;
    uint64_t next_tag = 1;   // slot and layer tags, never reused
};
VramKv& vram_kv() { static VramKv v; return v; }
size_t park_vram_budget() {
    static const size_t b = [] {
        const char* v = std::getenv("STRATA_PARK_VRAM_MIB");
        const long long mib = v != nullptr ? std::atoll(v) : 0;
        return mib > 0 ? (size_t) mib << 20 : (size_t) 0;
    }();
    return b;
}
bool park_trace() { static const bool on = std::getenv("STRATA_PARK_TRACE") != nullptr; return on; }
void vram_kv_free(VramKvSlot& s) {
    int cur = s.dev;
    (void) cudaGetDevice(&cur);
    if (cur != s.dev) (void) cudaSetDevice(s.dev);
    (void) cudaFree(s.p);
    if (cur != s.dev) (void) cudaSetDevice(cur);
    (void) cudaGetLastError();
    s.p = nullptr; s.cap = 0;
}
void vram_kv_release(VramKvSlot& s) { s.tag = 0; s.used = 0; s.parts.clear(); }   // free, kept for reuse
// A slot of `need` bytes on `dev`: the best-fitting free one, else (the free ones freed first) a new one, rounded up
// to 64 MiB so a growing conversation's next parks reuse it, while the slots' total stays within the budget and
// 1.5 GB of VRAM stays free beside it.  nullptr, with `why`, otherwise.
VramKvSlot* vram_kv_take(size_t need, int dev, const char*& why) {
    VramKv& v = vram_kv();
    const size_t budget = park_vram_budget();
    if (budget == 0) { why = "off"; return nullptr; }
    VramKvSlot* best = nullptr;
    for (auto& s : v.slots)
        if (s->tag == 0 && s->dev == dev && s->cap >= need && (best == nullptr || s->cap < best->cap)) best = s.get();
    if (best == nullptr) {
        size_t held = 0;
        for (size_t i = 0; i < v.slots.size();) {
            if (v.slots[i]->tag != 0) { held += v.slots[i]->cap; ++i; continue; }
            vram_kv_free(*v.slots[i]);
            v.slots.erase(v.slots.begin() + (std::ptrdiff_t) i);
        }
        const size_t want = (need + ((size_t) 64 << 20) - 1) & ~(((size_t) 64 << 20) - 1);
        if (held > budget || want > budget - held) { why = "budget"; return nullptr; }
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < want + ((size_t) 3 << 29)) {
            (void) cudaGetLastError();
            why = "vram";
            return nullptr;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, want) != cudaSuccess) { (void) cudaGetLastError(); why = "cudaMalloc"; return nullptr; }
        auto s = std::make_unique<VramKvSlot>();
        s->p = p; s->cap = want; s->dev = dev;
        best = s.get();
        v.slots.push_back(std::move(s));
    }
    best->tag = v.next_tag++;
    best->used = 0;
    best->parts.clear();
    return best;
}
// The live slot on the current device holding parts under `tag` (nullptr: none, or tag 0)
const VramKvSlot* vram_kv_find(uint64_t tag) {
    if (tag == 0) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
    for (const auto& s : vram_kv().slots) {
        if (s->tag == 0 || s->dev != dev) continue;
        for (const auto& p : s->parts)
            if (p.tag == tag) return s.get();
    }
    return nullptr;
}
// Whether the slot holds, under `tag`, at least sizes[i] bytes of every part i that has any; `at` gets the offsets
bool vram_kv_locate(const VramKvSlot& s, uint64_t tag, const std::array<size_t,5>& sizes, std::array<size_t,5>& at) {
    std::array<bool,5> have{};
    for (const auto& p : s.parts)
        if (p.tag == tag && p.part < at.size() && p.bytes >= sizes[p.part]) { have[p.part] = true; at[p.part] = p.offset; }
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] > 0 && !have[i]) return false;
    return true;
}

struct ParkAsync {
    std::mutex mu;
    std::future<cudaError_t> pending;
    struct Item { uint8_t* dst; size_t n, at; };
    std::vector<Item> items;
    uint8_t* stage = nullptr;
    size_t cap = 0, used = 0;
    void* host[2] = {nullptr, nullptr};   // pinned, 4 MiB each
    cudaStream_t stream = nullptr;
    int dev = -1;
    bool active = false;
    VramKvSlot* slot = nullptr;   // STRATA_PARK_VRAM_MIB: the begun park's slot (the stage is not used then)
    uint64_t slot_tag = 0;        // its tag, kept past launch for the image's and its layers' tokens
};
ParkAsync& park_async() { static ParkAsync a; return a; }
constexpr size_t kParkPiece = (size_t) 4 << 20;
bool park_async_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_PARK_ASYNC"); return v != nullptr && v[0] == '1'; }();
    return on;
#endif
}
bool on_device(const void* p) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    (void) p;   // (no pointer-attribute query in the shims: the slot takes no part, as when the query fails)
    return false;
#else
    cudaPointerAttributes at{};
    if (cudaPointerGetAttributes(&at, p) != cudaSuccess) { cudaGetLastError(); return false; }
    return at.type == cudaMemoryTypeDevice;
#endif
}
// STRATA_PARK_TRACE: where conversation_kv_save's time goes since the park's begin (ms): the pointer-attribute
// queries, the host buffer resizes and the copies (into the stage, or the synchronous ones).  Read by the park trace.
struct KvSaveTrace { double attrs = 0, resize = 0, copy = 0; long resize_faults = 0; };
KvSaveTrace& kv_save_trace() { static KvSaveTrace t; return t; }
bool park_trace_on() {
    static const bool on = std::getenv("STRATA_PARK_TRACE") != nullptr;
    return on;
}

bool transfer(void* dst, const void* src, size_t n, std::string& error) {
    if (!n) return true;
    if (!src || !dst) { error = "conversation snapshot: missing state buffer"; return false; }
    // Default handles both device allocations and device-mapped host pool aliases.
    const cudaError_t e = conversation_detail::copy_nonblocking(dst, src, n);
    if (e == cudaSuccess) return true;
    error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
    return false;
}

// STRATA_PARK_HOST_MEMCPY=1 (opt-in, default OFF): for kv_mode != 0 (streamed/draft-ring K/V whose parts 0..3 live
// in pinned host memory st.host.*), use resize_for_overwrite() and multi-threaded host std::memcpy instead of
// zero-filling resize() plus per-segment synchronous CUDA/WDDM copy calls.
bool park_host_memcpy_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PARK_HOST_MEMCPY");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

int park_copy_threads() {
    static const int n = [] {
        const char* v = std::getenv("STRATA_PARK_COPY_THREADS");
        const int parsed = v != nullptr ? std::atoi(v) : 8;
        return std::max(1, std::min(16, parsed > 0 ? parsed : 8));
    }();
    return n;
}

struct HostCopySpan {
    uint8_t* dst;
    const uint8_t* src;
    size_t n;
};

// Persistent worker pool for parallel host-to-host K/V copies (leaked intentionally on process exit so Windows CRT
// teardown never deadlocks on parked threads; 0% CPU while idle).
class HostCopyPool {
public:
    explicit HostCopyPool(int total_threads) : n_workers_(std::max(0, total_threads - 1)) {
        workers_.reserve((size_t) n_workers_);
        for (int i = 0; i < n_workers_; ++i) {
            workers_.emplace_back([this] {
                conversation_detail::background_thread_placement();
                uint64_t seen = 0;
                for (;;) {
                    const std::vector<HostCopySpan>* tasks = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_start_.wait(lk, [&] { return gen_ != seen; });
                        seen = gen_;
                        tasks = cur_tasks_;
                    }
                    if (tasks != nullptr) drain(*tasks);
                    if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(mu_);
                        cv_done_.notify_one();
                    }
                }
            });
        }
    }

    void run(const std::vector<HostCopySpan>& tasks) {
        if (tasks.empty()) return;
        if (n_workers_ <= 0 || tasks.size() <= 1) {
            for (const auto& t : tasks) {
                std::memcpy(t.dst, t.src, t.n);
                core::progress_beat();
            }
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_tasks_ = &tasks;
            next_idx_.store(0, std::memory_order_relaxed);
            remaining_.store(n_workers_, std::memory_order_release);
            ++gen_;
        }
        cv_start_.notify_all();
        drain(tasks);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
        cur_tasks_ = nullptr;
    }

private:
    void drain(const std::vector<HostCopySpan>& tasks) {
        const size_t total = tasks.size();
        for (;;) {
            const size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total) return;
            const HostCopySpan& t = tasks[idx];
            std::memcpy(t.dst, t.src, t.n);
            core::progress_beat();
        }
    }

    int n_workers_ = 0;
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    const std::vector<HostCopySpan>* cur_tasks_ = nullptr;
    std::atomic<size_t> next_idx_{0};
    std::atomic<int> remaining_{0};
    std::vector<std::thread> workers_;
};

void parallel_host_memcpy(const std::vector<HostCopySpan>& spans) {
    if (spans.empty()) return;
    static HostCopyPool* pool = new HostCopyPool(park_copy_threads());
    constexpr size_t kChunk = (size_t) 4 << 20;   // 4 MiB sub-spans for even thread load balancing
    std::vector<HostCopySpan> chunks;
    chunks.reserve(spans.size() * 2);
    for (const auto& s : spans) {
        if (s.n == 0) continue;
        size_t off = 0;
        while (off < s.n) {
            const size_t piece = std::min(kChunk, s.n - off);
            chunks.push_back({s.dst + off, s.src + off, piece});
            off += piece;
        }
    }
    pool->run(chunks);
}
} // namespace

bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                   int64_t upto, bool index, size_t& bytes, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> buffers = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    bytes = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const size_t n = buffers[i]->allocation_peak(sizes[i]);
        if (n == SIZE_MAX || !conversation_detail::add(bytes, n)) {
            error = "conversation snapshot: segmented K/V allocation overflow";
            return false;
        }
    }
    return true;
}

size_t conversation_kv_bytes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index) {
    size_t bytes = 0;
    std::string error;
    return conversation_kv_capture_bytes({}, st, g, upto, index, bytes, error) ? bytes : 0;
}

bool conversation_kv_save(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error,
                          int64_t unchanged_tokens, size_t* reused_bytes) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    if (unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells) {
        error = "conversation snapshot: invalid unchanged prefix";
        return false;
    }
    const int64_t whole_cells = (unchanged_tokens / l.page_size) * l.page_size;
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    const auto src = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<ConversationBuffer*,5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    // STRATA_PARK_VRAM_MIB: this layer's parts go into the park's slot under a fresh tag (0: no slot this park)
    image.dev_tag = park_async().slot != nullptr ? vram_kv().next_tag++ : 0;
    const bool fast_host = park_host_memcpy_on() && st.kv_mode != 0;
    std::vector<HostCopySpan> host_spans;
    for (size_t i = 0; i < dst.size(); ++i) {
        // Recopy the partial page and the indexer's moving spare row. Completed
        // pages/rows strictly before the first rewritten token remain identical.
        const size_t keep = i == 4 ? (index ? size_t(unchanged_tokens / strata::kernels::qsa_real_shapes().idx_block) * g.idx_key_dim * 4 : 0)
                                  : l.cells ? (sizes[i] / size_t(l.cells)) * size_t(whole_cells) : 0;
        if (keep > dst[i]->size()) { error = "conversation snapshot: missing reusable prefix"; return false; }
        if (fast_host && i < 4) {
            if (sizes[i] > keep && src[i] == nullptr) { error = "conversation snapshot: missing state buffer"; return false; }
            const bool trace = park_trace_on();
            const auto t1 = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const long rf0 = trace ? conversation_trace::thread_minflt() : 0;
            dst[i]->resize_for_overwrite(sizes[i]);
            if (trace) {
                kv_save_trace().resize += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                kv_save_trace().resize_faults += conversation_trace::thread_minflt() - rf0;
            }
            if (sizes[i] > keep && !dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                    host_spans.push_back({p, static_cast<const uint8_t*>(src[i]) + at, n});
                    return true;
                })) return false;
            if (reused_bytes) *reused_bytes += keep;
            continue;
        }
        {   // STRATA_PARK_VRAM_MIB: with a slot, the whole part goes device to device into it (a restore of this image
            // reads it from there) and the host buffer gets only the bytes past the kept prefix, read from the slot on
            // the background thread; a part the slot cannot take is copied synchronously - never through the stage,
            // whose offsets launch would read from the slot
            ParkAsync& a = park_async();
            if (a.slot != nullptr) {
                VramKvSlot& s = *a.slot;
                const bool fits = src[i] != nullptr && sizes[i] > 0 && s.used + sizes[i] <= s.cap &&
                                  (st.kv_mode == 0 || on_device(src[i]));   // (kv_mode 0: the pools are device memory)
                if (fits) {
                    const size_t at0 = s.used;
                    const cudaError_t e = conversation_detail::copy_nonblocking(static_cast<uint8_t*>(s.p) + at0, src[i], sizes[i], true);
                    if (e != cudaSuccess) { error = std::string("conversation snapshot slot copy: ") + cudaGetErrorString(e); return false; }
                    s.parts.push_back({image.dev_tag, i, at0, sizes[i]});
                    s.used += sizes[i];
                    dst[i]->resize_for_overwrite(sizes[i]);
                    if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                            a.items.push_back({p, n, at0 + at});
                            return true;
                        })) return false;
                } else {
                    dst[i]->resize(sizes[i]);
                    if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                            return transfer(p, src[i] ? static_cast<const uint8_t*>(src[i]) + at : nullptr, n, error);
                        })) return false;
                }
                if (reused_bytes) *reused_bytes += keep;
                continue;
            }
        }
        // STRATA_PARK_ASYNC: device bytes go to the VRAM stage now and into the buffer on the background thread
        ParkAsync& a = park_async();
        const bool trace = park_trace_on();
        auto tick = [trace] { return trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}; };
        const auto t0 = tick();
        // (kv_mode 0: the pools are device memory by construction, so no pointer-attribute query)
        const bool staged = a.active && src[i] != nullptr && sizes[i] > keep && a.used + (sizes[i] - keep) <= a.cap &&
                            (st.kv_mode == 0 || on_device(src[i]));
        const auto t1 = tick();
        const long rf0 = trace ? conversation_trace::thread_minflt() : 0;
        if (staged) dst[i]->resize_for_overwrite(sizes[i]);
        else dst[i]->resize(sizes[i]);
        const auto t2 = tick();
        if (trace) kv_save_trace().resize_faults += conversation_trace::thread_minflt() - rf0;
        const bool copied = dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                const uint8_t* s = src[i] ? static_cast<const uint8_t*>(src[i]) + at : nullptr;
                if (!staged) return transfer(p, s, n, error);
                const cudaError_t e = conversation_detail::copy_nonblocking(a.stage + a.used, s, n, true);
                if (e != cudaSuccess) { error = std::string("conversation snapshot stage copy: ") + cudaGetErrorString(e); return false; }
                a.items.push_back({p, n, a.used});
                a.used += n;
                return true;
            });
        if (trace) {
            auto ms = [](std::chrono::steady_clock::time_point x, std::chrono::steady_clock::time_point y) {
                return std::chrono::duration<double, std::milli>(y - x).count(); };
            KvSaveTrace& t = kv_save_trace();
            t.attrs += ms(t0, t1); t.resize += ms(t1, t2); t.copy += ms(t2, tick());
        }
        if (!copied) return false;
        if (reused_bytes) *reused_bytes += keep;
    }
    if (!host_spans.empty()) {
        const bool trace = park_trace_on();
        const auto tc0 = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        parallel_host_memcpy(host_spans);
        if (trace)
            kv_save_trace().copy += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    }
    return true;
}

bool conversation_kv_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                              int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (image.format != l.format || image.cells != l.cells || image.heads != g.n_head_kv ||
        image.head_dim != g.head_dim || image.page_size != l.page_size || image.pooled_rows != l.pooled_rows ||
        image.idx_dim != g.idx_key_dim) {
        error = "conversation snapshot: incompatible K/V geometry";
        return false;
    }
    for (size_t i = 0; i < src.size(); ++i)
        if (src[i]->size() != sizes[i]) { error = "conversation snapshot: invalid K/V payload size"; return false; }
    const auto dst = pools(st);
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
    return true;
}

namespace {
// After the authoritative pools were rewritten: the VRAM slots of a streamed state still hold the outgoing
// conversation, so resolve must refill them before any attention reads (shared by restore and direct copy).
bool refresh_residency(const QsaState& st, const ModelGeometry& g, int64_t upto, std::string& error) {
    if (st.kv_mode == 1) strata::kernels::kv_stream_reset(st.map, nullptr);
    if (st.kv_mode == 2 && upto > 0) {
        auto shapes = strata::kernels::qsa_real_shapes();
        shapes.n_head_kv = g.n_head_kv; shapes.head_dim = g.head_dim;
        const int64_t end = (upto + shapes.page_size - 1) / shapes.page_size;
        strata::kernels::kv_ring_restore(qsa_attn_pools(st), st.host, qsa_kv_format(st),
                                        std::max<int64_t>(0, end - st.n_slots), end, st.n_slots, shapes, nullptr);
    }
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot residency restore: ") + cudaGetErrorString(status);
    return false;
}

// A direct copy between two streamed states that are carved alike on one device (a batch slot's and the solo
// session's) can take the source's residency with it: the VRAM slots' pages and the map, device to device.  The
// reset above empties them, and the copied conversation then reads every block it attends to from the host copy
// again, a page at a time: measured on 2x RTX 3090 (1M context, 32K cells in VRAM, a 35K-token conversation), the
// windows behind an admission took 23 + 19 ms where the same windows take 12 + 10 once their blocks are in, and a
// solo request behind a slot's hand-back read 11% of 175K block reads from RAM (0.4% in a session that was never
// copied).  The pages are the source's view of the same bytes the host copy just received: a writer updates the
// host copy always and a slot's page when its block is resident, on either state, so a page copied here says what
// its block says in the target's host copy for every cell the conversation holds.  The call counters stay the
// target's.  Opt-in (#5864, off until the two-card measurement): STRATA_KV_COPY_RESIDENT=1; unset, the reset, as
// before.  False: not applicable (the caller resets).
bool copy_residency(const QsaState& from, const QsaState& to, const ModelGeometry& g, bool queued, bool& copied,
                    std::string& error) {
    copied = false;
    static const bool on = [] { const char* e = std::getenv("STRATA_KV_COPY_RESIDENT"); return e != nullptr && e[0] != '\0' && e[0] != '0'; }();
    const auto& mf = from.map;
    const auto& mt = to.map;
    if (!on || from.kv_mode != 1 || to.kv_mode != 1 || from.n_slots != to.n_slots || mf.n_slots != mt.n_slots ||
        mf.n_blocks != mt.n_blocks || mf.n_slots <= 0 || !mf.page_table || !mt.page_table || !mf.slot_block ||
        !mt.slot_block || !mf.slot_stamp || !mt.slot_stamp || !mf.slot_ref || !mt.slot_ref || !mf.ctl || !mt.ctl)
        return true;
    const auto s = strata::kernels::qsa_real_shapes();
    Layout lr{};
    if (!layout(from, g, from.n_slots * s.page_size, false, lr, error)) return false;   // the slots' pages: n_slots pages a pool
    const auto src = pools(from, true);
    const auto dst = pools(to, true);
    const std::array<size_t,4> sizes = {lr.data, lr.value_data, lr.scales, lr.value_scales};
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] && (!src[i] || !dst[i])) return true;   // (a pool this format does not have in VRAM: the reset)
    auto put = [&](void* d, const void* f, size_t bytes) {
        const cudaError_t e = conversation_detail::copy_nonblocking(d, f, bytes, queued);
        if (e == cudaSuccess) return true;
        error = std::string("conversation snapshot residency copy: ") + cudaGetErrorString(e);
        return false;
    };
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] && !put(dst[i], src[i], sizes[i])) return false;
    const size_t per_slot = (size_t) mf.n_slots * sizeof(int32_t);
    if (!put(mt.page_table, mf.page_table, (size_t) mf.n_blocks * sizeof(int32_t)) ||
        !put(mt.slot_block, mf.slot_block, per_slot) || !put(mt.slot_stamp, mf.slot_stamp, per_slot) ||
        !put(mt.slot_ref, mf.slot_ref, per_slot) ||
        !put(mt.ctl, mf.ctl, 4 * sizeof(int32_t)))   // the epoch, the clock hand, the last call's misses and overflow
        return false;
    copied = true;
    return true;
}
} // namespace

bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error, bool queued) {
    Layout lf{}, lt{};
    if (!layout(from, g, upto, index, lf, error) || !valid(from, lf, upto, error) ||
        !layout(to, g, upto, index, lt, error) || !valid(to, lt, upto, error)) return false;
    if (lf.format != lt.format || lf.cells != lt.cells || lf.page_size != lt.page_size ||
        lf.pooled_rows != lt.pooled_rows || lf.data != lt.data || lf.value_data != lt.value_data ||
        lf.scales != lt.scales || lf.value_scales != lt.value_scales || lf.pooled != lt.pooled) {
        error = "conversation snapshot: direct K/V copy between different layouts";
        return false;
    }
    // The same bytes conversation_kv_save + conversation_kv_restore move, without the host image: each part
    // straight from the source's authoritative pool into the target's (device or mapped host memory), through the
    // private non-blocking stream the other snapshot copies use (complete on return, before the residency refresh).
    // `queued`: the copies are only queued, and a streamed state's refresh waits for them on the device (an event).
    const auto src = pools(from);
    const auto dst = pools(to);
    const std::array<size_t,5> sizes = {lf.data, lf.value_data, lf.scales, lf.value_scales, lf.pooled};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (!sizes[i]) continue;
        if (!src[i] || !dst[i]) { error = "conversation snapshot: missing state buffer"; return false; }
        const cudaError_t e = conversation_detail::copy_nonblocking(dst[i], src[i], sizes[i], queued);
        if (e != cudaSuccess) { error = std::string("conversation snapshot direct copy: ") + cudaGetErrorString(e); return false; }
    }
    if (queued && to.kv_mode != 0) {
        const cudaError_t e = conversation_detail::order_after_queued();
        if (e != cudaSuccess) { error = std::string("conversation snapshot direct copy: ") + cudaGetErrorString(e); return false; }
    }
    bool resident = false;
    if (!copy_residency(from, to, g, queued, resident, error)) return false;
    if (resident) {
        const auto status = cudaGetLastError();
        if (status == cudaSuccess) return true;
        error = std::string("conversation snapshot residency copy: ") + cudaGetErrorString(status);
        return false;
    }
    return refresh_residency(to, g, upto, error);
}

bool conversation_kv_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t upto, bool index, std::string& error) {
    // STRATA_PARK_VRAM_MIB: from the image's VRAM slot when it holds every part (no host buffer is read: no join)
    const VramKvSlot* slot = vram_kv_find(image.dev_tag);
    if (slot == nullptr) conversation_park_join();
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto dst = pools(st);
    std::array<size_t,5> sizes{}, off{};
    for (size_t i = 0; i < src.size(); ++i) sizes[i] = src[i]->size();
    if (slot != nullptr && !vram_kv_locate(*slot, image.dev_tag, sizes, off)) { slot = nullptr; conversation_park_join(); }
    if (slot != nullptr) {
        for (size_t i = 0; i < src.size(); ++i)
            if (!transfer(dst[i], static_cast<const uint8_t*>(slot->p) + off[i], sizes[i], error)) return false;
        return refresh_residency(st, g, upto, error);
    }
    if (park_host_memcpy_on() && st.kv_mode != 0) {
        std::vector<HostCopySpan> host_spans;
        for (size_t i = 0; i < 4; ++i) {
            if (src[i]->size() > 0 && !dst[i]) { error = "conversation snapshot: missing state buffer"; return false; }
            if (!src[i]->visit(0, src[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                    host_spans.push_back({static_cast<uint8_t*>(dst[i]) + at, p, n});
                    return true;
                })) return false;
        }
        parallel_host_memcpy(host_spans);
        if (!src[4]->visit(0, src[4]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return transfer(static_cast<uint8_t*>(dst[4]) + at, p, n, error);
            })) return false;
        return refresh_residency(st, g, upto, error);
    }
    for (size_t i = 0; i < src.size(); ++i)
        if (!src[i]->visit(0, src[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return transfer(static_cast<uint8_t*>(dst[i]) + at, p, n, error);
            })) return false;
    return refresh_residency(st, g, upto, error);
}

bool conversation_kv_restore_prefix(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                    int64_t captured, int64_t upto, bool index, std::string& error) {
    const VramKvSlot* slot = vram_kv_find(image.dev_tag);   // (STRATA_PARK_VRAM_MIB, as in conversation_kv_restore)
    if (slot == nullptr) conversation_park_join();
    if (upto < 0 || upto > captured) {
        error = "conversation snapshot: prefix beyond the captured K/V";
        return false;
    }
    if (!conversation_kv_validate(image, st, g, captured, index, error)) return false;
    Layout l{};   // the prefix's extent; validation above checked the image against the captured one
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] > src[i]->size()) { error = "conversation snapshot: prefix beyond the K/V payload"; return false; }
    const auto dst = pools(st);
    // STRATA_PARK_VRAM_MIB: the prefix is the leading bytes of each part in the slot too
    std::array<size_t,5> off{};
    if (slot != nullptr && !vram_kv_locate(*slot, image.dev_tag, sizes, off)) { slot = nullptr; conversation_park_join(); }
    if (slot != nullptr) {
        for (size_t i = 0; i < src.size(); ++i)
            if (!transfer(dst[i], static_cast<const uint8_t*>(slot->p) + off[i], sizes[i], error)) return false;
        return refresh_residency(st, g, upto, error);
    }
    if (park_host_memcpy_on() && st.kv_mode != 0) {
        std::vector<HostCopySpan> host_spans;
        for (size_t i = 0; i < 4; ++i) {
            if (sizes[i] > 0 && !dst[i]) { error = "conversation snapshot: missing state buffer"; return false; }
            if (!src[i]->visit(0, sizes[i], [&](const uint8_t* p, size_t n, size_t at) {
                    host_spans.push_back({static_cast<uint8_t*>(dst[i]) + at, p, n});
                    return true;
                })) return false;
        }
        parallel_host_memcpy(host_spans);
        if (!src[4]->visit(0, sizes[4], [&](const uint8_t* p, size_t n, size_t at) {
                return transfer(static_cast<uint8_t*>(dst[4]) + at, p, n, error);
            })) return false;
        return refresh_residency(st, g, upto, error);
    }
    for (size_t i = 0; i < src.size(); ++i)
        if (!src[i]->visit(0, sizes[i], [&](const uint8_t* p, size_t n, size_t at) {
                return transfer(static_cast<uint8_t*>(dst[i]) + at, p, n, error);
            })) return false;
    return refresh_residency(st, g, upto, error);
}

bool conversation_kv_part_sizes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index,
                                std::array<uint64_t, 5>& sizes, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    return true;
}

namespace {
std::array<ConversationBuffer*, 5> swap_buffers(ConversationKv& kv) {
    return {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
}

bool swap_range(const void* p, size_t n) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    return n == 0 || (p != nullptr && n <= UINTPTR_MAX - a);
}

bool swap_overlap(const void* a, size_t an, const void* b, size_t bn) {
    if (!an || !bn) return false;
    const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x < y + bn && y < x + an;
}

// Check full allocated segment capacities, not merely the currently used bytes.
// Device aliases are compared in their own address space; they may have the
// same numeric value as their corresponding CPU mapping on a UVA platform.
bool swap_ranges_valid(const ConversationSwapPlan& plan, const uint8_t* scratch, size_t scratch_bytes,
                       std::string& error) {
    auto bad = [&] { error = "conversation swap: overlapping or invalid address range"; return false; };
    if (scratch_bytes && !swap_range(scratch, scratch_bytes)) return bad();
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        const auto& x = plan.layers[l];
        const auto xd = pools(*x.state);
        for (size_t p = 0; p < 5; ++p) {
            const size_t n = std::max(x.active_bytes[p], x.incoming_bytes[p]);
            if (!swap_range(xd[p], n) || (p < 4 && !swap_range(x.active[p], n))) return bad();
            if (scratch_bytes && (swap_overlap(xd[p], n, scratch, scratch_bytes) ||
                                  (p < 4 && swap_overlap(x.active[p], n, scratch, scratch_bytes)))) return bad();
            for (size_t m = 0; m < plan.layers.size(); ++m) {
                const auto& y = plan.layers[m];
                const auto yd = pools(*y.state);
                for (size_t q = 0; q < 5; ++q) {
                    const size_t z = std::max(y.active_bytes[q], y.incoming_bytes[q]);
                    if ((l != m || p != q) && swap_overlap(xd[p], n, yd[q], z)) return bad();
                    if (p < 4 && q < 4 && (l != m || p != q) &&
                        swap_overlap(x.active[p], n, y.active[q], z)) return bad();
                    if (p < 4 && q == 4 && swap_overlap(x.active[p], n, yd[q], z)) return bad();
                }
            }
        }
    }
    // Include the new outgoing pooled buffers as well as every incoming part.
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        const auto xb = swap_buffers(*plan.layers[l].image);
        for (size_t p = 0; p < 6; ++p) {
            const ConversationBuffer& a = p == 5 ? plan.layers[l].pooled : *xb[p];
            if (!a.visit_allocations([&](const uint8_t* ap, size_t an, size_t ai) {
                strata::core::progress_beat();
                if (!swap_range(ap, an) || swap_overlap(ap, an, scratch, scratch_bytes)) return false;
                for (size_t m = 0; m < plan.layers.size(); ++m) {
                    const auto& y = plan.layers[m];
                    const auto yd = pools(*y.state);
                    const auto yb = swap_buffers(*y.image);
                    for (size_t q = 0; q < 5; ++q) {
                        const size_t n = std::max(y.active_bytes[q], y.incoming_bytes[q]);
                        if (swap_overlap(ap, an, yd[q], n) ||
                            (q < 4 && swap_overlap(ap, an, y.active[q], n))) return false;
                    }
                    for (size_t q = 0; q < 6; ++q) {
                        const ConversationBuffer& b = q == 5 ? y.pooled : *yb[q];
                        if (!b.visit_allocations([&](const uint8_t* bp, size_t bn, size_t bi) {
                            if (!swap_range(bp, bn)) return false;
                            return (l == m && p == q && ai == bi) || !swap_overlap(ap, an, bp, bn);
                        })) return false;
                    }
                }
                return true;
            })) return bad();
        }
    }
    return true;
}
} // namespace

bool conversation_kv_swap_prepare(ConversationSwapPlan& plan, SavedConversation& incoming,
                                  const SessionState& ss, const ModelGeometry& g,
                                  const QsaState* draft, int64_t active_tokens, std::string& error) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    (void) plan; (void) incoming; (void) ss; (void) g; (void) draft; (void) active_tokens;
    error = "conversation swap: host mapping is not verified on this backend";
    return false;
#else
    const size_t main_layers = (size_t) std::max<int64_t>(ss.qsa_alloc, 0);
    if (!main_layers || incoming.kv.size() != main_layers + (draft ? 1 : 0)) {
        error = "conversation swap: incompatible layer count";
        return false;
    }
    plan.layers.clear();
    plan.layers.reserve(incoming.kv.size());
    const int64_t incoming_tokens = (int64_t) incoming.live.ids.size();
    for (size_t j = 0; j < incoming.kv.size(); ++j) {
        const bool index = j < main_layers;
        const QsaState& st = index ? ss.qsa_states[(size_t) ss.qsa_ord0 + j] : *draft;
        ConversationKv& image = incoming.kv[j];
        Layout a{}, b{};
        if ((index && st.kv_mode != 1) || (!index && st.kv_mode != 1 && st.kv_mode != 2) ||
            image.dev_tag || image.pending || !st.host_cpu_base || !st.host_device_base || !st.host_allocation_bytes ||
            !layout(st, g, active_tokens, index, a, error) || !valid(st, a, active_tokens, error) ||
            !layout(st, g, incoming_tokens, index, b, error) || !valid(st, b, incoming_tokens, error) ||
            !conversation_kv_validate(image, st, g, incoming_tokens, index, error)) {
            if (error.empty()) error = "conversation swap: unsupported host K/V";
            return false;
        }
        ConversationKvSwapLayer layer;
        layer.state = &st;
        layer.image = &image;
        layer.active_bytes = {a.data, a.value_data, a.scales, a.value_scales, a.pooled};
        layer.incoming_bytes = {b.data, b.value_data, b.scales, b.value_scales, b.pooled};
        if (index && (st.idx_pooled != st.idx_pooled_allocation ||
                      std::max(a.pooled, b.pooled) > st.idx_pooled_allocation_bytes ||
                      !swap_range(st.idx_pooled_allocation, st.idx_pooled_allocation_bytes))) {
            error = "conversation swap: device index outside its allocation";
            return false;
        }
        layer.format = a.format; layer.cells = a.cells; layer.pooled_rows = a.pooled_rows; layer.page_size = a.page_size;
        const auto aliases = pools(st);
        const uintptr_t cpu = reinterpret_cast<uintptr_t>(st.host_cpu_base);
        const uintptr_t base = reinterpret_cast<uintptr_t>(st.host_device_base);
        if (!swap_range(st.host_cpu_base, st.host_allocation_bytes) ||
            !swap_range(st.host_device_base, st.host_allocation_bytes)) {
            error = "conversation swap: invalid mapped allocation";
            return false;
        }
        for (size_t i = 0; i < 4; ++i) {
            const size_t n = std::max(layer.active_bytes[i], layer.incoming_bytes[i]);
            if (!n) continue;
            const uintptr_t alias = reinterpret_cast<uintptr_t>(aliases[i]);
            if (alias < base || alias - base > st.host_allocation_bytes ||
                n > st.host_allocation_bytes - (alias - base)) {
                error = "conversation swap: host alias outside its allocation";
                return false;
            }
            layer.active[i] = reinterpret_cast<uint8_t*>(cpu + (alias - base));
        }
        plan.layers.push_back(std::move(layer));
    }
    return swap_ranges_valid(plan, nullptr, 0, error);
#endif
}

bool conversation_kv_swap_reserve(ConversationSwapPlan& plan, uint8_t* scratch, size_t block_bytes,
                                  bool& transfer_failed, std::string& error) {
    transfer_failed = false;
    if (!scratch || !block_bytes) { error = "conversation swap: no scratch block"; return false; }
    plan.final_additional_bytes = block_bytes;
    for (auto& layer : plan.layers) {
        const auto buffers = swap_buffers(*layer.image);
        for (size_t i = 0; i < 4; ++i) {
            ConversationBuffer& buffer = *buffers[i];
            const size_t old_size = buffer.size(), old_bytes = buffer.bytes();
            const size_t target = std::max(layer.active_bytes[i], layer.incoming_bytes[i]);
            size_t old_capacity = 0;
            if (target > old_size && !buffer.visit_allocations([&](const uint8_t*, size_t n, size_t) {
                    return conversation_detail::add(old_capacity, n);
                })) {
                error = "conversation swap: growth capacity overflow";
                return false;
            }
            buffer.resize_for_overwrite(target);
            const size_t new_bytes = buffer.bytes();
            // Existing spare capacity may not have been touched by B. Charge it
            // when A grows into it, as well as every newly reserved allocation.
            if (new_bytes < old_bytes || (target > old_size && old_capacity < old_size) ||
                !conversation_detail::add(plan.final_additional_bytes, new_bytes - old_bytes) ||
                (target > old_size && !conversation_detail::add(plan.final_additional_bytes, old_capacity - old_size))) {
                error = "conversation swap: growth byte count overflow";
                return false;
            }
        }
        layer.pooled.resize_for_overwrite(layer.active_bytes[4]);
        // The subsequent synchronous transfer populates pooled.size() bytes.
        // Its unused capacity and directory need not have been resident.
        if (layer.pooled.bytes() < layer.pooled.size() ||
            !conversation_detail::add(plan.final_additional_bytes, layer.pooled.bytes() - layer.pooled.size())) {
            error = "conversation swap: index capacity overflow";
            return false;
        }
    }
    if (!swap_ranges_valid(plan, scratch, block_bytes, error)) return false;
    // Save the outgoing device index, including its moving spare row, before
    // restoring any of the incoming pooled rows or checkpoint state.
    for (auto& layer : plan.layers) {
        const void* source = pools(*layer.state)[4];
        if (!layer.pooled.visit(0, layer.pooled.size(), [&](uint8_t* p, size_t n, size_t at) {
                return transfer(p, source ? static_cast<const uint8_t*>(source) + at : nullptr, n, error);
            })) {
            transfer_failed = true;
            return false;
        }
    }
    return true;
}

void conversation_kv_swap_rollback(ConversationSwapPlan& plan) {
    for (auto& layer : plan.layers) {
        const auto buffers = swap_buffers(*layer.image);
        for (size_t i = 0; i < 4; ++i) buffers[i]->resize_for_overwrite(layer.incoming_bytes[i]);
    }
}

bool conversation_kv_swap_exchange(ConversationSwapPlan& plan, const ModelGeometry& g,
                                   int64_t incoming_tokens, uint8_t* scratch, size_t block_bytes,
                                   bool& written, std::string& error) {
    for (auto& layer : plan.layers) {
        const auto buffers = swap_buffers(*layer.image);
        for (size_t i = 0; i < 4; ++i) {
            if (!conversation_buffer_exchange(*buffers[i], layer.active[i], layer.active_bytes[i],
                                              layer.incoming_bytes[i], scratch, block_bytes, written)) {
                error = "conversation swap: host exchange failed";
                return false;
            }
        }
    }
    // The device index is not a CPU mapping. Restore it using the existing
    // transfer path, then invalidate streaming slots or refill the draft ring.
    for (auto& layer : plan.layers) {
        void* target = pools(*layer.state)[4];
        if (!layer.image->pooled.visit(0, layer.incoming_bytes[4], [&](const uint8_t* p, size_t n, size_t at) {
                return transfer(target ? static_cast<uint8_t*>(target) + at : nullptr, p, n, error);
            }) || !refresh_residency(*layer.state, g, incoming_tokens, error)) return false;
    }
    return true;
}

void conversation_kv_swap_publish(ConversationSwapPlan& plan, SavedConversation& incoming,
                                 SavedConversation& outgoing, const ModelGeometry& g) {
    for (auto& layer : plan.layers) {
        auto& kv = *layer.image;
        const auto buffers = swap_buffers(kv);
        for (size_t i = 0; i < 4; ++i) buffers[i]->resize_for_overwrite(layer.active_bytes[i]);
        kv.pooled = std::move(layer.pooled);
        kv.format = layer.format; kv.cells = layer.cells; kv.heads = g.n_head_kv; kv.head_dim = g.head_dim;
        kv.page_size = layer.page_size; kv.pooled_rows = layer.pooled_rows; kv.idx_dim = g.idx_key_dim;
        kv.dev_tag = 0;
    }
    outgoing.kv = std::move(incoming.kv);
}

bool conversation_kv_source(SessionKvSource& out, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    SessionKvSource s;
    s.format = l.format; s.cells = l.cells; s.heads = g.n_head_kv; s.head_dim = g.head_dim;
    s.page_size = l.page_size; s.pooled_rows = l.pooled_rows; s.idx_dim = g.idx_key_dim;
    s.sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const auto src = pools(st);
    const auto sizes = s.sizes;
    auto why = std::make_shared<std::string>();
    s.read = [src, sizes, why](size_t part, size_t offset, void* dst, size_t n) {
        if (part >= 5 || offset > sizes[part] || n > sizes[part] - offset) { *why = "K/V read out of range"; return false; }
        return transfer(dst, src[part] ? static_cast<const uint8_t*>(src[part]) + offset : nullptr, n, *why);
    };
    s.error = [why] { return *why; };
    out = std::move(s);
    return true;
}

bool conversation_kv_verify(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, uint64_t& fingerprint, std::string& error) {
    conversation_park_join();
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    std::array<uint8_t, 65536> buffer;
    uint64_t hash = 1469598103934665603ull;
    auto compare = [&](const void* device, const uint8_t* expected, size_t bytes, bool include_hash) {
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = std::min(buffer.size(), bytes - offset);
            if (!transfer(buffer.data(), static_cast<const uint8_t*>(device) + offset, n, error)) return false;
            if (std::memcmp(buffer.data(), expected + offset, n) != 0) {
                error = "conversation snapshot: restored K/V bytes differ";
                return false;
            }
            if (include_hash) for (size_t i = 0; i < n; ++i) { hash ^= buffer[i]; hash *= 1099511628211ull; }
            offset += n;
        }
        return true;
    };
    const std::array<const ConversationBuffer*, 5> saved = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto authoritative = pools(st);
    for (size_t i = 0; i < saved.size(); ++i)
        if (!saved[i]->visit(0, saved[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return compare(static_cast<const uint8_t*>(authoritative[i]) + at, p, n, true);
            })) return false;
    if (st.kv_mode == 2 && image.cells > 0) {
        const auto resident = pools(st, true);
        const int64_t end = image.cells / image.page_size;
        const int64_t begin = std::max<int64_t>(0, end - st.n_slots);
        for (size_t i = 0; i < 4; ++i) {
            if (saved[i]->empty()) continue;
            const size_t page_bytes = saved[i]->size() / size_t(end);
            for (int64_t page = begin; page < end; ++page)
                if (!saved[i]->visit(size_t(page) * page_bytes, page_bytes,
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = size_t(page % st.n_slots) * page_bytes + at - size_t(page) * page_bytes;
                            return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, false);
                        })) return false;
        }
    }
    fingerprint = hash;
    return true;
}

void conversation_park_join() {
    ParkAsync& a = park_async();
    std::lock_guard<std::mutex> lk(a.mu);
    if (a.pending.valid()) {
        const cudaError_t e = a.pending.get();
        if (e != cudaSuccess) std::fprintf(stderr, "strata: STRATA_PARK_ASYNC: a parked K/V copy failed (%s)\n", cudaGetErrorString(e));
    }
}

void conversation_kv_save_trace(double& attrs_ms, double& resize_ms, double& copy_ms) {
    const KvSaveTrace& t = kv_save_trace();
    attrs_ms = t.attrs; resize_ms = t.resize; copy_ms = t.copy;
}

long conversation_kv_save_trace_faults() { return kv_save_trace().resize_faults; }

bool conversation_park_async_begin(size_t need) {
    if (park_trace_on()) kv_save_trace() = {};   // (the sums cover this park's saves)
    conversation_park_join();   // (the stage is reused)
    ParkAsync& a = park_async();
    a.active = false;
    a.items.clear();
    a.used = 0;
    a.slot = nullptr;
    a.slot_tag = 0;
    if (!park_async_on() || need == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    // STRATA_PARK_VRAM_MIB: a slot of the whole K/V instead of the stage, while the budget allows - taken before the
    // stage would be re-allocated, so a growing conversation's park pays no cudaFree (a device sync) when it gets one
    const char* why = "";
    a.slot = vram_kv_take(need, dev, why);
    a.slot_tag = a.slot != nullptr ? a.slot->tag : 0;
    if (park_trace() && park_vram_budget() != 0) {
        if (a.slot != nullptr)
            std::fprintf(stderr, "strata parktrace: kv slot %zu MB tag %llu\n", need >> 20, (unsigned long long) a.slot_tag);
        else
            std::fprintf(stderr, "strata parktrace: kv slot: none (%s)\n", why);
    }
    if (a.stage != nullptr && ((a.slot == nullptr && a.cap < need) || a.dev != dev)) {
        const int cur = dev;
        (void) cudaSetDevice(a.dev); (void) cudaFree(a.stage); (void) cudaSetDevice(cur);
        a.stage = nullptr; a.cap = 0;
    }
    if (a.stream != nullptr && a.dev != dev) {
        const int cur = dev;
        (void) cudaSetDevice(a.dev); (void) cudaStreamDestroy(a.stream);
        (void) cudaFreeHost(a.host[0]); (void) cudaFreeHost(a.host[1]); (void) cudaSetDevice(cur);
        a.stream = nullptr; a.host[0] = a.host[1] = nullptr;
    }
    a.dev = dev;
    if (a.stream == nullptr &&
        (cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking) != cudaSuccess ||
         cudaMallocHost(&a.host[0], kParkPiece) != cudaSuccess || cudaMallocHost(&a.host[1], kParkPiece) != cudaSuccess)) {
        if (a.host[0]) (void) cudaFreeHost(a.host[0]);
        if (a.host[1]) (void) cudaFreeHost(a.host[1]);
        if (a.stream) (void) cudaStreamDestroy(a.stream);
        a.stream = nullptr; a.host[0] = a.host[1] = nullptr;
        (void) cudaGetLastError();
        if (a.slot != nullptr) { vram_kv_release(*a.slot); a.slot = nullptr; a.slot_tag = 0; }   // (STRATA_PARK_VRAM_MIB)
        return false;
    }
    if (a.slot != nullptr) {   // STRATA_PARK_VRAM_MIB: the slot stands in for the stage this park
        a.active = true;
        return true;
    }
    if (a.stage == nullptr) {
        // rounded up to 64 MiB: the next parks of a growing conversation reuse it instead of re-allocating (a cudaFree
        // synchronizes the device, and the checkpoint DMA is in flight at this point)
        const size_t want = (need + ((size_t) 64 << 20) - 1) & ~(((size_t) 64 << 20) - 1);
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < want + ((size_t) 3 << 29) ||
            cudaMalloc((void**) &a.stage, want) != cudaSuccess) {
            a.stage = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        a.cap = want;
    }
    a.active = true;
    return true;
}

void conversation_park_async_abandon() {
    ParkAsync& a = park_async();
    if (!a.active) return;
    a.active = false;
    a.items.clear();
    cudaStream_t s = nullptr;
    if (conversation_detail::private_stream(s) == cudaSuccess) (void) cudaStreamSynchronize(s);   // nothing reads the stage after
    (void) cudaGetLastError();
    if (a.slot != nullptr) { vram_kv_release(*a.slot); a.slot = nullptr; a.slot_tag = 0; }   // (STRATA_PARK_VRAM_MIB)
}

bool conversation_park_async_launch(std::string& error) {
    ParkAsync& a = park_async();
    if (!a.active) return true;
    a.active = false;
    cudaStream_t s = nullptr;
    cudaError_t e = conversation_detail::private_stream(s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);   // the device-to-device copies into the stage
    if (e != cudaSuccess) {
        a.items.clear();
        if (a.slot != nullptr) { vram_kv_release(*a.slot); a.slot = nullptr; a.slot_tag = 0; }   // (STRATA_PARK_VRAM_MIB)
        error = std::string("conversation snapshot stage: ") + cudaGetErrorString(e);
        return false;
    }
    // STRATA_PARK_VRAM_MIB: the host copies read the slot; it stays until the image and its K/V layers go (their tokens)
    const uint8_t* stage = a.slot != nullptr ? static_cast<const uint8_t*>(a.slot->p) : a.stage;
    a.slot = nullptr;
    if (a.items.empty()) return true;
    std::vector<ParkAsync::Item> items;
    items.swap(a.items);
    void* host[2] = {a.host[0], a.host[1]};
    cudaStream_t st = a.stream;
    const int dev = a.dev;
    std::lock_guard<std::mutex> lk(a.mu);
    // two pinned pieces in turn: the next piece's DMA runs while this one is copied into its segment
    a.pending = std::async(std::launch::async, [items = std::move(items), stage, host, st, dev] {
        conversation_detail::background_thread_placement();
        (void) cudaSetDevice(dev);
        cudaEvent_t done[2] = {nullptr, nullptr};
        cudaError_t e = cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming | cudaEventBlockingSync);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming | cudaEventBlockingSync);
        struct Piece { uint8_t* dst; size_t n; };
        Piece held[2] = {{nullptr, 0}, {nullptr, 0}};
        int b = 0;
        auto land = [&](int k) {
            if (held[k].dst == nullptr || e != cudaSuccess) return;
            e = cudaEventSynchronize(done[k]);
            if (e == cudaSuccess) std::memcpy(held[k].dst, host[k], held[k].n);
            held[k] = {nullptr, 0};
        };
        for (const auto& it : items)
            for (size_t o = 0; e == cudaSuccess && o < it.n; o += kParkPiece) {
                const size_t n = std::min(kParkPiece, it.n - o);
                land(b);
                if (e == cudaSuccess) e = cudaMemcpyAsync(host[b], stage + it.at + o, n, cudaMemcpyDeviceToHost, st);
                if (e == cudaSuccess) e = cudaEventRecord(done[b], st);
                if (e == cudaSuccess) held[b] = {it.dst + o, n};
                b ^= 1;
            }
        land(b);
        land(b ^ 1);
        for (cudaEvent_t d : done) if (d) (void) cudaEventDestroy(d);
        return e;
    });
    return true;
}

uint64_t conversation_park_slot_tag() { return park_async().slot_tag; }

void conversation_park_slot_release(uint64_t tag) {
    if (tag == 0) return;
    for (auto& s : vram_kv().slots)
        if (s->tag == tag) { vram_kv_release(*s); return; }
}

size_t conversation_park_vram_release_all() {
    if (park_vram_budget() == 0) return 0;   // off: nothing was taken, and the stage stays as it was
    conversation_park_join();   // the background copy may be reading a slot or the stage
    ParkAsync& a = park_async();
    VramKv& v = vram_kv();
    size_t freed = 0;
    for (size_t i = 0; i < v.slots.size();) {
        if (a.active && v.slots[i].get() == a.slot) { ++i; continue; }   // a park in progress keeps its own
        freed += v.slots[i]->cap;
        vram_kv_free(*v.slots[i]);
        v.slots.erase(v.slots.begin() + (std::ptrdiff_t) i);
    }
    if (a.stage != nullptr && !a.active) {
        int cur = a.dev;
        (void) cudaGetDevice(&cur);
        if (cur != a.dev) (void) cudaSetDevice(a.dev);
        (void) cudaFree(a.stage);
        if (cur != a.dev) (void) cudaSetDevice(cur);
        (void) cudaGetLastError();
        freed += a.cap;
        a.stage = nullptr; a.cap = 0;
    }
    return freed;
}

void conversation_park_join_for(const SavedConversation& image) {
    size_t hits = 0;
    for (const auto& k : image.kv) hits += vram_kv_find(k.dev_tag) != nullptr ? 1 : 0;
    if (park_trace() && park_vram_budget() != 0)
        std::fprintf(stderr, "strata parktrace: kv restore: %zu of %zu layers from the slot\n", hits, image.kv.size());
    if (hits < image.kv.size()) conversation_park_join();
}

// ---- ckpt-tree v2 (ckpt_tree.hpp): the K/V of a branch ------------------------------------------------------
namespace {
// Where a branch's cells and rows sit in a layer's pool and in its buffers: parts 0..3 by page (the pool is
// [page][kv_head][page_size][head_dim], so a page is one span), part 4 (the indexer's pooled rows) by row.
struct RangeLayout {
    int format = 0;
    int64_t heads = 0, head_dim = 0, page_size = 0, idx_dim = 0;
    int64_t page0 = 0, page1 = 0, row0 = 0, row1 = 0;
    std::array<size_t, 5> unit_bytes{};   // of one page (parts 0..3) or of one row (part 4)
    std::array<size_t, 5> bytes{};        // what the branch holds of each part
};

const QsaState& range_layer(const SessionState& ss, const QsaState* draft, size_t i) {
    return i < conversation_detail::owned_qsa(ss) ? conversation_detail::owned(ss, i) : *draft;
}
std::array<ConversationBuffer*, 5> range_buffers(ConversationKv& k) {
    return {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
}
std::array<const ConversationBuffer*, 5> range_buffers(const ConversationKv& k) {
    return {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
}

// The branch of cells [from, upto): pages [from / page, ceil(upto / page)) and, where the layer has an indexer, the
// rows [from / block, upto / block).  The row a position ends in is the indexer's moving spare row: the checkpoint
// restore rebuilds it, so no branch holds it.
bool range_layout(const QsaState& st, const ModelGeometry& g, int64_t from, int64_t upto, bool index, RangeLayout& r,
                  std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const int64_t page = l.page_size, block = strata::kernels::qsa_real_shapes().idx_block;
    r = RangeLayout{};
    r.format = l.format;
    r.heads = g.n_head_kv;
    r.head_dim = g.head_dim;
    r.page_size = page;
    r.idx_dim = g.idx_key_dim;
    r.page0 = from / page;
    r.page1 = (upto + page - 1) / page;
    if (index) { r.row0 = from / block; r.row1 = upto / block; }
    const std::array<size_t, 5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<int64_t, 5> units = {l.cells, l.cells, l.cells, l.cells, l.pooled_rows};   // of one cell, of one row
    for (size_t k = 0; k < sizes.size(); ++k) {
        if (sizes[k] == 0) continue;
        if (units[k] <= 0 || sizes[k] % (size_t) units[k] != 0) {
            error = "conversation snapshot: a K/V range is not whole pages";
            return false;
        }
        const size_t per = sizes[k] / (size_t) units[k];   // of one cell (parts 0..3) or of one row (part 4)
        if (k < 4 && per > SIZE_MAX / (size_t) page) {
            error = "conversation snapshot: K/V range byte count overflow";
            return false;
        }
        r.unit_bytes[k] = k < 4 ? per * (size_t) page : per;
    }
    if (r.page1 <= r.page0 || r.row1 < r.row0 || r.row1 > l.pooled_rows) {
        error = "conversation snapshot: invalid K/V range";
        return false;
    }
    for (size_t k = 0; k < sizes.size(); ++k)
        r.bytes[k] = (size_t) (k < 4 ? r.page1 - r.page0 : r.row1 - r.row0) * r.unit_bytes[k];
    return true;
}

// One copy on the private copy stream; the caller waits for the stream once everything is queued
bool range_put(void* dst, const void* src, size_t n, std::string& error) {
    if (n == 0) return true;
    if (src == nullptr || dst == nullptr) { error = "conversation snapshot: missing state buffer"; return false; }
    const cudaError_t e = conversation_detail::copy_nonblocking(dst, src, n, true);
    if (e == cudaSuccess) return true;
    error = std::string("conversation snapshot range copy: ") + cudaGetErrorString(e);
    return false;
}

// A root path's branches checked against the session and laid out, before anything is read or written
bool path_layouts(const std::vector<const ConversationKvRange*>& path, const SessionState& ss, const ModelGeometry& g,
                  const QsaState* draft, std::vector<std::vector<RangeLayout>>& rl, std::string& error) {
    const size_t owned = conversation_detail::owned_qsa(ss);
    const size_t layers = owned + (draft != nullptr ? 1 : 0);
    const auto s = strata::kernels::qsa_real_shapes();
    if (layers == 0 || path.empty()) {
        error = "conversation snapshot: invalid K/V path";
        return false;
    }
    rl.assign(path.size(), std::vector<RangeLayout>(layers));
    for (size_t r = 0; r < path.size(); ++r) {
        if (path[r] == nullptr || path[r]->layers.size() != layers) {
            error = "conversation snapshot: invalid K/V path";
            return false;
        }
        const ConversationKvRange& range = *path[r];
        for (size_t i = 0; i < layers; ++i) {
            const bool index = i < owned;
            RangeLayout& l = rl[r][i];
            if (!range_layout(range_layer(ss, draft, i), g, range.cell_lo, range.cell_hi, index, l, error)) return false;
            const ConversationKv& k = range.layers[i];
            // the pages are laid out from the range's own ends; its rows are the indexer's completed ones, which stop
            // short of the last page's end when the capture was not on a block's boundary (a layer without an indexer
            // holds none, whatever the range's row bounds say)
            bool rows_ok = true;
            if (index) {
                rows_ok = range.row_lo >= 0 && range.row_lo >= l.row0 && range.row_hi >= range.row_lo && range.row_hi <= l.row1 &&
                          l.unit_bytes[4] > 0;
                l.row0 = range.row_lo;
                l.row1 = range.row_hi;
                l.bytes[4] = rows_ok ? (size_t) (l.row1 - l.row0) * l.unit_bytes[4] : SIZE_MAX;
            }
            if (!rows_ok || l.page0 * s.page_size != range.cell_lo || k.format != l.format ||
                k.heads != l.heads || k.head_dim != l.head_dim || k.page_size != l.page_size || k.idx_dim != l.idx_dim) {
                error = "conversation snapshot: incompatible K/V range (branch " + std::to_string(r) + ", layer " +
                        std::to_string(i) + ": cells [" + std::to_string(range.cell_lo) + ", " +
                        std::to_string(range.cell_hi) + "), rows [" + std::to_string(range.row_lo) + ", " +
                        std::to_string(range.row_hi) + "), format " + std::to_string(k.format) + "/" +
                        std::to_string(l.format) + ")";
                return false;
            }
            const auto buf = range_buffers(k);
            for (size_t p = 0; p < buf.size(); ++p)
                if (buf[p]->size() != l.bytes[p]) {
                    error = "conversation snapshot: invalid K/V payload size (branch " + std::to_string(r) + ", layer " +
                            std::to_string(i) + ", part " + std::to_string(p) + ": " + std::to_string(buf[p]->size()) +
                            " of " + std::to_string(l.bytes[p]) + ")";
                    return false;
                }
        }
    }
    return true;
}
} // namespace

size_t conversation_kv_range_bytes(const SessionState& ss, const ModelGeometry& g, const QsaState* draft, int64_t cells,
                                   std::string& error) {
    const size_t owned = conversation_detail::owned_qsa(ss);
    const size_t layers = owned + (draft != nullptr ? 1 : 0);
    const auto s = strata::kernels::qsa_real_shapes();
    if (layers == 0 || cells < 0) { error = "conversation snapshot: invalid K/V range"; return SIZE_MAX; }
    // the branch's first page is the one before's last and its last page may hold one cell: one of each spare
    const int64_t pages = cells / s.page_size + 2, rows = cells / s.idx_block + 2;
    size_t total = 0;
    for (size_t i = 0; i < layers; ++i) {
        RangeLayout l;
        if (!range_layout(range_layer(ss, draft, i), g, 0, s.page_size, i < owned, l, error)) return SIZE_MAX;
        for (size_t k = 0; k < l.unit_bytes.size(); ++k) {
            if (l.unit_bytes[k] == 0) continue;
            const size_t n = (size_t) (k < 4 ? pages : rows) * l.unit_bytes[k];
            if (n / l.unit_bytes[k] != (size_t) (k < 4 ? pages : rows) || !conversation_detail::add(total, n)) {
                error = "conversation snapshot: K/V range byte count overflow";
                return SIZE_MAX;
            }
        }
    }
    return total;
}

bool conversation_kv_range_save(ConversationKvRange& range, const SessionState& ss, const ModelGeometry& g,
                                const QsaState* draft, int64_t from, int64_t upto, std::string& error) {
    const size_t owned = conversation_detail::owned_qsa(ss);
    const size_t layers = owned + (draft != nullptr ? 1 : 0);
    const auto s = strata::kernels::qsa_real_shapes();
    if (layers == 0 || from < 0 || upto <= from) { error = "conversation snapshot: invalid K/V range"; return false; }
    ConversationKvRange out;   // built whole and moved at the end: a failure leaves no half branch
    out.cell_lo = (from / s.page_size) * s.page_size;
    out.cell_hi = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    out.row_lo = from / s.idx_block;
    out.row_hi = upto / s.idx_block;
    std::vector<RangeLayout> rl(layers);
    out.layers.resize(layers);
    for (size_t i = 0; i < layers; ++i) {
        const bool index = i < owned;
        // the layout takes the branch's true end: its pages round it up, its rows are the completed ones only
        if (!range_layout(range_layer(ss, draft, i), g, out.cell_lo, upto, index, rl[i], error)) return false;
        ConversationKv& k = out.layers[i];
        k.format = rl[i].format;
        k.cells = out.cell_hi - out.cell_lo;
        k.heads = rl[i].heads;
        k.head_dim = rl[i].head_dim;
        k.page_size = s.page_size;
        k.pooled_rows = index ? out.row_hi - out.row_lo : 0;
        k.idx_dim = rl[i].idx_dim;
        const auto buf = range_buffers(k);
        for (size_t p = 0; p < buf.size(); ++p) buf[p]->resize_for_overwrite(rl[i].bytes[p]);   // every byte is written below
    }
    cudaStream_t stream = nullptr;
    cudaError_t e = conversation_detail::private_stream(stream);
    if (e != cudaSuccess) { error = std::string("conversation snapshot range copy: ") + cudaGetErrorString(e); return false; }
    bool ok = true;
    for (size_t i = 0; ok && i < layers; ++i) {
        const bool index = i < owned;
        const auto src = pools(range_layer(ss, draft, i));
        const auto buf = range_buffers(out.layers[i]);
        for (size_t p = 0; ok && p < buf.size(); ++p) {
            const int64_t first = p < 4 ? rl[i].page0 : (index ? rl[i].row0 : 0);
            const uint8_t* in_pool = src[p] != nullptr
                ? static_cast<const uint8_t*>(src[p]) + (size_t) first * rl[i].unit_bytes[p] : nullptr;
            ok = buf[p]->visit(0, rl[i].bytes[p], [&](uint8_t* dst, size_t n, size_t at) {
                return range_put(dst, in_pool != nullptr ? in_pool + at : nullptr, n, error);
            });
        }
    }
    e = cudaStreamSynchronize(stream);   // after a failed queue too: nothing may still write into what is dropped
    if (!ok) return false;
    if (e != cudaSuccess) { error = std::string("conversation snapshot range copy: ") + cudaGetErrorString(e); return false; }
    // the last page's cells past `upto` were not written on this path: zeros on the host, the same on every path
    // (the request that mounts the branch writes them from `upto` on)
    if (out.cell_hi != upto) {
        const int64_t spare = out.cell_hi - upto, first = upto - out.cell_lo;
        for (size_t i = 0; i < layers; ++i)
            for (size_t p = 0; p < 4; ++p) {
                if (rl[i].bytes[p] == 0) continue;
                // a page is [kv_head][page_size][one cell of that head]: head_dim bytes, or the scale groups' two each
                const size_t per_cell = rl[i].unit_bytes[p] / (size_t) s.page_size / (size_t) rl[i].heads;
                const auto buf = range_buffers(out.layers[i]);
                for (int64_t h = 0; h < rl[i].heads; ++h) {
                    const size_t at = (((size_t) (first / s.page_size) * (size_t) rl[i].heads + (size_t) h) *
                                           (size_t) s.page_size + (size_t) (first % s.page_size)) * per_cell;
                    ok = buf[p]->visit(at, (size_t) spare * per_cell, [](uint8_t* dst, size_t n, size_t) {
                        std::memset(dst, 0, n);
                        return true;
                    });
                    if (!ok) { error = "conversation snapshot: invalid K/V range"; return false; }
                }
            }
    }
    range = std::move(out);
    return true;
}

ConversationRestore conversation_kv_path_restore(const std::vector<const ConversationKvRange*>& path,
                                                 const SessionState& ss, const ModelGeometry& g,
                                                 const QsaState* draft, int64_t from, int64_t upto, std::string& error) {
    const size_t owned = conversation_detail::owned_qsa(ss);
    const size_t layers = owned + (draft != nullptr ? 1 : 0);
    const auto s = strata::kernels::qsa_real_shapes();
    std::vector<std::vector<RangeLayout>> rl;   // the whole path is checked against the session before anything is written
    if (from < 0 || upto < 0 || !path_layouts(path, ss, g, draft, rl, error)) return ConversationRestore::invalid;
    // the common prefix covers the node (§6, first row): the cells hold every K/V the request goes on from, as they
    // were computed - nothing is moved, not even the page `from` is in (its cells below `from` are this prompt's own)
    if (from >= upto) return ConversationRestore::restored;
    cudaStream_t stream = nullptr;
    cudaError_t e = conversation_detail::private_stream(stream);
    if (e != cudaSuccess) {
        error = std::string("conversation snapshot range copy: ") + cudaGetErrorString(e);
        return ConversationRestore::transfer_failed;
    }
    bool ok = true;
    for (size_t r = 0; ok && r < path.size(); ++r) {   // the tree's root first: where branches overlap, a later one wins
        for (size_t i = 0; ok && i < layers; ++i) {
            const RangeLayout& l = rl[r][i];
            const auto dst = pools(range_layer(ss, draft, i));
            const auto buf = range_buffers(path[r]->layers[i]);
            for (size_t p = 0; ok && p < buf.size(); ++p) {
                const int64_t first0 = p < 4 ? l.page0 : l.row0, last = p < 4 ? l.page1 : l.row1;
                const int64_t at = std::max(first0, p < 4 ? from / s.page_size : from / s.idx_block);
                if (at >= last) continue;
                const size_t off = (size_t) (at - first0) * l.unit_bytes[p], n = (size_t) (last - at) * l.unit_bytes[p];
                uint8_t* in_pool = dst[p] != nullptr ? static_cast<uint8_t*>(dst[p]) + (size_t) at * l.unit_bytes[p] : nullptr;
                ok = buf[p]->visit(off, n, [&](const uint8_t* src, size_t cnt, size_t pos) {
                    return range_put(in_pool != nullptr ? in_pool + (pos - off) : nullptr, src, cnt, error);
                });
            }
        }
    }
    e = cudaStreamSynchronize(stream);
    if (!ok) return ConversationRestore::transfer_failed;
    if (e != cudaSuccess) {
        error = std::string("conversation snapshot range copy: ") + cudaGetErrorString(e);
        return ConversationRestore::transfer_failed;
    }
    // the draft ring and the streamed layers' slots still hold the outgoing path: from the host copies again
    for (size_t i = 0; i < layers; ++i) {
        const QsaState& st = range_layer(ss, draft, i);
        if (st.kv_mode != 0 && !refresh_residency(st, g, path.back()->cell_hi, error)) return ConversationRestore::transfer_failed;
    }
    return ConversationRestore::restored;
}

bool conversation_kv_path_verify(const std::vector<const ConversationKvRange*>& path, const SessionState& ss,
                                 const ModelGeometry& g, const QsaState* draft, int64_t from, int64_t upto,
                                 int64_t& cells, int64_t& rows, std::string& error) {
    cells = rows = 0;
    const size_t owned = conversation_detail::owned_qsa(ss);
    const size_t layers = owned + (draft != nullptr ? 1 : 0);
    const auto s = strata::kernels::qsa_real_shapes();
    std::vector<std::vector<RangeLayout>> rl;
    if (from < 0 || upto < 0 || !path_layouts(path, ss, g, draft, rl, error)) return false;
    if (from >= upto) return true;
    std::vector<uint8_t> buf;
    for (size_t i = 0; i < layers; ++i) {
        const auto dst = pools(range_layer(ss, draft, i));
        std::array<int64_t, 5> deeper;   // what the branches below already hold: a branch is read to there
        deeper.fill(std::numeric_limits<int64_t>::max());
        for (size_t r = path.size(); r-- > 0;) {   // the deepest first: where branches overlap it wrote last, so it is what the cells equal
            const RangeLayout& l = rl[r][i];
            const auto src = range_buffers(path[r]->layers[i]);
            for (size_t p = 0; p < src.size(); ++p) {
                const int64_t first0 = p < 4 ? l.page0 : l.row0, last = p < 4 ? l.page1 : l.row1;
                const int64_t at = std::max(first0, p < 4 ? from / s.page_size : from / s.idx_block);
                const int64_t end = std::min(last, deeper[p]);
                if (at >= end) continue;
                deeper[p] = at;
                if (dst[p] == nullptr) { error = "conversation snapshot: missing state buffer"; return false; }
                const size_t off = (size_t) (at - first0) * l.unit_bytes[p], n = (size_t) (end - at) * l.unit_bytes[p];
                const uint8_t* dev = static_cast<const uint8_t*>(dst[p]) + (size_t) at * l.unit_bytes[p];
                if (!src[p]->visit(off, n, [&](const uint8_t* host, size_t cnt, size_t pos) {
                        buf.resize(cnt);
                        if (!transfer(buf.data(), dev + (pos - off), cnt, error)) return false;
                        if (std::memcmp(buf.data(), host, cnt) == 0) return true;
                        size_t k = 0;
                        while (k < cnt && buf[k] == host[k]) ++k;
                        error = "conversation snapshot: the restored K/V bytes differ (branch " + std::to_string(r) + ", layer " +
                                std::to_string(i) + ", part " + std::to_string(p) + ": byte " + std::to_string(pos - off + k) +
                                " of the branch)";
                        return false;
                    })) return false;
                if (i == 0 && p == 0) cells += end - at;   // (of one layer: its cells, its pooled rows)
                if (i == 0 && p == 4) rows += end - at;
            }
        }
    }
    return true;
}

// ---- ckpt-tree v2: the images and the write-back ------------------------------------------------------------------

namespace {
constexpr size_t kWriterPiece = (size_t) 4 << 20;   // as STRATA_CKPT_ASYNC's: the DMA in 4 MiB pieces

// The pages (of parts 0..3) and the rows (of part 4) an image needs to hold [0, cells)
void mirror_extent(const ConversationKvLayout& l, int64_t cells, int64_t& pages, int64_t& rows) {
    pages = (cells + l.page_size - 1) / l.page_size;
    rows = cells / l.idx_block;
}
} // namespace

bool conversation_kv_layout(const SessionState& ss, const ModelGeometry& g, const QsaState* draft, ConversationKvLayout& l,
                            std::string& error) {
    const size_t owned = conversation_detail::owned_qsa(ss);
    const size_t layers = owned + (draft != nullptr ? 1 : 0);
    const auto s = strata::kernels::qsa_real_shapes();
    if (layers == 0 || g.n_head_kv <= 0 || s.page_size <= 0 || s.idx_block <= 0) {
        error = "conversation snapshot: invalid K/V layout";
        return false;
    }
    l = ConversationKvLayout{};
    l.page_size = s.page_size;
    l.idx_block = s.idx_block;
    l.heads = g.n_head_kv;
    l.unit.assign(layers, std::array<size_t, 5>{});
    for (size_t i = 0; i < layers; ++i) {
        const QsaState& st = range_layer(ss, draft, i);
        if (st.kv_mode != 0) {   // a streamed layer's K/V is the host copy's; the device holds pages of it only
            error = "conversation snapshot: a session whose K/V is streamed from the host has no images";
            return false;
        }
        RangeLayout r;
        if (!range_layout(st, g, 0, s.page_size, i < owned, r, error)) return false;
        for (size_t p = 0; p < 5; ++p) l.unit[i][p] = r.unit_bytes[p];
    }
    return true;
}

size_t conversation_kv_mirror_bytes(const ConversationKvLayout& l, int64_t cells) {
    int64_t pages = 0, rows = 0;
    mirror_extent(l, cells, pages, rows);
    size_t total = 0;
    for (const auto& u : l.unit)
        for (size_t p = 0; p < 5; ++p)
            if (u[p] != 0) total += (size_t) (p < 4 ? pages : rows) * u[p];
    return total;
}

bool conversation_kv_mirror_alloc(const ConversationKvLayout& l, int64_t cells, size_t keep_free_bytes,
                                  ConversationKvMirror& m, std::string& error) {
    conversation_kv_mirror_free(m);
    int64_t pages = 0, rows = 0;
    mirror_extent(l, cells, pages, rows);
    ConversationKvMirror n;
    n.pages = pages;
    n.rows = rows;
    n.buf.assign(l.unit.size(), std::array<void*, 5>{});
    size_t total = 0;
    for (size_t i = 0; i < l.unit.size(); ++i)
        for (size_t p = 0; p < 5; ++p) {
            if (l.unit[i][p] == 0) continue;
            const size_t bytes = (size_t) (p < 4 ? pages : rows) * l.unit[i][p];
            size_t fr = 0, tot = 0;
            // the rule of the checkpoint's VRAM slots (STRATA_CKPT_VRAM_SLOTS): a buffer is taken only while the card
            // keeps what the engine's own work needs free
            if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < bytes + keep_free_bytes) {
                error = "the card has not " + std::to_string(bytes >> 20) + " MiB more to give";
                conversation_kv_mirror_free(n);
                return false;
            }
            if (cudaMalloc(&n.buf[i][p], bytes) != cudaSuccess) {
                error = std::string("conversation snapshot: an image's buffer: ") + cudaGetErrorString(cudaGetLastError());
                conversation_kv_mirror_free(n);
                return false;
            }
            total += bytes;
        }
    n.bytes = total;
    m = std::move(n);
    return true;
}

void conversation_kv_mirror_free(ConversationKvMirror& m) {
    for (auto& layer : m.buf)
        for (void*& p : layer)
            if (p != nullptr) { (void) cudaFree(p); p = nullptr; }
    m.buf.clear();
    m.pages = m.rows = 0;
    m.bytes = 0;
    (void) cudaGetLastError();
}

namespace {
// One copy between the session's pools and an image; `to_mirror`: into the image.  Both directions on the private copy
// stream, the caller waits for it once.
bool mirror_copy(const SessionState& ss, const ModelGeometry& g, const QsaState* draft, const ConversationKvLayout& l,
                 const ConversationKvMirror& m, int64_t from, int64_t upto, bool to_mirror, std::string& error) {
    const size_t owned = conversation_detail::owned_qsa(ss);
    const size_t layers = l.unit.size();
    const int64_t page = l.page_size, block = l.idx_block;
    (void) g;   // (the layout was taken from it once; the pools are the session's)
    if (layers == 0 || layers != owned + (draft != nullptr ? 1 : 0) || from < 0 || upto < from || page <= 0 || block <= 0 ||
        l.heads <= 0) {
        error = "conversation snapshot: invalid K/V image copy";
        return false;
    }
    const int64_t p0 = from / page, p1 = (upto + page - 1) / page, r0 = from / block, r1 = upto / block;
    const int64_t spare = p1 * page - upto;   // the cells of the last page past `upto`
    for (size_t i = 0; i < layers; ++i) {
        if (upto > range_layer(ss, draft, i).max_cells) {
            error = "conversation snapshot: the session holds no cells at " + std::to_string(upto);
            return false;
        }
        for (size_t p = 0; p < 5; ++p) {
            if (l.unit[i][p] == 0) continue;
            if (m.buf.size() != layers || m.buf[i][p] == nullptr || (p < 4 ? p1 > m.pages : r1 > m.rows)) {
                error = "conversation snapshot: the image does not hold cells [" + std::to_string(from) + ", " +
                        std::to_string(upto) + ")";
                return false;
            }
        }
    }
    cudaStream_t stream = nullptr;
    cudaError_t e = conversation_detail::private_stream(stream);
    if (e != cudaSuccess) { error = std::string("conversation snapshot image copy: ") + cudaGetErrorString(e); return false; }
    bool ok = true;
    auto put = [&](void* dst, const void* src, size_t n) {
        if (n == 0) return true;
        const cudaError_t e = conversation_detail::copy_nonblocking(dst, src, n, true);
        if (e == cudaSuccess) return true;
        error = std::string("conversation snapshot image copy: ") + cudaGetErrorString(e);
        return false;
    };
    auto zero = [&](void* dst, size_t n) {
        const cudaError_t e = cudaMemsetAsync(dst, 0, n, stream);
        if (e == cudaSuccess) return true;
        error = std::string("conversation snapshot image copy: ") + cudaGetErrorString(e);
        return false;
    };
    for (size_t i = 0; ok && i < layers; ++i) {
        const auto pool = pools(range_layer(ss, draft, i));
        for (size_t p = 0; ok && p < 5; ++p) {
            const size_t unit = l.unit[i][p];
            if (unit == 0) continue;
            uint8_t* mp = static_cast<uint8_t*>(m.buf[i][p]);
            uint8_t* sp = static_cast<uint8_t*>(pool[p]);
            if (sp == nullptr) { error = "conversation snapshot: missing state buffer"; return false; }
            const int64_t first = p < 4 ? p0 : r0, last = p < 4 ? p1 : r1;
            if (last <= first) continue;
            if (p == 4 || spare == 0 || to_mirror) {   // whole pages (rows): one span each
                uint8_t* md = mp + (size_t) first * unit;
                uint8_t* sd = sp + (size_t) first * unit;
                ok = to_mirror ? put(md, sd, (size_t) (last - first) * unit) : put(sd, md, (size_t) (last - first) * unit);
                continue;
            }
            // out of the image the last page is short: the image holds the path's cells, and the session's page goes on
            // past them with zeros, as it does behind a branch from the host tree
            if (last - 1 > first)
                ok = put(sp + (size_t) first * unit, mp + (size_t) first * unit, (size_t) (last - 1 - first) * unit);
            const int64_t valid = upto - (last - 1) * page;   // > 0: `upto` ends in this page
            const size_t per_cell = unit / (size_t) page / (size_t) l.heads;
            for (int64_t h = 0; ok && h < l.heads; ++h) {
                // a page is [kv_head][page_size][one cell of that head]
                const size_t at = (((size_t) (last - 1) * (size_t) l.heads + (size_t) h) * (size_t) page) * per_cell;
                uint8_t* sd = sp + at;
                uint8_t* md = mp + at;
                ok = put(sd, md, (size_t) valid * per_cell) && zero(sd + (size_t) valid * per_cell, (size_t) spare * per_cell);
            }
        }
    }
    e = cudaStreamSynchronize(stream);   // after a failed queue too: nothing may still run
    if (!ok) return false;
    if (e != cudaSuccess) { error = std::string("conversation snapshot image copy: ") + cudaGetErrorString(e); return false; }
    return true;
}
} // namespace

bool conversation_kv_mirror_put(const SessionState& ss, const ModelGeometry& g, const QsaState* draft,
                                const ConversationKvLayout& layout, const ConversationKvMirror& mirror,
                                int64_t from, int64_t upto, std::string& error) {
    return mirror_copy(ss, g, draft, layout, mirror, from, upto, true, error);
}

bool conversation_kv_mirror_get(const SessionState& ss, const ModelGeometry& g, const QsaState* draft,
                                const ConversationKvLayout& layout, const ConversationKvMirror& mirror,
                                int64_t from, int64_t upto, std::string& error) {
    if (from >= upto) return true;   // the session's cells already hold them all
    return mirror_copy(ss, g, draft, layout, mirror, from, upto, false, error);
}

bool ConversationKvWriter::healthy(std::string& why) const {
    std::lock_guard<std::mutex> lk(mu_);
    why = error_;
    return error_.empty();
}

bool ConversationKvWriter::pending() const {
    std::lock_guard<std::mutex> lk(mu_);
    return !queue_.empty() || !staged_.empty();
}

ConversationKvWriter::Figures ConversationKvWriter::figures() const {
    std::lock_guard<std::mutex> lk(mu_);
    return figures_;
}

bool ConversationKvWriter::stage(ConversationKvRange& range, const SessionState& ss, const ModelGeometry& g,
                                 const QsaState* draft, const ConversationKvLayout& l, const ConversationKvMirror& m,
                                 int64_t from, int64_t upto, std::string& error) {
    const size_t owned = conversation_detail::owned_qsa(ss);
    const size_t layers = owned + (draft != nullptr ? 1 : 0);
    const auto s = strata::kernels::qsa_real_shapes();
    if (layers == 0 || layers != l.unit.size() || m.buf.size() != layers || from < 0 || upto <= from ||
        l.page_size != s.page_size || l.idx_block != s.idx_block) {
        error = "conversation snapshot: invalid K/V range";
        return false;
    }
    std::string why;
    if (!healthy(why)) { error = why; return false; }   // (a write failed before: nothing more goes by this way)
    ConversationKvRange out;   // built whole and moved at the end: a failure leaves no half branch (as the save's)
    out.cell_lo = (from / s.page_size) * s.page_size;
    out.cell_hi = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    out.row_lo = from / s.idx_block;
    out.row_hi = upto / s.idx_block;
    std::vector<RangeLayout> rl(layers);
    out.layers.resize(layers);
    Job job;
    job.range = &range;
    const int64_t spare = out.cell_hi - upto;
    const auto fail = [&](const std::string& e) { error = e; return false; };
    for (size_t i = 0; i < layers; ++i) {
        const bool index = i < owned;
        // the layout takes the branch's true end: its pages round it up, its rows are the completed ones only
        if (!range_layout(range_layer(ss, draft, i), g, out.cell_lo, upto, index, rl[i], error)) return false;
        ConversationKv& k = out.layers[i];
        k.format = rl[i].format;
        k.cells = out.cell_hi - out.cell_lo;
        k.heads = rl[i].heads;
        k.head_dim = rl[i].head_dim;
        k.page_size = s.page_size;
        k.pooled_rows = index ? out.row_hi - out.row_lo : 0;
        k.idx_dim = rl[i].idx_dim;
        const auto buf = range_buffers(k);
        for (size_t p = 0; p < buf.size(); ++p) {
            const size_t bytes = rl[i].bytes[p], unit = rl[i].unit_bytes[p];
            const uint8_t* mp = m.buf[i][p] != nullptr ? static_cast<const uint8_t*>(m.buf[i][p]) : nullptr;
            if (bytes == 0) continue;
            if (mp == nullptr || (p < 4 ? rl[i].page1 > m.pages : rl[i].row1 > m.rows))
                return fail("conversation snapshot: the image does not hold cells [" + std::to_string(from) + ", " +
                            std::to_string(upto) + ")");
            buf[p]->resize_for_overwrite(bytes);   // every byte is written below, by the thread - or was, by the zeros
            // the buffer's bytes [off, off + n) are the image's, `mirror` bytes in (the image's page 0 is cell 0)
            auto spans = [&](size_t off, size_t n, size_t mirror) {
                return buf[p]->visit(off, n, [&](uint8_t* host, size_t cnt, size_t pos) {
                    job.spans.push_back({host, mp + mirror + (pos - off), cnt});
                    return true;
                });
            };
            if (p == 4 || spare == 0) {
                const int64_t first = p < 4 ? rl[i].page0 : rl[i].row0;
                if (!spans(0, bytes, (size_t) first * unit)) return fail("conversation snapshot: invalid K/V range");
                job.bytes += bytes;
                continue;
            }
            // the last page's cells past `upto` are zeros on the host (the image holds the session's raw bytes there:
            // what a request computed after the capture, or nothing): they are written here and never copied over
            const int64_t last = rl[i].page1 - 1, valid = upto - last * s.page_size;
            const size_t per_cell = unit / (size_t) s.page_size / (size_t) rl[i].heads;
            if (last > rl[i].page0) {
                if (!spans(0, (size_t) (last - rl[i].page0) * unit, (size_t) rl[i].page0 * unit))
                    return fail("conversation snapshot: invalid K/V range");
                job.bytes += (size_t) (last - rl[i].page0) * unit;
            }
            for (int64_t h = 0; h < rl[i].heads; ++h) {
                const size_t in_page = ((size_t) h * (size_t) s.page_size) * per_cell;
                const size_t host = ((size_t) (last - rl[i].page0) * (size_t) rl[i].heads) * (size_t) s.page_size * per_cell + in_page;
                const size_t image = ((size_t) last * (size_t) rl[i].heads) * (size_t) s.page_size * per_cell + in_page;
                if (valid > 0) {
                    if (!spans(host, (size_t) valid * per_cell, image)) return fail("conversation snapshot: invalid K/V range");
                    job.bytes += (size_t) valid * per_cell;
                }
                // a page is [kv_head][page_size][one cell of that head]: the spare cells of head h are one span
                if (!buf[p]->visit(host + (size_t) valid * per_cell, (size_t) spare * per_cell,
                                   [](uint8_t* dst, size_t n, size_t) { std::memset(dst, 0, n); return true; }))
                    return fail("conversation snapshot: invalid K/V range");
            }
        }
    }
    if (!start(error)) return false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_back(std::move(job));
        staged_.insert(&range);
        ++figures_.staged;
    }
    wake_.notify_one();
    range = std::move(out);
    return true;
}

bool ConversationKvWriter::start(std::string& error) {
    std::lock_guard<std::mutex> lk(mu_);
    if (th_.joinable()) return true;
    (void) cudaGetDevice(&dev_);
    cudaStream_t stream = nullptr;
    uint8_t* a = nullptr;
    uint8_t* b = nullptr;
    cudaError_t e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaMallocHost(&a, kWriterPiece);
    if (e == cudaSuccess) e = cudaMallocHost(&b, kWriterPiece);
    if (e != cudaSuccess) {
        if (a) (void) cudaFreeHost(a);
        if (b) (void) cudaFreeHost(b);
        if (stream) (void) cudaStreamDestroy(stream);
        (void) cudaGetLastError();
        error = std::string("conversation snapshot: the write-back's buffers: ") + cudaGetErrorString(e);
        return false;
    }
    stream_ = stream;
    piece_[0] = a;
    piece_[1] = b;
    th_ = std::thread([this] { loop(); });   // (it waits for mu_ before it reads anything: the lock is held here)
    return true;
}

void ConversationKvWriter::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!th_.joinable()) return;
    }
    flush();   // what was staged lands (nothing that holds a range may outlive the thread's write into it)
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    wake_.notify_all();
    th_.join();
    (void) cudaStreamSynchronize(stream_);
    (void) cudaStreamDestroy(stream_);
    (void) cudaFreeHost(piece_[0]);
    (void) cudaFreeHost(piece_[1]);
    stream_ = nullptr;
    piece_[0] = piece_[1] = nullptr;
    (void) cudaGetLastError();
}

void ConversationKvWriter::flush() {
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lk(mu_);
    done_.wait(lk, [&] { return queue_.empty() && staged_.empty(); });
    figures_.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++figures_.waits;
}

void ConversationKvWriter::loop() {
    conversation_detail::background_thread_placement();
    (void) cudaSetDevice(dev_);
    cudaEvent_t done[2] = {nullptr, nullptr};
    cudaError_t e = cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming | cudaEventBlockingSync);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming | cudaEventBlockingSync);
    struct Held { uint8_t* dst; size_t n; };
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            wake_.wait(lk, [&] { return quit_ || !queue_.empty(); });
            if (queue_.empty()) break;
            job = std::move(queue_.front());
            queue_.pop_front();
        }
        const auto t0 = std::chrono::steady_clock::now();
        // two pinned pieces in turn: the next piece's DMA runs while this one is copied into its segment
        Held held[2] = {{nullptr, 0}, {nullptr, 0}};
        int b = 0;
        auto land = [&](int k) {
            if (held[k].dst == nullptr || e != cudaSuccess) return;
            e = cudaEventSynchronize(done[k]);
            if (e == cudaSuccess) std::memcpy(held[k].dst, piece_[k], held[k].n);
            held[k] = {nullptr, 0};
        };
        for (const Span& sp : job.spans) {
            for (size_t o = 0; e == cudaSuccess && o < sp.n; o += kWriterPiece) {
                // the window (the design's §18.9: idle, a prompt read, then the decode): a piece beside a decoding step
                // costs it a few percent, so the thread breathes between pieces there
                const char* where = strata::core::progress().where.load(std::memory_order_relaxed);
                if (strata::core::progress().busy.load(std::memory_order_relaxed) &&
                    (where == nullptr || std::strncmp(where, "reading the prompt", 18) != 0))
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                const size_t n = std::min(kWriterPiece, sp.n - o);
                land(b);
                if (e == cudaSuccess) e = cudaMemcpyAsync(piece_[b], sp.src + o, n, cudaMemcpyDeviceToHost, stream_);
                if (e == cudaSuccess) e = cudaEventRecord(done[b], stream_);
                if (e == cudaSuccess) held[b] = {sp.dst + o, n};
                b ^= 1;
            }
        }
        land(b);
        land(b ^ 1);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (e != cudaSuccess) {
                if (error_.empty())
                    error_ = "a branch's write-back failed (" + std::string(cudaGetErrorString(e)) + ")";
            } else {
                ++figures_.ranges;
                figures_.bytes += job.bytes;
            }
            figures_.copy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            staged_.erase(job.range);
        }
        done_.notify_all();
    }
    for (cudaEvent_t d : done)
        if (d != nullptr) (void) cudaEventDestroy(d);
}

} // namespace strata::core
