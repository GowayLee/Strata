// mtp_draft_head_row_cap / mtp_draft_head_bind_row_bytes (include/strata/core/mtp_head_rule.hpp): the draft head subset's row bytes (#5841).  No GPU.
#include <cstdio>

#include "strata/core/mtp_head_rule.hpp"

using strata::core::mtp_draft_head_row_cap;
using strata::core::mtp_draft_head_bind_row_bytes;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    const int64_t n = 2560;
    const int64_t iq4_xs = n / 256 * 136;   // 1360
    const int64_t q4_0 = n / 32 * 18;       // 1440
    const int64_t q6_k = n / 256 * 210;     // 2100
    const int64_t q8_0 = n / 32 * 34;       // 2720
    CHECK(iq4_xs == 1360 && q4_0 == 1440);
    // #5841: an IQ4_XS head rewritten as Q4_0 needs the Q4_0 row: 106,299 rows x 80 bytes = 8.1 MiB more than the head's own
    CHECK(mtp_draft_head_row_cap(iq4_xs, n, true) == q4_0);
    CHECK(106299 * (mtp_draft_head_row_cap(iq4_xs, n, true) - iq4_xs) == 106299 * 80);
    // --mtp-q4 off: the head's own row, as before
    CHECK(mtp_draft_head_row_cap(iq4_xs, n, false) == iq4_xs);
    // formats at least as wide as Q4_0: unchanged
    CHECK(mtp_draft_head_row_cap(q6_k, n, true) == q6_k);
    CHECK(mtp_draft_head_row_cap(q8_0, n, true) == q8_0);
    CHECK(mtp_draft_head_row_cap(q4_0, n, true) == q4_0);
    // an n_embd that is no multiple of 32 has no Q4_0 row: the head's own
    CHECK(mtp_draft_head_row_cap(iq4_xs, 2564, true) == iq4_xs);
    // bind_bytes: the buffer bind allocates (the cap), and under --mtp-q4 with the head's row the wider one the Q4_0 buffer
    // make_q4_head writes beside it - a Q8_0 head at n_embd 2048 (2,176 a row against Q4_0's 1,152) binds both, then keeps the Q4_0 one
    const int64_t q8_0_2048 = 2048 / 32 * 34, q4_0_2048 = 2048 / 32 * 18;   // 2,176 and 1,152: the Qwen4 UD-Q6_K_XL head's row and the Q4_0 row
    CHECK(q8_0_2048 == 2176 && q4_0_2048 == 1152);
    CHECK(mtp_draft_head_bind_row_bytes(q8_0_2048, 2048, true) == q8_0_2048 + q4_0_2048);
    CHECK(mtp_draft_head_bind_row_bytes(q8_0_2048, 2048, false) == q8_0_2048);
    // a head no wider than the Q4_0 row rewrites in place: the buffer alone, and so without --mtp-q4
    CHECK(mtp_draft_head_bind_row_bytes(iq4_xs, n, true) == q4_0);
    CHECK(mtp_draft_head_bind_row_bytes(q4_0, n, true) == q4_0);
    CHECK(mtp_draft_head_bind_row_bytes(q6_k, n, false) == q6_k);
    CHECK(mtp_draft_head_bind_row_bytes(iq4_xs, 2564, true) == iq4_xs);
    if (failed) { std::fprintf(stderr, "mtp_head_rule_test: %d failed\n", failed); return 1; }
    std::printf("mtp_head_rule_test: ok\n");
    return 0;
}
