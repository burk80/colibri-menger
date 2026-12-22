/* B1.4 unit proof: pilot context ceiling, KV pricing from the
 * geometry (Qwen30 = 192 KiB/token), meminfo parsing, the budget
 * decision against MemAvailable minus an explicit reserve, thread
 * clamping (env may only lower), and fallible pool start (spawn
 * failure degrades, never aborts).
 *
 * Build/run:
 *   cc -O1 -Wall -Wextra -Werror -fsanitize=address,undefined \
 *      -fno-sanitize-recover=all c/tests/test_menger_budget.c \
 *      -o /tmp/test_menger_budget && /tmp/test_menger_budget
 */
#include <stdio.h>
#include <string.h>

#include "../menger_budget.h"

static int fails = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL %s\n", msg); fails++; } \
    else printf("ok %s\n", msg); \
} while (0)

/* spawn stub: succeeds for the first `ok_until` indices, then fails */
typedef struct { int ok_until; int calls; } SpawnStub;
static int stub_spawn(int index, void *ctx) {
    SpawnStub *s = (SpawnStub *)ctx;
    s->calls++;
    return index < s->ok_until ? 0 : 11;   /* EAGAIN-shaped */
}

int main(void) {
    /* context ceiling: 1024 fits, 1025 refused, negatives refused */
    CHECK(menger_context_ok(0), "context 0 ok");
    CHECK(menger_context_ok(1024), "context 1024 ok");
    CHECK(!menger_context_ok(1025), "context 1025 refused");
    CHECK(!menger_context_ok(-1), "context -1 refused");
    CHECK(!menger_context_ok(262144), "context 262144 refused");

    /* KV pricing from geometry: Qwen3-30B-A3B is 48 full-attention
     * layers, 4 KV heads, head_dim 128, float32 KV in Menger mode:
     * 48 * 4 * (128+128) * 4 = 196608 bytes = 192 KiB/token. */
    uint64_t per = menger_kv_bytes_per_token(48, 4, 128, 128, 4);
    CHECK(per == 196608, "Qwen30 KV is 192 KiB/token");
    CHECK(per == 192ull * 1024, "Qwen30 KV is 192 KiB/token (KiB)");
    CHECK(menger_kv_bytes(per, 1024) == 192ull << 20,
          "1024-token Qwen30 KV is 192 MiB");
    /* the synthetic engine fixture: 48 layers, 1 KV head, dim 128 */
    CHECK(menger_kv_bytes_per_token(48, 1, 128, 128, 4) == 49152,
          "synthetic fixture KV is 48 KiB/token");
    /* float16 would halve it: Menger refuses that mode at open,
     * the pricing itself stays honest about the element size */
    CHECK(menger_kv_bytes_per_token(48, 4, 128, 128, 2) == 98304,
          "f16 pricing is half (refused in Menger mode)");
    CHECK(menger_kv_bytes_per_token(0, 4, 128, 128, 4) == 0,
          "zero layers do not price");
    CHECK(menger_kv_bytes_per_token(48, 0, 128, 128, 4) == 0,
          "zero kv heads do not price");
    CHECK(menger_kv_bytes_per_token(48, 4, 0, 128, 4) == 0,
          "zero k dim does not price");
    CHECK(menger_kv_bytes_per_token(10000000, 10000000, 10000000,
                                    10000000, 4) == 0,
          "overflowing geometry does not price");
    CHECK(menger_kv_bytes(per, 0) == 0, "zero tokens do not price");
    CHECK(menger_kv_bytes(per, -5) == 0, "negative tokens refused");
    CHECK(menger_kv_bytes(UINT64_MAX / 2, 4) == 0,
          "overflowing byte total refused");

    /* meminfo parsing */
    uint64_t avail = 0;
    const char *meminfo =
        "MemTotal:       32768000 kB\n"
        "MemFree:         1024000 kB\n"
        "MemAvailable:   16384000 kB\n"
        "Buffers:          512000 kB\n";
    CHECK(menger_meminfo_available(meminfo, &avail) == 0 &&
          avail == 16384000ull * 1024, "MemAvailable parsed");
    CHECK(menger_meminfo_available("MemTotal: 1 kB\n", &avail) != 0,
          "missing MemAvailable refused");
    CHECK(menger_meminfo_available("MemAvailable: lots kB\n",
                                   &avail) != 0,
          "malformed MemAvailable refused");
    CHECK(menger_meminfo_available("MemAvailable: 1024\n",
                                   &avail) != 0,
          "unitless MemAvailable refused");
    CHECK(menger_meminfo_available("", &avail) != 0,
          "empty meminfo refused");
    CHECK(menger_meminfo_available(NULL, &avail) != 0,
          "NULL meminfo refused");
    /* a lookalike field must not answer for MemAvailable */
    CHECK(menger_meminfo_available("MemAvailableX: 999 kB\n"
                                   "MemAvailable: 2048 kB\n",
                                   &avail) == 0 && avail == 2048ull * 1024,
          "lookalike field skipped");

    /* strict unsigned parsing for env reservations */
    uint64_t v = 0;
    CHECK(menger_parse_u64("1024", &v) == 0 && v == 1024,
          "u64 parses");
    CHECK(menger_parse_u64("0", &v) == 0 && v == 0, "u64 zero parses");
    CHECK(menger_parse_u64("", &v) != 0, "u64 empty refused");
    CHECK(menger_parse_u64("-1", &v) != 0, "u64 sign refused");
    CHECK(menger_parse_u64("12x", &v) != 0, "u64 suffix refused");
    CHECK(menger_parse_u64(" 12", &v) != 0, "u64 space refused");
    CHECK(menger_parse_u64("99999999999999999999999", &v) != 0,
          "u64 overflow refused");

    /* budget decision: MemAvailable minus explicit reserve, with
     * what is already reserved counted (several conversations
     * cannot each pass a check the sum would fail) */
    const uint64_t gib = 1ull << 30;
    CHECK(menger_budget_fits(192ull << 20, 0, 16 * gib, 512ull << 20),
          "192 MiB KV fits 16 GiB minus 512 MiB reserve");
    CHECK(!menger_budget_fits(192ull << 20, 0, 512ull << 20,
                              512ull << 20),
          "reserve consuming MemAvailable refuses");
    CHECK(!menger_budget_fits(1, 0, 100, 100),
          "avail == reserve refuses even 1 byte");
    CHECK(menger_budget_fits(100, 0, 1000, 900),
          "exact fit at the budget edge");
    CHECK(!menger_budget_fits(101, 0, 1000, 900),
          "one byte past the budget refuses");
    CHECK(!menger_budget_fits(60, 60, 1000, 900),
          "already-reserved counts against the budget");
    CHECK(menger_budget_fits(40, 60, 1000, 900),
          "remainder fits beside the reservation");
    CHECK(!menger_budget_fits(0, 200, 1000, 900),
          "over-reserved state never fits");

    /* default reserve scales: floor on a small box, /16 on a big */
    CHECK(menger_default_reserve(256ull << 20) == (16ull << 20),
          "default reserve floors at 16 MiB");
    CHECK(menger_default_reserve(16 * gib) == gib,
          "default reserve is MemAvailable/16 on a big box");
    CHECK(menger_default_reserve(0) == (16ull << 20),
          "default reserve floor at zero available");

    /* thread clamping: 1..available, env cap only lowers */
    CHECK(menger_thread_count(20, 20, 0) == 20, "threads = available");
    CHECK(menger_thread_count(6144, 20, 0) == 20,
          "request above available clamps down");
    CHECK(menger_thread_count(20, 20, 4) == 4,
          "env cap lowers the pool");
    CHECK(menger_thread_count(2, 20, 4) == 2,
          "small request stands under the cap");
    CHECK(menger_thread_count(0, 20, 0) == 1, "zero request floors at 1");
    CHECK(menger_thread_count(-3, 20, 0) == 1,
          "negative request floors at 1");
    CHECK(menger_thread_count(8, 0, 0) == 1,
          "unknown availability floors at 1");
    CHECK(menger_thread_count(8, 1, 0) == 1, "single core, single thread");

    /* fallible pool start: degradation, never abort */
    SpawnStub all_ok = { 100, 0 };
    CHECK(menger_pool_start(8, stub_spawn, &all_ok) == 8 &&
          all_ok.calls == 8, "pool starts whole");
    SpawnStub none = { 0, 0 };
    CHECK(menger_pool_start(8, stub_spawn, &none) == 0 &&
          none.calls == 1, "first spawn failure stops the pool cleanly");
    SpawnStub some = { 3, 0 };
    CHECK(menger_pool_start(8, stub_spawn, &some) == 3 &&
          some.calls == 4, "partial pool degrades to what started");
    CHECK(menger_pool_start(0, stub_spawn, &all_ok) == 0,
          "empty pool starts empty");
    CHECK(menger_pool_start(8, NULL, NULL) == 0,
          "missing creator starts nothing");

    /* strict meminfo: duplicates, trailing junk, zero refused */
    CHECK(menger_meminfo_available("MemAvailable: 2048 kB\n"
                                   "MemAvailable: 4096 kB\n",
                                   &avail) != 0,
          "duplicate MemAvailable refused");
    CHECK(menger_meminfo_available("MemAvailable: 2048 kB junk\n",
                                   &avail) != 0,
          "trailing junk after kB refused");
    CHECK(menger_meminfo_available("MemAvailable: 2048 kBX\n",
                                   &avail) != 0,
          "unit lookalike refused");
    CHECK(menger_meminfo_available("MemAvailable: 0 kB\n",
                                   &avail) != 0,
          "zero MemAvailable refused");
    CHECK(menger_meminfo_available("MemAvailable: -2048 kB\n",
                                   &avail) != 0,
          "negative MemAvailable refused");
    CHECK(menger_meminfo_available("MemAvailable: 2048 kB",
                                   &avail) == 0 &&
          avail == 2048ull * 1024, "no trailing newline still parses");
    CHECK(menger_meminfo_available("MemAvailable:\t2048 kB \r\n",
                                   &avail) == 0,
          "tab/CR shape parses");

    /* checked arithmetic */
    uint64_t sum = 0;
    CHECK(menger_checked_add(40, 2, &sum) == 0 && sum == 42,
          "checked add");
    CHECK(menger_checked_add(UINT64_MAX, 1, &sum) != 0,
          "checked add overflow refused");
    CHECK(menger_checked_mul(6, 7, &sum) == 0 && sum == 42,
          "checked mul");
    CHECK(menger_checked_mul(UINT64_MAX / 2 + 1, 2, &sum) != 0,
          "checked mul overflow refused");

    /* exact score stride + scratch pricing (attn_sc_grp) */
    CHECK(menger_sc_stride(1024) == 1040,
          "stride at the ceiling is 1040, not 1024");
    CHECK(menger_sc_stride(1008) == 1008, "stride 1008 stands");
    CHECK(menger_sc_stride(1009) == 1024 + 16,
          "stride landing on 1024 pads further");
    CHECK(menger_sc_stride(1) == 16, "stride floors at 16");
    CHECK(menger_sc_stride(0) == 0, "stride of nothing refused");
    /* Qwen30 shape: 20 threads, gq 8, 1024 rows:
     * plain 20*1024*4 + grouped 20*8*1040*4 */
    CHECK(menger_scratch_bytes(20, 8, 1024) ==
          20ull * 1024 * 4 + 20ull * 8 * 1040 * 4,
          "scratch priced at the exact stride");
    CHECK(menger_scratch_bytes(0, 8, 1024) == 0,
          "scratch with no threads refused");
    CHECK(menger_scratch_bytes(20, 8, 0) == 0,
          "scratch with no rows refused");

    /* epoch reprice: stale peek cannot stand, held epoch stands */
    CHECK(menger_budget_reprice(0, 1), "peek with nothing reserved reprices");
    CHECK(menger_budget_reprice(0, 0), "unpriced epoch prices");
    CHECK(!menger_budget_reprice(100, 1), "held epoch stands");

    /* release fail-closed */
    uint64_t left = 999;
    CHECK(menger_budget_release(100, 40, &left) == 0 && left == 60,
          "partial release");
    CHECK(menger_budget_release(100, 100, &left) == 0 && left == 0,
          "exact release empties");
    left = 999;
    CHECK(menger_budget_release(100, 101, &left) != 0 && left == 999,
          "over-release keeps the reservation");

    /* expert room inside the same MemAvailable as KV */
    CHECK(menger_expert_room(16 * gib, gib, 192ull << 20, 0, 0) ==
          16 * gib - gib - (192ull << 20),
          "expert room leaves KV + reserve");
    CHECK(menger_expert_room(16 * gib, gib, 15 * gib, 0, 0) == 0,
          "KV eating the budget leaves no expert room");
    CHECK(menger_expert_room(16 * gib, gib, 192ull << 20,
                             64 * gib, 2 * gib) ==
          16 * gib - gib - (192ull << 20),
          "RAM_GB above the box does not widen expert room");
    CHECK(menger_expert_room(16 * gib, gib, 192ull << 20,
                             4 * gib, 2 * gib) ==
          2 * gib - (192ull << 20),
          "RAM_GB below the box lowers expert room");
    CHECK(menger_expert_room(16 * gib, gib, 192ull << 20,
                             2 * gib, 2 * gib) == 0,
          "RAM_GB at resident leaves no expert room");

    if (fails) printf("%d FAILURES\n", fails);
    else printf("all menger_budget tests passed\n");
    return fails ? 1 : 0;
}
