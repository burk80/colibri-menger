/* menger_budget.h -- B1.4 pilot resource budget, pure logic.
 *
 * The first Menger pilot is deliberately small and explicit:
 *   - context at most MENGER_CTX_MAX tokens on every path (prefill,
 *     decode, serve, segment; edge refuses a Menger dir outright);
 *     1025 is refused cleanly, never silently truncated or clamped;
 *   - the KV cache is priced from the geometry before it is
 *     allocated: attn_layers * kv_heads * (k_head_dim + v_head_dim)
 *     * element bytes per token. Qwen3-30B-A3B (48 full-attention
 *     layers, 4 KV heads, head_dim 128, float32 KV in Menger mode)
 *     is 48*4*256*4 = 196608 bytes = 192 KiB per token, so the whole
 *     1024-token context is 192 MiB of KV. The allocation must fit
 *     MemAvailable minus an explicit reserve, or it is refused
 *     before a byte is allocated (never an OOM kill mid-forward);
 *   - thread pools are sized 1..available_parallelism; an env value
 *     may only lower a pool (reserve cores for the host/Hermes),
 *     never widen it past what the machine gives this process, and
 *     a failed thread spawn degrades the pool, never panics.
 *
 * Everything here is a pure function of its arguments (the caller in
 * qwen36.c owns the env, the meminfo file and the cumulative
 * reservation counter), so tests/test_menger_budget.c can pin the
 * arithmetic, the parsers and the spawn-failure path without a
 * model. Apache-2.0, as the rest of the tree.
 */
#ifndef MENGER_BUDGET_H
#define MENGER_BUDGET_H

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* The pilot context ceiling. Q36_MAXT may lower it, never raise it. */
#define MENGER_CTX_MAX 1024

/* Default explicit reserve kept out of the KV budget: room for the
 * expert cache to grow, the host and Hermes/HA beside the engine.
 * It scales with the machine -- max(16 MiB, MemAvailable/16) -- so
 * a small box is not refused by a reserve sized for a big one, and
 * a big one keeps a real margin. COLI_MENGER_RESERVE_BYTES
 * overrides it with an absolute byte count (a deliberate
 * reservation, in either direction, stated in the startup log). */
#define MENGER_KV_RESERVE_FLOOR (16ull << 20)
static inline uint64_t menger_default_reserve(uint64_t mem_available) {
    uint64_t scaled = mem_available / 16;
    return scaled > MENGER_KV_RESERVE_FLOOR ? scaled
                                            : MENGER_KV_RESERVE_FLOOR;
}

/* 1 when a total context of `tokens` fits the pilot ceiling. */
static inline int menger_context_ok(int64_t tokens) {
    return tokens >= 0 && tokens <= MENGER_CTX_MAX;
}

/* KV bytes per token from the geometry, overflow-checked.
 * 0 when any dimension is non-positive or the product overflows:
 * the caller refuses rather than budgeting a wrapped number. */
static inline uint64_t menger_kv_bytes_per_token(int attn_layers,
                                                 int kv_heads,
                                                 int k_head_dim,
                                                 int v_head_dim,
                                                 uint64_t elem_bytes) {
    if (attn_layers < 1 || kv_heads < 1 || k_head_dim < 1 ||
        v_head_dim < 1 || elem_bytes < 1)
        return 0;
    uint64_t kv_dim = (uint64_t)k_head_dim + (uint64_t)v_head_dim;
    uint64_t per = (uint64_t)attn_layers;
    if (per > UINT64_MAX / (uint64_t)kv_heads) return 0;
    per *= (uint64_t)kv_heads;
    if (per > UINT64_MAX / kv_dim) return 0;
    per *= kv_dim;
    if (per > UINT64_MAX / elem_bytes) return 0;
    return per * elem_bytes;
}

/* Bytes for `tokens` rows at `per_token`, overflow-checked; 0 on
 * overflow or a non-positive token count. */
static inline uint64_t menger_kv_bytes(uint64_t per_token, int64_t tokens) {
    if (!per_token || tokens < 1) return 0;
    if (per_token > UINT64_MAX / (uint64_t)tokens) return 0;
    return per_token * (uint64_t)tokens;
}

/* Checked addition: 0 and *out = a + b, -1 on overflow (the caller
 * refuses rather than budgeting a wrapped total). */
static inline int menger_checked_add(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || b > UINT64_MAX - a) return -1;
    *out = a + b;
    return 0;
}

/* Checked multiplication, same contract as menger_checked_add. */
static inline int menger_checked_mul(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || (a && b > UINT64_MAX / a)) return -1;
    *out = a * b;
    return 0;
}

/* The exact attention score-row stride attention_scores_ctx uses for
 * a longest row of `max_len`: padded to 16, at least 16, and one pad
 * further when it would land on a 1024 multiple (L1 set-aliasing).
 * The reservation must price THIS stride, not the row count: at the
 * 1024-token ceiling the stride is 1040, so pricing 1024 under-
 * reserves every grouped score row. 0 for a non-positive length. */
static inline int menger_sc_stride(int max_len) {
    if (max_len < 1) return 0;
    int stride = (max_len + 15) & ~15;
    if (stride < 16) stride = 16;
    if ((stride & 1023) == 0) stride += 16;
    return stride;
}

/* Attention score scratch bytes, exact: one row of `rows` floats per
 * thread (attn_sc, indexed by absolute position) plus the grouped-
 * GQA scratch (attn_sc_grp): threads * gq rows at the exact stride
 * for `rows`. 0 on invalid geometry or overflow. */
static inline uint64_t menger_scratch_bytes(int threads, int gq, int rows) {
    if (threads < 1 || gq < 1 || rows < 1) return 0;
    uint64_t plain, grouped, total;
    if (menger_checked_mul((uint64_t)threads, (uint64_t)rows, &plain) ||
        menger_checked_mul(plain, sizeof(float), &plain) ||
        menger_checked_mul((uint64_t)threads, (uint64_t)gq, &grouped) ||
        menger_checked_mul(grouped, (uint64_t)menger_sc_stride(rows),
                           &grouped) ||
        menger_checked_mul(grouped, sizeof(float), &grouped) ||
        menger_checked_add(plain, grouped, &total))
        return 0;
    return total;
}

/* Parse MemAvailable out of a /proc/meminfo text, strictly: exactly
 * one MemAvailable line, of the shape the kernel writes
 * ("MemAvailable:   16384000 kB" and nothing after the unit but
 * blanks/CR), a positive value. 0 and *out set on success; -1 when
 * the field is absent, duplicated or malformed in any way (the
 * caller refuses: an unreadable budget is not an infinite budget,
 * and a lookalike or trailing-junk line is not the kernel's word). */
static inline int menger_meminfo_available(const char *text, uint64_t *out) {
    if (!text || !out) return -1;
    const char *p = text;
    int seen = 0;
    uint64_t value = 0;
    while (*p) {
        const char *nl = strchr(p, '\n');
        const char *line_end = nl ? nl : p + strlen(p);
        if (!strncmp(p, "MemAvailable:", 13)) {
            if (seen) return -1;   /* duplicated: which one is true? */
            seen = 1;
            const char *q = p + 13;
            while (q < line_end && (*q == ' ' || *q == '\t')) q++;
            if (q >= line_end || *q < '0' || *q > '9') return -1;
            errno = 0;
            char *end = NULL;
            unsigned long long kib = strtoull(q, &end, 10);
            if (errno || end == q || !kib) return -1;
            while (end < line_end && (*end == ' ' || *end == '\t')) end++;
            if (line_end - end < 2 || strncmp(end, "kB", 2) != 0)
                return -1;
            end += 2;
            while (end < line_end && (*end == ' ' || *end == '\t' ||
                                      *end == '\r'))
                end++;
            if (end != line_end) return -1;   /* junk after the unit */
            if ((uint64_t)kib > UINT64_MAX / 1024ull) return -1;
            value = (uint64_t)kib * 1024ull;
        }
        if (!nl) break;
        p = nl + 1;
    }
    if (!seen) return -1;
    *out = value;
    return 0;
}

/* Strict unsigned env value: decimal digits only, whole string.
 * 0 and *out set on success, -1 on anything else (empty, sign,
 * suffix, overflow) -- a malformed reservation refuses loudly
 * instead of silently picking a number. */
static inline int menger_parse_u64(const char *text, uint64_t *out) {
    if (!text || !*text || !out) return -1;
    for (const char *p = text; *p; p++)
        if (*p < '0' || *p > '9') return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(text, &end, 10);
    if (errno || !end || *end) return -1;
    *out = (uint64_t)v;
    return 0;
}

/* The budget decision, pure: a new reservation of `need` bytes fits
 * when what is already reserved plus `need` stays within
 * MemAvailable minus the explicit reserve. All three inputs are
 * stated by the caller so the refusal can name every number. */
static inline int menger_budget_fits(uint64_t need, uint64_t reserved,
                                     uint64_t mem_available,
                                     uint64_t reserve) {
    if (mem_available <= reserve) return 0;
    uint64_t budget = mem_available - reserve;
    if (reserved > budget) return 0;
    return need <= budget - reserved;
}

/* A pool size: the request clamped to 1..available_parallelism, and
 * an env cap (0 = none) may only lower it further. */
static inline int menger_thread_count(long requested, long available,
                                      long env_cap) {
    long n = requested;
    if (available < 1) available = 1;
    if (n > available) n = available;
    if (env_cap > 0 && n > env_cap) n = env_cap;
    if (n < 1) n = 1;
    return (int)n;
}

/* The budget epoch decision, pure: while any reservation is held
 * the priced total stands (a held epoch never re-prices under its
 * holders); with nothing reserved, EVERY peek/reserve re-reads
 * MemAvailable -- a peek that priced an epoch and reserved nothing
 * must not leave a stale total for the next caller, however the
 * meminfo path/reserve env compare. 1 = re-price now. */
static inline int menger_budget_reprice(uint64_t reserved, int priced) {
    return reserved == 0 || !priced;
}

/* Release decision, fail-closed: releasing more than is reserved
 * is an accounting bug, and the safe answer is to keep the whole
 * reservation (and say so), never to clamp to zero and re-price an
 * epoch other holders still stand on. 0 and *out = the new total
 * on an exact-or-partial release, -1 (total untouched) otherwise. */
static inline int menger_budget_release(uint64_t reserved, uint64_t bytes,
                                        uint64_t *out) {
    if (!out || bytes > reserved) return -1;
    *out = reserved - bytes;
    return 0;
}

/* Expert-cache room inside the same MemAvailable the KV budget
 * prices: the cache may not claim bytes the KV reservation and the
 * explicit reserve already hold. `avail`/`reserve` are the priced
 * epoch, `kv_bytes` every conversation's KV state together, and
 * `ram_cap_bytes` an operator RAM_GB total (0 = none) which may
 * only LOWER the room, never widen it past what the machine
 * actually has available; `resident_bytes` is what RAM_GB's total
 * already holds. Returns the room in bytes (0 when nothing fits:
 * the caller refuses or floors loudly, never over-commits). */
static inline uint64_t menger_expert_room(uint64_t avail, uint64_t reserve,
                                          uint64_t kv_bytes,
                                          uint64_t ram_cap_bytes,
                                          uint64_t resident_bytes) {
    if (avail <= reserve) return 0;
    uint64_t room = avail - reserve;
    if (kv_bytes >= room) return 0;
    room -= kv_bytes;
    if (ram_cap_bytes) {
        if (ram_cap_bytes <= resident_bytes) return 0;
        uint64_t capped = ram_cap_bytes - resident_bytes;
        if (kv_bytes >= capped) return 0;
        capped -= kv_bytes;
        if (capped < room) room = capped;
    }
    return room;
}

/* Fallible pool start: spawn(0..n-1) through the caller's creator,
 * stop at the first failure, return how many actually started.
 * The caller degrades (fewer workers, or the calling thread doing
 * the work) -- a spawn failure is an error to report, never a
 * panic/abort. */
typedef int (*MengerSpawnFn)(int index, void *ctx);
static inline int menger_pool_start(int n, MengerSpawnFn spawn, void *ctx) {
    int created = 0;
    if (n < 1 || !spawn) return 0;
    for (int i = 0; i < n; i++) {
        if (spawn(i, ctx) != 0) break;
        created++;
    }
    return created;
}

#endif /* MENGER_BUDGET_H */
