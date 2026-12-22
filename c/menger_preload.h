/* menger_preload.h — probability-ranked, byte-budgeted expert preload plan.
 *
 * Step B3/B4 interface of colibri-menger (design + pure planner; the IO
 * worker wiring into qwen36.c's PILOT queue is the B-step). Colibri already
 * predicts next-layer routing (pilot_prefetch: next router on current
 * hidden state, EMA-smoothed, confidence-truncated) and loads whole
 * experts on background threads. Menger changes WHAT is loaded:
 *
 *   - q2 warm standby for plausible experts (cheap: scales + 1 plane),
 *   - zoom-preload to q4/q6 only for likely top experts,
 *   - every item priced in real prefix bytes (q30p_level/upgrade_bytes),
 *   - a byte budget AND a deadline budget: preload IO may use at most
 *     io_share of measured bandwidth until the layer/token needs it, so
 *     it can never steal bandwidth from the current token,
 *   - generation tokens: when routing reality arrives, stale plans are
 *     cancelled before their next chunk, not after the whole expert,
 *   - stats: hit rate, wasted bytes, hidden latency — the governor's PID
 *     weighs preload against quality/memory/speed in one budget, so these
 *     numbers are inputs to control, not decoration.
 *
 * Ranking: expected net saved IO time for an item is
 *   prob * bytes/bw  -  (1-prob) * bytes/bw * contention
 * with contention = io_share (wasted bytes only cost the share they were
 * allowed). Items with prob below min_prob are never planned. Greedy by
 * prob descending (value density is monotone in prob for fixed share),
 * ties by smaller bytes first (zoom deltas before cold loads).
 *
 * Pure logic, no IO, no allocation: caller owns candidate/plan arrays.
 */
#ifndef MENGER_PRELOAD_H
#define MENGER_PRELOAD_H
#include <stdint.h>
#include <stddef.h>
#include "menger_bitplane.h"

typedef struct {
    int layer, expert;
    float prob;          /* predicted P(routed at need time), 0..1 */
    int resident_bits;   /* 0 = cold, else current cached level */
    uint64_t cold_bytes[5]; /* level bytes indexed bits/2: q0,q2,q4,q6,q8
                               (scales+prefix, from q30p_level_bytes) */
} MengerPreloadCandidate;

typedef struct {
    int layer, expert;
    int from_bits, to_bits;
    float prob;
    uint64_t bytes;      /* IO bytes this item will read */
    uint32_t generation; /* cancel if != current generation at chunk start */
} MengerPreloadItem;

typedef struct {
    uint64_t byte_budget;      /* cache bytes preload may occupy/consume */
    double bandwidth_Bps;      /* measured disk/NFS bandwidth, bytes/s */
    double window_s;           /* time until the experts are needed */
    double io_share;           /* max fraction of bandwidth preload may use */
    float min_prob;            /* below this, never preload */
    float zoom_prob;           /* at/above: zoom-preload, below: warm q2 */
    int warm_bits;             /* standby level, normally 2 */
    int zoom_bits;             /* likely-top level, 4 or 6 */
    uint32_t generation;
} MengerPreloadParams;

typedef struct {
    uint64_t planned, completed, cancelled;
    uint64_t bytes_planned, bytes_read;
    uint64_t hits;             /* preloaded expert actually routed */
    uint64_t wasted_bytes;     /* read but evicted/never routed */
    double hidden_latency_s;   /* demand-load time avoided on hits */
} MengerPreloadStats;

static inline uint64_t menger_preload_item_bytes(
        const MengerPreloadCandidate *c, int to_bits) {
    if (to_bits <= c->resident_bits) return 0;
    if (c->resident_bits == 0) return c->cold_bytes[to_bits / 2];
    /* upgrade: extra planes only; scales already resident. cold_bytes
     * includes scales, so subtract them via the q2..q8 plane-only delta:
     * plane bytes are uniform per step, scales = cold[1] - plane_step. */
    uint64_t plane_step = c->cold_bytes[2] - c->cold_bytes[1]; /* q4-q2 */
    return plane_step * (uint64_t)((to_bits - c->resident_bits) / 2);
}

/* Build a plan. Returns item count (<= cap). Deterministic order:
 * prob descending, then bytes ascending. Respects byte_budget and the
 * deadline budget bandwidth*window*io_share, whichever is smaller. */
static inline int menger_preload_plan(const MengerPreloadCandidate *cand, int n,
                                      const MengerPreloadParams *p,
                                      MengerPreloadItem *out, int cap) {
    if (!cand || !p || !out || n <= 0 || cap <= 0) return 0;
    if (!menger_bits_valid(p->warm_bits) || !menger_bits_valid(p->zoom_bits))
        return 0;
    uint64_t budget = p->byte_budget;
    if (p->bandwidth_Bps > 0 && p->window_s > 0 && p->io_share > 0) {
        double io_cap = p->bandwidth_Bps * p->window_s * p->io_share;
        if (io_cap < (double)budget) budget = (uint64_t)io_cap;
    }
    /* selection sort over a bounded candidate set (topk-wide, <= ~128):
     * repeatedly take the best remaining that still fits. */
    int taken[256];
    if (n > 256) n = 256;
    for (int i = 0; i < n; i++) taken[i] = 0;
    int count = 0;
    uint64_t used = 0;
    while (count < cap) {
        int best = -1, best_to = 0; uint64_t best_bytes = 0;
        for (int i = 0; i < n; i++) {
            if (taken[i]) continue;
            const MengerPreloadCandidate *c = &cand[i];
            if (!(c->prob >= p->min_prob) || c->prob > 1.f) continue;
            int to = c->prob >= p->zoom_prob ? p->zoom_bits : p->warm_bits;
            if (to <= c->resident_bits) continue;
            uint64_t bytes = menger_preload_item_bytes(c, to);
            if (!bytes || used + bytes > budget) continue;
            if (best < 0 || c->prob > cand[best].prob ||
                (c->prob == cand[best].prob && bytes < best_bytes)) {
                best = i; best_to = to; best_bytes = bytes;
            }
        }
        if (best < 0) break;
        taken[best] = 1;
        out[count].layer = cand[best].layer;
        out[count].expert = cand[best].expert;
        out[count].from_bits = cand[best].resident_bits;
        out[count].to_bits = best_to;
        out[count].prob = cand[best].prob;
        out[count].bytes = best_bytes;
        out[count].generation = p->generation;
        used += best_bytes;
        count++;
    }
    return count;
}

/* Worker-side cancellation: check before every chunk read. */
static inline int menger_preload_stale(const MengerPreloadItem *item,
                                       uint32_t current_generation) {
    return item->generation != current_generation;
}

static inline void menger_preload_stats_hit(MengerPreloadStats *s,
                                            const MengerPreloadItem *item,
                                            double bandwidth_Bps) {
    s->hits++;
    if (bandwidth_Bps > 0)
        s->hidden_latency_s += (double)item->bytes / bandwidth_Bps;
}
static inline void menger_preload_stats_waste(MengerPreloadStats *s,
                                              uint64_t bytes_read) {
    s->wasted_bytes += bytes_read;
}
static inline double menger_preload_hit_rate(const MengerPreloadStats *s) {
    return s->completed ? (double)s->hits / (double)s->completed : 0.0;
}
static inline double menger_preload_waste_ratio(const MengerPreloadStats *s) {
    return s->bytes_read ? (double)s->wasted_bytes / (double)s->bytes_read : 0.0;
}

/* Governor PID interface: preload byte budget from the same memory/speed
 * setpoints that price quality. free_bytes is cache room after the
 * quality floor is funded; pid_output in [-1,1] (positive = speed
 * setpoint missed, spend more on preload; negative = memory pressure,
 * back off). Share is clamped to [0, 0.5] of free room: preload never
 * funds itself by evicting demand-loaded experts. */
static inline uint64_t menger_preload_budget(uint64_t free_bytes,
                                             double pid_output) {
    double share = 0.25 + 0.25 * pid_output;
    if (share < 0) share = 0;
    if (share > 0.5) share = 0.5;
    return (uint64_t)((double)free_bytes * share);
}
#endif
