/* Preload planner: ranking, budgets, warm/zoom, cancellation, stats. */
#include <stdio.h>
#include <string.h>
#include "../menger_preload.h"

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL %s\n", msg); fails++; } } while (0)

/* Qwen30 expert pricing approx: scales 0.125 MiB, plane step 1.125 MiB */
static MengerPreloadCandidate cand(int expert, float prob, int resident) {
    MengerPreloadCandidate c; memset(&c, 0, sizeof c);
    c.layer = 5; c.expert = expert; c.prob = prob; c.resident_bits = resident;
    const uint64_t sc = 131072, step = 1179648;
    c.cold_bytes[0] = 0;
    for (int i = 1; i < 5; i++) c.cold_bytes[i] = sc + step * (uint64_t)i;
    return c;
}

int main(void) {
    MengerPreloadCandidate cs[5] = {
        cand(1, 0.90f, 0),   /* likely top: zoom q6 cold */
        cand(2, 0.40f, 0),   /* plausible: warm q2 */
        cand(3, 0.05f, 0),   /* below min_prob: never */
        cand(4, 0.85f, 4),   /* resident q4: zoom delta q4->q6 only */
        cand(5, 0.95f, 6),   /* already at zoom: skip */
    };
    MengerPreloadParams p; memset(&p, 0, sizeof p);
    p.byte_budget = 64ull << 20;
    p.bandwidth_Bps = 500e6; p.window_s = 0.05; p.io_share = 0.25;
    p.min_prob = 0.10f; p.zoom_prob = 0.70f;
    p.warm_bits = 2; p.zoom_bits = 6; p.generation = 7;

    MengerPreloadItem out[8];
    int n = menger_preload_plan(cs, 5, &p, out, 8);
    CHECK(n == 3, "three items planned");
    CHECK(out[0].expert == 1 && out[0].to_bits == 6, "top prob zoom first");
    CHECK(out[1].expert == 4 && out[1].from_bits == 4 && out[1].to_bits == 6,
          "resident zoom second");
    CHECK(out[1].bytes == 1179648, "zoom delta = one plane step, no scales");
    CHECK(out[2].expert == 2 && out[2].to_bits == 2, "plausible warm q2");
    uint64_t total = out[0].bytes + out[1].bytes + out[2].bytes;
    CHECK(total <= (uint64_t)(500e6 * 0.05 * 0.25), "deadline io_share budget respected");

    /* tight byte budget: only the highest-prob item fits */
    p.byte_budget = out[0].bytes;
    p.window_s = 10;
    n = menger_preload_plan(cs, 5, &p, out, 8);
    CHECK(n == 1 && out[0].expert == 1, "byte budget caps plan");

    /* zero window/share: byte budget alone governs; zero budget: empty */
    p.byte_budget = 0;
    CHECK(menger_preload_plan(cs, 5, &p, out, 8) == 0, "zero budget empty plan");

    /* cancellation by generation */
    p.byte_budget = 64ull << 20; p.window_s = 0.05;
    n = menger_preload_plan(cs, 5, &p, out, 8);
    CHECK(!menger_preload_stale(&out[0], 7), "current generation live");
    CHECK(menger_preload_stale(&out[0], 8), "stale generation cancelled");

    /* stats: hit rate, waste ratio, hidden latency */
    MengerPreloadStats s; memset(&s, 0, sizeof s);
    s.completed = 4; s.bytes_read = 1000;
    menger_preload_stats_hit(&s, &out[0], 500e6);
    menger_preload_stats_waste(&s, 250);
    CHECK(menger_preload_hit_rate(&s) == 0.25, "hit rate");
    CHECK(menger_preload_waste_ratio(&s) == 0.25, "waste ratio");
    CHECK(s.hidden_latency_s > 0, "hidden latency counted");

    /* PID budget: clamped share of free room */
    CHECK(menger_preload_budget(1000, 0.0) == 250, "pid neutral quarter");
    CHECK(menger_preload_budget(1000, 1.0) == 500, "pid speed-miss half max");
    CHECK(menger_preload_budget(1000, -1.0) == 0, "pid memory pressure zero");
    CHECK(menger_preload_budget(1000, 5.0) == 500, "pid clamped");

    if (fails) { printf("%d FAILURES\n", fails); return 1; }
    printf("menger_preload: all checks passed\n");
    return 0;
}
