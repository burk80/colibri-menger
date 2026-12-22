/* B2.1 red-gate reproduction tests (Testaren 2026-12-22):
 *
 * 1. Concurrent demand fetches of the same expert must load it ONCE:
 *    the old single global g_pl_engine is overwritten by a fetch of
 *    another expert, so a third fetch of the first expert duplicate-
 *    loads it into an orphan slot.
 * 2. PILOT (pilot_realload) must share the same in-flight registry:
 *    it used to hide+load+publish with no marker at all, racing a
 *    demand fetch of the same expert into a duplicate load.
 * 3. A fetch waiting in eviction (every slot busy) must re-check
 *    whether its expert was published while it waited, instead of
 *    evicting that very slot and loading the expert a second time.
 * 4. Counters: a delta upgrade is not a hit, and PILOT's disk bytes
 *    belong in the cumulative byte counter (separate per-source
 *    counters are checked in test_menger_q30_cache.c).
 *
 * Synthetic Q30P packages (hidden 128, inter 768, group 128, one
 * layer, experts 0..2), hand-built Models, the real fetch/PILOT
 * paths. Build (from c/):
 *   cc -O1 -fopenmp -Wall -Wextra -Werror -Wno-unused-parameter \
 *      -Wno-misleading-indentation -Wno-unused-function \
 *      -Wno-unused-variable -include pthread.h -DQWEN36_NO_MAIN \
 *      tests/test_menger_q30_inflight.c qwen36_tier.c qwen36_qpack.c \
 *      -o /tmp/test_menger_q30_inflight -lm -lpthread -ldl
 */
#define QWEN36_NO_MAIN 1
#include "../qwen36.c"

static int fails = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL %s\n", msg); fails++; } \
    else printf("ok %s\n", msg); \
} while (0)

#define HIDDEN 128
#define INTER 768
#define GROUP 128

static void put16(uint8_t **p, uint16_t v) { (*p)[0]=v; (*p)[1]=v>>8; *p+=2; }
static void put32(uint8_t **p, uint32_t v) { (*p)[0]=v; (*p)[1]=v>>8; (*p)[2]=v>>16; (*p)[3]=v>>24; *p+=4; }

static size_t build_package(uint8_t *buf, uint32_t layer, uint32_t expert) {
    static const int ROWS[3] = {INTER, INTER, HIDDEN};
    static const int COLS[3] = {HIDDEN, HIDDEN, INTER};
    uint8_t *p = buf;
    memcpy(p, "Q30P", 4); p += 4;
    put16(&p, 1); put16(&p, GROUP); put32(&p, layer); put32(&p, expert);
    for (int m = 0; m < 3; m++) {
        int n = ROWS[m] * COLS[m], ns = n / GROUP;
        put32(&p, (uint32_t)ROWS[m]); put32(&p, (uint32_t)COLS[m]);
        for (int i = 0; i < ns; i++) {
            float sc = 0.0005f * (float)(i + 1 + m);
            memcpy(p, &sc, 4); p += 4;
        }
        for (int plane = 0; plane < 4; plane++)
            for (int i = 0; i < n / 4; i++) {
                uint8_t byte = 0;
                for (int k = 0; k < 4; k++) {
                    int code = ((i * 4 + k) * 37 + m * 91 +
                                (int)expert * 13) % 255;
                    byte |= (uint8_t)(((code >> (6 - 2 * plane)) & 3) <<
                                      (6 - 2 * k));
                }
                *p++ = byte;
            }
    }
    return (size_t)(p - buf);
}

static char dir[512];

static void build_model(Model *model, int cap, int nexperts, int bits) {
    memset(model, 0, sizeof *model);
    model->c.menger_q30p = 1;
    model->c.menger_bits = bits;
    model->c.hidden = HIDDEN;
    model->c.inter = INTER;
    model->c.expert_gs = GROUP;
    model->c.n_layers = 1;
    model->c.n_experts = nexperts;
    model->menger_dir = strdup(dir);
    model->cache = calloc(1, sizeof(LCache));
    model->cache[0].cap = cap;
    model->cache[0].slots = calloc((size_t)cap, sizeof(Slot));
    for (int i = 0; i < cap; i++) model->cache[0].slots[i].menger_bits = -1;
    model->cache[0].slot_by_expert = malloc((size_t)nexperts * sizeof(int));
    for (int e = 0; e < nexperts; e++) model->cache[0].slot_by_expert[e] = -1;
    model->is_pinned = calloc((size_t)nexperts, 1);
    model->is_queued = calloc((size_t)nexperts, 1);
}

/* ---- test 1: concurrent demand fetches, experts 0 and 1 -------- */
#define NTHREADS 16
static Model m1;
static pthread_barrier_t bar1;
static Slot *res1[NTHREADS];
static void *fetch_thread(void *arg) {
    int i = (int)(intptr_t)arg;
    pthread_barrier_wait(&bar1);
    Slot *s = NULL;
    expert_fetch_bits(&m1, 0, i % 2, 8, &s, 0, NULL);
    res1[i] = s;
    return NULL;
}

static void test_concurrent_demand(void) {
    build_model(&m1, 4, 3, 8);
    pthread_barrier_init(&bar1, NULL, NTHREADS);
    pthread_t th[NTHREADS];
    for (int i = 0; i < NTHREADS; i++)
        pthread_create(&th[i], NULL, fetch_thread, (void *)(intptr_t)i);
    for (int i = 0; i < NTHREADS; i++) pthread_join(th[i], NULL);
    int same0 = 1, same1 = 1;
    for (int i = 0; i < NTHREADS; i++) {
        if (i % 2 == 0 && res1[i] != res1[0]) same0 = 0;
        if (i % 2 == 1 && res1[i] != res1[1]) same1 = 0;
    }
    uint64_t want = 2 * (MENGER_Q30_HEADER_READ +
                         menger_q30_level_bytes(HIDDEN, INTER, GROUP, 8));
    printf("concurrent demand: slots n=%d fetch_bytes=%llu want=%llu\n",
           m1.cache[0].n, (unsigned long long)m1.menger_fetch_bytes,
           (unsigned long long)want);
    CHECK(same0 && same1 && res1[0] != res1[1],
          "concurrent fetches of one expert share one slot");
    CHECK(m1.cache[0].n == 2, "no orphan duplicate slots after concurrent fetch");
    CHECK(m1.menger_fetch_bytes == want,
          "each expert loaded exactly once under concurrency");
}

/* ---- test 2: PILOT load racing a demand fetch ------------------- */
static Model m2;
static pthread_barrier_t bar2;
static Slot *res2;
static void *pilot_thread(void *arg) {
    (void)arg;
    pthread_barrier_wait(&bar2);
    pilot_realload(&m2, 0, 2);
    return NULL;
}
static void *demand_thread(void *arg) {
    (void)arg;
    pthread_barrier_wait(&bar2);
    Slot *s = NULL;
    expert_fetch_bits(&m2, 0, 2, 8, &s, 0, NULL);
    res2 = s;
    return NULL;
}

static void test_pilot_vs_demand(void) {
    build_model(&m2, 2, 3, 8);
    m2.is_queued[2] = 1;
    pthread_barrier_init(&bar2, NULL, 2);
    pthread_t tp, td;
    pthread_create(&tp, NULL, pilot_thread, NULL);
    pthread_create(&td, NULL, demand_thread, NULL);
    pthread_join(tp, NULL);
    pthread_join(td, NULL);
    int dup = 0;
    for (int i = 0; i < m2.cache[0].n; i++)
        if (m2.cache[0].slots[i].eid == 2) dup++;
    uint64_t want = MENGER_Q30_HEADER_READ +
                    menger_q30_level_bytes(HIDDEN, INTER, GROUP, 8);
    printf("pilot vs demand: slots-with-eid2=%d fetch_bytes=%llu want=%llu\n",
           dup, (unsigned long long)m2.menger_fetch_bytes,
           (unsigned long long)want);
    CHECK(dup == 1, "PILOT and demand share one slot for the same expert");
    CHECK(res2 && res2->eid == 2, "demand fetch got the published expert");
    CHECK(m2.menger_fetch_bytes == want,
          "PILOT+demand together read the expert exactly once, bytes counted");
}

/* ---- test 3: eviction wait re-checks publication ---------------- */
static Model m3;
static _Atomic int waiter_done;
static Slot *waiter_slot;
static void *waiter_thread(void *arg) {
    (void)arg;
    Slot *s = NULL;
    expert_fetch_bits(&m3, 0, 2, 2, &s, 0, NULL);
    waiter_slot = s;
    __atomic_store_n(&waiter_done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static void test_eviction_recheck(void) {
    build_model(&m3, 2, 3, 2);
    Slot *h0 = NULL, *h1 = NULL;
    expert_fetch_bits(&m3, 0, 0, 2, &h0, 1, NULL);   /* held busy */
    expert_fetch_bits(&m3, 0, 1, 2, &h1, 1, NULL);   /* held busy */
    uint64_t before = m3.menger_fetch_bytes;
    __atomic_store_n(&waiter_done, 0, __ATOMIC_RELEASE);
    pthread_t tw;
    pthread_create(&tw, NULL, waiter_thread, NULL);
    usleep(200000);
    CHECK(!__atomic_load_n(&waiter_done, __ATOMIC_ACQUIRE),
          "fetch waits while every slot is busy");
    slot_release(h1);                                 /* free one slot */
    Slot *mine = NULL;
    expert_fetch_bits(&m3, 0, 2, 2, &mine, 0, NULL);  /* publish expert 2 */
    pthread_join(tw, NULL);
    uint64_t want = MENGER_Q30_HEADER_READ +
                    menger_q30_level_bytes(HIDDEN, INTER, GROUP, 2);
    printf("eviction recheck: waiter_slot=%p mine=%p bytes=%llu want=%llu\n",
           (void *)waiter_slot, (void *)mine,
           (unsigned long long)(m3.menger_fetch_bytes - before),
           (unsigned long long)want);
    CHECK(waiter_slot == mine,
          "waiting fetch hits the expert published during its wait");
    CHECK(m3.menger_fetch_bytes - before == want,
          "expert loaded once, not evicted and reloaded by the waiter");
    slot_release(h0);
}

/* ---- test 4: counters ------------------------------------------- */
static void test_counters(void) {
    Model m4;
    build_model(&m4, 2, 3, 4);
    Slot *s = NULL;
    expert_fetch_bits(&m4, 0, 0, 2, &s, 0, NULL);
    uint64_t hits0 = m4.hits;
    expert_fetch_bits(&m4, 0, 0, 6, &s, 0, NULL);     /* delta upgrade */
    CHECK(m4.hits == hits0, "a delta upgrade is not counted as a hit");
    CHECK(m4.menger_upgrades == 1, "upgrade counter counts the delta");
    uint64_t bytes0 = m4.menger_fetch_bytes;
    m4.is_queued[1] = 1;
    pilot_realload(&m4, 0, 1);                        /* PILOT load at q4 */
    uint64_t want = MENGER_Q30_HEADER_READ +
                    menger_q30_level_bytes(HIDDEN, INTER, GROUP, 4);
    printf("counters: pilot bytes counted=%llu want=%llu\n",
           (unsigned long long)(m4.menger_fetch_bytes - bytes0),
           (unsigned long long)want);
    CHECK(m4.menger_fetch_bytes - bytes0 == want,
          "PILOT disk bytes enter the cumulative byte counter");
}

/* ---- test 5: slot RAM price + resident byte cap (B2.3) ---------- */
static void test_pricing_and_byte_cap(void) {
    /* the price must be the allocator's int8 layout, not int4 */
    Cfg cfg; memset(&cfg, 0, sizeof cfg);
    cfg.hidden = HIDDEN; cfg.inter = INTER; cfg.expert_gs = GROUP;
    uint64_t ram = menger_slot_ram_bytes(HIDDEN, INTER, GROUP, 0, 0);
    uint64_t alloc = 3 * (uint64_t)HIDDEN * INTER +
        (uint64_t)(2 * scale_count_gu(&cfg) + scale_count_d(&cfg)) *
            sizeof(float);
    uint64_t int4_price = (3 * (uint64_t)HIDDEN * INTER) / 2 +
        (uint64_t)(2 * scale_count_gu(&cfg) + scale_count_d(&cfg)) *
            sizeof(float);
    printf("slot ram: priced=%llu alloc=%llu int4-misprice=%llu\n",
           (unsigned long long)ram, (unsigned long long)alloc,
           (unsigned long long)int4_price);
    CHECK(ram == alloc, "slot RAM priced after actual int8 allocation");
    CHECK(ram > int4_price && ram * 10 > int4_price * 19 &&
          ram * 10 < int4_price * 20,
          "int4 misprice was ~1.94x under the real slot cost");

    /* byte cap: one q4 resident fits, the second evicts the first */
    Model m5;
    build_model(&m5, 2, 3, 4);
    const uint64_t q4 = menger_q30_level_bytes(HIDDEN, INTER, GROUP, 4);
    const uint64_t q6 = menger_q30_level_bytes(HIDDEN, INTER, GROUP, 6);
    const uint64_t q2 = menger_q30_level_bytes(HIDDEN, INTER, GROUP, 2);
    m5.menger_cache_byte_cap = q4;
    Slot *s = NULL;
    expert_fetch_bits(&m5, 0, 0, 4, &s, 0, NULL);
    CHECK(m5.menger_resident_bytes == q4, "resident bytes track publish");
    expert_fetch_bits(&m5, 0, 1, 4, &s, 0, NULL);
    pthread_mutex_lock(&g_pilot_mx);
    Slot *e0 = slot_indexed(&m5, 0, 0);
    Slot *e1 = slot_indexed(&m5, 0, 1);
    pthread_mutex_unlock(&g_pilot_mx);
    printf("byte cap: resident=%llu cap=%llu slots n=%d\n",
           (unsigned long long)m5.menger_resident_bytes,
           (unsigned long long)q4, m5.cache[0].n);
    CHECK(!e0 && e1, "second q4 fetch evicted the first over the byte cap");
    CHECK(m5.menger_resident_bytes == q4,
          "resident bytes never exceed the byte cap");
    CHECK(m5.cache[0].n == 1, "evicted slot is reused, not stranded");

    /* per-source counters after the two demand loads */
    CHECK(m5.menger_demand_bytes ==
              2 * (MENGER_Q30_HEADER_READ + q4),
          "demand bytes counted separately and exactly");
    CHECK(m5.menger_upgrade_bytes == 0 && m5.menger_pilot_bytes == 0 &&
          m5.menger_preload_bytes == 0,
          "other sources stay zero on a demand-only run");
    CHECK(m5.menger_fetch_bytes == m5.menger_demand_bytes +
              m5.menger_upgrade_bytes + m5.menger_pilot_bytes +
              m5.menger_preload_bytes,
          "total fetch bytes == sum of per-source counters");

    /* upgrade growth evicts another resident against the cap */
    Model m6;
    build_model(&m6, 2, 3, 4);
    m6.menger_cache_byte_cap = q6;
    expert_fetch_bits(&m6, 0, 0, 2, &s, 0, NULL);
    expert_fetch_bits(&m6, 0, 1, 2, &s, 0, NULL);
    CHECK(m6.menger_resident_bytes == 2 * q2, "two q2 residents priced");
    expert_fetch_bits(&m6, 0, 0, 6, &s, 0, NULL);   /* delta upgrade */
    pthread_mutex_lock(&g_pilot_mx);
    Slot *f1 = slot_indexed(&m6, 0, 1);
    pthread_mutex_unlock(&g_pilot_mx);
    printf("upgrade cap: resident=%llu cap=%llu\n",
           (unsigned long long)m6.menger_resident_bytes,
           (unsigned long long)q6);
    CHECK(!f1 && m6.menger_resident_bytes == q6,
          "upgrade growth evicted the other resident, cap held");
    CHECK(m6.menger_upgrade_bytes ==
              MENGER_Q30_HEADER_READ +
                  menger_q30_delta_bytes(HIDDEN, INTER, 2, 6),
          "upgrade bytes counted in their own counter");
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/q30inflight-test-XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) { printf("FAIL mkdtemp %s\n", dir); return 1; }
    static uint8_t buf[400000];
    for (int e = 0; e < 3; e++) {
        size_t len = build_package(buf, 0, (uint32_t)e);
        char path[1024];
        snprintf(path, sizeof path, "%s/layer00-expert%03d.q30p", dir, e);
        FILE *f = fopen(path, "wb");
        if (!f || fwrite(buf, 1, len, f) != len) {
            printf("FAIL write package %d\n", e); return 1;
        }
        fclose(f);
    }
    test_concurrent_demand();
    test_pilot_vs_demand();
    test_eviction_recheck();
    test_counters();
    test_pricing_and_byte_cap();
    for (int e = 0; e < 3; e++) {
        char path[1024];
        snprintf(path, sizeof path, "%s/layer00-expert%03d.q30p", dir, e);
        unlink(path);
    }
    rmdir(dir);
    if (fails) { printf("%d FAILURES\n", fails); return 1; }
    printf("all menger_q30_inflight tests passed\n");
    return 0;
}
