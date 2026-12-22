/* B1.2 gate 4: Segment/Edge open on a Menger Q30P directory.
 *
 * Segment enters through model_init_range and never reaches main(), so
 * g_expert_gs must be set there: after a successful Segment open on the
 * synthetic Q30P dir it must be 128 (the group layout the slot scales
 * carry), and a one-layer run must produce finite output. Edge has no
 * Q30P expert source and must refuse with an error return, not exit(1);
 * a malformed COLI_MENGER, a corrupt nonexpert (identity refusal), a
 * gguf.json beside the manifest, a corrupt config.json /
 * qwen36_meta.json (the guarded preliminary load) and a named
 * QWEN_DENSE_CACHE must likewise refuse cleanly, with the host
 * process alive afterwards (this test continuing is the proof). The
 * resident slot stamp is exercised directly against slot_indexed /
 * cache_publish / cache_hide: miss under a new identity, restamp on
 * reload, eviction restamp for another expert. B1.4 adds the
 * budget accounting direct (over-release fail-closed, stale-peek
 * re-price), ensure_kv growth rollback under fault injection at
 * every allocation ordinal (COLI_MENGER_FAIL_KV_ALLOC, repeated
 * ensure after each refusal), and the budget mutex under
 * concurrent reserve/release/peek plus a scarce-budget race.
 *
 * Build (from c/):
 *   cc -O1 -fopenmp -Wall -Wextra -Werror -Wno-unused-parameter \
 *      -Wno-misleading-indentation -Wno-unused-function \
 *      -Wno-unused-variable -include pthread.h -DQWEN36_NO_MAIN \
 *      -DCOLI_SEGMENT_ADAPTER -DCOLI_EDGE_ADAPTER \
 *      tests/test_menger_q30_segment.c segment_runtime.c edge_runtime.c \
 *      qwen36_tier.c qwen36_qpack.c -o /tmp/test_menger_q30_segment \
 *      -lm -lpthread -ldl
 * Run: test_menger_q30_segment <synthetic-q30p-dir>
 * (the dir test_menger_q30_engine.py builds; QWEN36_SEGMENT_BIN there)
 */
#define QWEN36_NO_MAIN 1
#define COLI_SEGMENT_ADAPTER 1
#define COLI_EDGE_ADAPTER 1
#include "../qwen36.c"

static int fails = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL %s\n", msg); fails++; } \
    else printf("ok %s\n", msg); \
} while (0)

/* Resident cache stamp (B1.3): a slot published under identity A must
 * miss when the model identity is B, hit again after a reload
 * restamps it, and an eviction reuse restamps for the new expert. */
static void test_resident_stamp(void) {
    Model m;
    memset(&m, 0, sizeof(m));
    m.c.menger_q30p = 1;
    m.c.n_layers = 1;
    m.c.n_experts = 4;
    m.cache = calloc(1, sizeof(LCache));
    m.cache[0].slots = calloc(2, sizeof(Slot));
    m.cache[0].slot_by_expert = malloc(4 * sizeof(int));
    for (int i = 0; i < 4; i++) m.cache[0].slot_by_expert[i] = -1;
    m.cache[0].n = 2;
    m.cache[0].cap = 2;
    uint8_t id_a[32], id_b[32];
    memset(id_a, 0xa1, 32);
    memset(id_b, 0xb2, 32);
    memcpy(m.menger_identity, id_a, 32);
    Slot *s0 = &m.cache[0].slots[0];
    cache_publish(&m, 0, s0, 2);
    CHECK(slot_indexed(&m, 0, 2) == s0,
          "resident slot hits under its identity");
    CHECK(memcmp(s0->menger_identity, id_a, 32) == 0,
          "publish stamps the model identity");
    /* model swapped under the resident cache */
    memcpy(m.menger_identity, id_b, 32);
    CHECK(slot_indexed(&m, 0, 2) == NULL,
          "resident slot misses under a new identity");
    /* reload: hide + publish restamps */
    cache_hide(&m, 0, s0);
    CHECK(s0->eid == -1 &&
          memcmp(s0->menger_identity, id_b, 32) != 0,
          "hide clears the stamp");
    cache_publish(&m, 0, s0, 2);
    CHECK(slot_indexed(&m, 0, 2) == s0 &&
          memcmp(s0->menger_identity, id_b, 32) == 0,
          "reload restamps and hits under the new identity");
    /* eviction reuse for another expert */
    cache_hide(&m, 0, s0);
    cache_publish(&m, 0, s0, 3);
    CHECK(slot_indexed(&m, 0, 2) == NULL &&
          slot_indexed(&m, 0, 3) == s0 &&
          memcmp(s0->menger_identity, id_b, 32) == 0,
          "eviction reuse restamps for the new expert");
    /* non-Menger: stamp zeroed, lookup unchecked as before */
    m.c.menger_q30p = 0;
    cache_publish(&m, 0, s0, 1);
    uint8_t zero[32] = {0};
    CHECK(slot_indexed(&m, 0, 1) == s0 &&
          memcmp(s0->menger_identity, zero, 32) == 0,
          "non-Menger publish zeroes the stamp, lookup hits");
    free(m.cache[0].slot_by_expert);
    free(m.cache[0].slots);
    free(m.cache);
}

/* ensure_kv growth rollback under fault injection (B1.4): a
 * failure at every allocation ordinal of a 256 -> 1024 growth
 * (pointer arrays, score rows, grouped scratch, then K/V per
 * layer, mid-growth included) must leave the old KV whole --
 * same buffers, stride (max_t == kv_cap), contents, prefix
 * record and budget reservation -- and a repeated ensure (the
 * hook is one-shot) must then grow, copy the kept rows at the
 * new stride and settle the reservation on the new state.
 * Run under ASan this also proves no double-free of the partial
 * new buffers or the kept old ones. */
static void free_kv_model(Model *m) {
    if (m->K) for (int i = 0; i < m->c.n_layers; i++) free(m->K[i]);
    if (m->V) for (int i = 0; i < m->c.n_layers; i++) free(m->V[i]);
    free(m->K); free(m->V);
    free(m->attn_sc); free(m->attn_sc_grp);
    free(m->kvp.fed);
    free(m->c.is_attn);
    if (m->menger_kv_bytes) menger_kv_release(m->menger_kv_bytes);
    memset(m, 0, sizeof(*m));
}

static void test_ensure_kv_fault_injection(void) {
    static const int ordinals[] = {1, 2, 3, 4, 5, 7, 10};
    g_menger_q30p_mode = 1;   /* float32 KV, as the pilot prices */
    unsetenv("COLI_MENGER_FAIL_KV_ALLOC");
    CHECK(g_menger_kv_reserved == 0,
          "ensure_kv fault test starts with an empty budget");
    for (size_t o = 0; o < sizeof ordinals / sizeof ordinals[0]; o++) {
        Model m;
        memset(&m, 0, sizeof(m));
        m.c.menger_q30p = 1;
        m.c.n_layers = 3;
        m.c.is_attn = calloc(3, 1);
        m.c.is_attn[0] = m.c.is_attn[1] = m.c.is_attn[2] = 1;
        m.c.kv_heads = 2;
        m.c.q_heads = 2;
        m.c.k_head_dim = m.c.v_head_dim = 8;
        setenv("Q36_MAXT", "256", 1);
        m.max_t = 256;
        char msg[128];
        snprintf(msg, sizeof msg,
                 "ensure_kv ordinal %d: first allocation", ordinals[o]);
        CHECK(ensure_kv(&m) == 0 && m.kv_cap == 256, msg);
        /* kept rows: head h, position p, first element tagged */
        for (int i = 0; i < 3; i++)
            for (int h = 0; h < 2; h++)
                for (int p = 0; p < 4; p++) {
                    float *k = (float *)m.K[i];
                    float *v = (float *)m.V[i];
                    k[(h * 256 + p) * 8] = (float)(i * 100 + h * 10 + p);
                    v[(h * 256 + p) * 8] = (float)(1000 + i * 100 + h * 10 + p);
                }
        m.kvp.fed = calloc(256, sizeof(int));
        m.kvp.cap = 256;
        m.kvp.len = 4;
        for (int p = 0; p < 4; p++) m.kvp.fed[p] = 10 + p;
        void **old_k = m.K, **old_v = m.V;
        float *old_sc = m.attn_sc, *old_grp = m.attn_sc_grp;
        uint64_t old_bytes = m.menger_kv_bytes;
        CHECK(old_bytes > 0 && g_menger_kv_reserved == old_bytes,
              "ensure_kv fault test: old state reserved");

        char ordinal[16];
        snprintf(ordinal, sizeof ordinal, "%d", ordinals[o]);
        setenv("Q36_MAXT", "1024", 1);
        setenv("COLI_MENGER_FAIL_KV_ALLOC", ordinal, 1);
        m.max_t = 1024;
        snprintf(msg, sizeof msg,
                 "ensure_kv ordinal %d: growth refuses", ordinals[o]);
        CHECK(ensure_kv(&m) != 0, msg);
        snprintf(msg, sizeof msg,
                 "ensure_kv ordinal %d: old KV rolled back whole",
                 ordinals[o]);
        int whole = m.K == old_k && m.V == old_v &&
                    m.attn_sc == old_sc && m.attn_sc_grp == old_grp &&
                    m.kv_cap == 256 && m.max_t == 256 &&
                    m.menger_kv_bytes == old_bytes &&
                    g_menger_kv_reserved == old_bytes &&
                    m.kvp.len == 4 && m.kvp.fed[3] == 13;
        for (int i = 0; whole && i < 3; i++)
            for (int h = 0; whole && h < 2; h++)
                for (int p = 0; p < 4; p++) {
                    float *k = (float *)m.K[i];
                    float *v = (float *)m.V[i];
                    whole = k[(h * 256 + p) * 8] ==
                                (float)(i * 100 + h * 10 + p) &&
                            v[(h * 256 + p) * 8] ==
                                (float)(1000 + i * 100 + h * 10 + p);
                }
        CHECK(whole, msg);

        /* repeated ensure, hook still set (one-shot): grows,
         * copies the kept rows at the 1024 stride, and the
         * reservation settles on exactly the new state */
        m.max_t = 1024;
        snprintf(msg, sizeof msg,
                 "ensure_kv ordinal %d: repeated ensure grows",
                 ordinals[o]);
        CHECK(ensure_kv(&m) == 0 && m.kv_cap == 1024 &&
              m.max_t == 1024 && m.K != old_k, msg);
        int copied = m.kvp.len == 4 && m.kvp.fed[0] == 10 &&
                     m.menger_kv_bytes > old_bytes &&
                     g_menger_kv_reserved == m.menger_kv_bytes;
        for (int i = 0; copied && i < 3; i++)
            for (int h = 0; copied && h < 2; h++)
                for (int p = 0; p < 4; p++) {
                    float *k = (float *)m.K[i];
                    float *v = (float *)m.V[i];
                    copied = k[(h * 1024 + p) * 8] ==
                                 (float)(i * 100 + h * 10 + p) &&
                             v[(h * 1024 + p) * 8] ==
                                 (float)(1000 + i * 100 + h * 10 + p);
                }
        snprintf(msg, sizeof msg,
                 "ensure_kv ordinal %d: rows copied, budget settled",
                 ordinals[o]);
        CHECK(copied, msg);
        unsetenv("COLI_MENGER_FAIL_KV_ALLOC");
        free_kv_model(&m);
        CHECK(g_menger_kv_reserved == 0,
              "ensure_kv fault test: budget emptied on free");
    }
    unsetenv("Q36_MAXT");
    /* first allocation, mid-way (ordinal 5 = layer 0's K): no
     * old state to roll back to, so the refusal must leave no
     * half-state and hand the whole reservation back; the
     * repeated ensure then allocates cleanly */
    {
        Model m;
        memset(&m, 0, sizeof(m));
        m.c.menger_q30p = 1;
        m.c.n_layers = 3;
        m.c.is_attn = calloc(3, 1);
        m.c.is_attn[0] = m.c.is_attn[1] = m.c.is_attn[2] = 1;
        m.c.kv_heads = 2;
        m.c.q_heads = 2;
        m.c.k_head_dim = m.c.v_head_dim = 8;
        setenv("Q36_MAXT", "256", 1);
        setenv("COLI_MENGER_FAIL_KV_ALLOC", "5", 1);
        m.max_t = 256;
        CHECK(ensure_kv(&m) != 0 && !m.K && !m.V && m.kv_cap == 0 &&
              m.menger_kv_bytes == 0 && g_menger_kv_reserved == 0,
              "ensure_kv first-allocation fault leaves no half-state");
        CHECK(ensure_kv(&m) == 0 && m.kv_cap == 256 &&
              g_menger_kv_reserved == m.menger_kv_bytes,
              "ensure_kv repeated after first-allocation fault");
        unsetenv("COLI_MENGER_FAIL_KV_ALLOC");
        unsetenv("Q36_MAXT");
        free_kv_model(&m);
        CHECK(g_menger_kv_reserved == 0,
              "ensure_kv first-allocation test: budget emptied");
    }
}

/* Budget mutex under concurrency (B1.4): reserve/release/peek
 * from many threads against one priced epoch -- the counter
 * never loses or invents bytes, a peek past the budget always
 * refuses, an over-release is fail-closed -- and a scarce-budget
 * race admits exactly as many reservations as fit. */
static int g_budget_test_errors;
static int g_budget_test_go;
static void *budget_hammer(void *arg) {
    (void)arg;
    char err[256];
    while (!__atomic_load_n(&g_budget_test_go, __ATOMIC_ACQUIRE)) { }
    for (int i = 0; i < 2000; i++) {
        if (menger_kv_reserve(4096, err, sizeof err) != 0)
            __atomic_add_fetch(&g_budget_test_errors, 1,
                               __ATOMIC_ACQ_REL);
        if (menger_kv_budget_peek(4096, err, sizeof err) != 0)
            __atomic_add_fetch(&g_budget_test_errors, 1,
                               __ATOMIC_ACQ_REL);
        if (menger_kv_budget_peek(2ull << 30, err, sizeof err) == 0)
            __atomic_add_fetch(&g_budget_test_errors, 1,
                               __ATOMIC_ACQ_REL);
        if (i == 0 && menger_kv_release(UINT64_MAX / 2) == 0)
            __atomic_add_fetch(&g_budget_test_errors, 1,
                               __ATOMIC_ACQ_REL);
        if (menger_kv_release(4096) != 0)
            __atomic_add_fetch(&g_budget_test_errors, 1,
                               __ATOMIC_ACQ_REL);
    }
    return NULL;
}
static int g_budget_race_won[8];
static void *budget_race(void *arg) {
    long idx = (long)arg;
    char err[256];
    while (!__atomic_load_n(&g_budget_test_go, __ATOMIC_ACQUIRE)) { }
    g_budget_race_won[idx] =
        menger_kv_reserve(16384, err, sizeof err) == 0;
    return NULL;
}

static void test_budget_mutex_concurrency(void) {
    char path[] = "/tmp/menger-meminfo-conc-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0, "budget concurrency: write fake meminfo");
    if (fd < 0) return;
    const char *ample = "MemTotal: 2097152 kB\n"
                        "MemAvailable: 1048576 kB\n";
    if (write(fd, ample, strlen(ample)) < 0)
        CHECK(0, "budget concurrency: meminfo body");
    close(fd);
    setenv("COLI_MENGER_MEMINFO", path, 1);
    setenv("COLI_MENGER_RESERVE_BYTES", "0", 1);
    char err[512];
    CHECK(g_menger_kv_reserved == 0 &&
          menger_kv_reserve(1000, err, sizeof err) == 0,
          "budget concurrency: base reservation prices the epoch");
    pthread_t threads[8];
    g_budget_test_errors = 0;
    g_budget_test_go = 0;
    for (long i = 0; i < 8; i++)
        pthread_create(&threads[i], NULL, budget_hammer, (void *)i);
    __atomic_store_n(&g_budget_test_go, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < 8; i++) pthread_join(threads[i], NULL);
    CHECK(g_budget_test_errors == 0,
          "budget concurrency: 8x2000 reserve/peek/release clean");
    CHECK(g_menger_kv_reserved == 1000,
          "budget concurrency: counter back to the base exactly");
    CHECK(menger_kv_release(1000) == 0 && g_menger_kv_reserved == 0,
          "budget concurrency: epoch emptied");

    /* scarce race: 64 KiB available, 8 racers for 16 KiB each --
     * exactly four reservations stand, a further byte peeks
     * refused, and releasing the winners empties the epoch */
    FILE *f = fopen(path, "wb");
    if (f) {
        fputs("MemTotal: 2097152 kB\nMemAvailable: 64 kB\n", f);
        fclose(f);
    }
    g_budget_test_go = 0;
    memset(g_budget_race_won, 0, sizeof g_budget_race_won);
    for (long i = 0; i < 8; i++)
        pthread_create(&threads[i], NULL, budget_race, (void *)i);
    __atomic_store_n(&g_budget_test_go, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < 8; i++) pthread_join(threads[i], NULL);
    int won = 0;
    for (int i = 0; i < 8; i++) won += g_budget_race_won[i];
    CHECK(won == 4 && g_menger_kv_reserved == 65536,
          "budget concurrency: scarce race admits exactly four");
    CHECK(menger_kv_budget_peek(1, err, sizeof err) != 0,
          "budget concurrency: full budget peeks refused");
    for (int i = 0; i < won; i++) menger_kv_release(16384);
    CHECK(g_menger_kv_reserved == 0,
          "budget concurrency: winners released, epoch empty");
    unsetenv("COLI_MENGER_MEMINFO");
    unsetenv("COLI_MENGER_RESERVE_BYTES");
    unlink(path);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <q30p-dir>\n", argv[0]);
        return 2;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char *dir = argv[1];
    char error[512];
    test_resident_stamp();
    CHECK(coli_qwen36_segment_adapter_register() == 0, "register segment");
    CHECK(coli_qwen36_edge_adapter_register() == 0, "register edge");

    ColiSegmentEngineOptions sopts = {
        .struct_size = sizeof(sopts), .model_dir = dir,
        .layer_begin = 0, .layer_end = 1, .context_tokens = 16,
    };
    ColiEdgeEngineOptions eopts = {
        .struct_size = sizeof(eopts), .model_dir = dir,
    };

    /* malformed COLI_MENGER: clean error return in both opens */
    setenv("COLI_MENGER", "2", 1);
    ColiSegmentEngine *seg = NULL;
    error[0] = 0;
    CHECK(coli_segment_engine_open("qwen36", &sopts, &seg,
                                   error, sizeof(error)) != 0 && !seg &&
          strstr(error, "COLI_MENGER"),
          "segment open refuses COLI_MENGER=2 cleanly");
    ColiEdgeEngine *edge = NULL;
    error[0] = 0;
    CHECK(coli_edge_engine_open("qwen36", &eopts, &edge,
                                error, sizeof(error)) != 0 && !edge &&
          strstr(error, "COLI_MENGER"),
          "edge open refuses COLI_MENGER=2 cleanly");
    unsetenv("COLI_MENGER");

    /* Edge: no Q30P expert source wired -> clean refusal, host alive */
    error[0] = 0;
    CHECK(coli_edge_engine_open("qwen36", &eopts, &edge,
                                error, sizeof(error)) != 0 && !edge &&
          strstr(error, "Menger Q30P"),
          "edge open refuses Menger dir cleanly");

    /* Corrupt nonexpert: identity refusal is an error return, host
     * alive (the valid open below is the proof). Header length past
     * EOF, restored byte-exact afterwards. */
    {
        char path[1024];
        snprintf(path, sizeof path, "%s/nonexpert.safetensors", dir);
        FILE *f = fopen(path, "r+b");
        CHECK(f != NULL, "open nonexpert for corruption");
        uint8_t orig[8];
        if (f) {
            if (fread(orig, 1, 8, f) != 8) CHECK(0, "read header length");
            uint64_t huge = 1ull << 40;
            fseek(f, 0, SEEK_SET);
            if (fwrite(&huge, 8, 1, f) != 1) CHECK(0, "write huge header");
            fclose(f);
        }
        error[0] = 0;
        CHECK(coli_segment_engine_open("qwen36", &sopts, &seg,
                                       error, sizeof(error)) != 0 && !seg &&
              strstr(error, "cache identity"),
              "segment open refuses corrupt nonexpert cleanly");
        printf("segment corrupt-nonexpert error: %s\n", error);
        f = fopen(path, "r+b");
        if (f) {
            if (fwrite(orig, 1, 8, f) != 8) CHECK(0, "restore header");
            fclose(f);
        }
    }

    /* gguf.json beside manifest+nonexpert: identity refusal, error
     * return (main() refuses it before its GGUF branch). */
    {
        char path[1024];
        snprintf(path, sizeof path, "%s/gguf.json", dir);
        FILE *f = fopen(path, "wb");
        CHECK(f != NULL, "write gguf.json");
        if (f) { fputs("{\"gguf\":\"model.gguf\"}", f); fclose(f); }
        error[0] = 0;
        CHECK(coli_segment_engine_open("qwen36", &sopts, &seg,
                                       error, sizeof(error)) != 0 && !seg &&
              strstr(error, "gguf.json"),
              "segment open refuses gguf.json cleanly");
        printf("segment gguf.json error: %s\n", error);
        unlink(path);
    }

    /* Corrupt config.json / qwen36_meta.json: the guarded
     * preliminary load returns the refusal instead of exit(1) in
     * the host. Original bytes restored after each; the valid open
     * below is the host-alive proof. Edge gets the same guarded
     * load once Menger detection is forced off (with it on, Edge
     * refuses the directory before config). */
    {
        static const char *names[2] = {"config.json", "qwen36_meta.json"};
        static const char *needles[2] = {"config.json", "qwen36_meta.json"};
        for (int i = 0; i < 2; i++) {
            char path[1024];
            snprintf(path, sizeof path, "%s/%s", dir, names[i]);
            FILE *f = fopen(path, "rb");
            CHECK(f != NULL, "open config/meta for corruption");
            static char orig[65536];
            size_t orig_len = f ? fread(orig, 1, sizeof orig, f) : 0;
            if (f) fclose(f);
            f = fopen(path, "wb");
            if (f) { fputs("{not json", f); fclose(f); }
            error[0] = 0;
            char msg[128];
            snprintf(msg, sizeof msg,
                     "segment open refuses corrupt %s cleanly", names[i]);
            CHECK(coli_segment_engine_open("qwen36", &sopts, &seg,
                                           error, sizeof(error)) != 0 &&
                  !seg && strstr(error, needles[i]), msg);
            printf("segment corrupt-%s error: %s\n", names[i], error);
            if (i == 0) {
                setenv("COLI_MENGER", "0", 1);
                error[0] = 0;
                CHECK(coli_edge_engine_open("qwen36", &eopts, &edge,
                                            error, sizeof(error)) != 0 &&
                      !edge && strstr(error, "config.json"),
                      "edge open refuses corrupt config.json cleanly");
                printf("edge corrupt-config error: %s\n", error);
                unsetenv("COLI_MENGER");
            }
            f = fopen(path, "wb");
            if (f) { fwrite(orig, 1, orig_len, f); fclose(f); }
        }
    }

    /* Named canonical.qc: refusal is an error return too. */
    setenv("QWEN_DENSE_CACHE", "/tmp/canonical.qc", 1);
    error[0] = 0;
    CHECK(coli_segment_engine_open("qwen36", &sopts, &seg,
                                   error, sizeof(error)) != 0 && !seg &&
          strstr(error, "QWEN_DENSE_CACHE"),
          "segment open refuses QWEN_DENSE_CACHE cleanly");
    unsetenv("QWEN_DENSE_CACHE");

    /* Named experts.qc likewise. */
    setenv("QWEN36_EXPERTS_QC", "/tmp/experts.qc", 1);
    error[0] = 0;
    CHECK(coli_segment_engine_open("qwen36", &sopts, &seg,
                                   error, sizeof(error)) != 0 && !seg &&
          strstr(error, "QWEN36_EXPERTS_QC"),
          "segment open refuses QWEN36_EXPERTS_QC cleanly");
    unsetenv("QWEN36_EXPERTS_QC");

    /* B1.4: context 1025 refuses before the model loads; a
     * Q36_MAXT past the pilot ceiling refuses at open too. */
    {
        ColiSegmentEngineOptions big = sopts;
        big.context_tokens = 1025;
        error[0] = 0;
        CHECK(coli_segment_engine_open("qwen36", &big, &seg,
                                       error, sizeof(error)) != 0 &&
              !seg && strstr(error, "pilot ceiling of 1024"),
              "segment open refuses context 1025 cleanly");
        printf("segment context-1025 error: %s\n", error);
        setenv("Q36_MAXT", "1025", 1);
        error[0] = 0;
        CHECK(coli_segment_engine_open("qwen36", &sopts, &seg,
                                       error, sizeof(error)) != 0 &&
              !seg && strstr(error, "Q36_MAXT"),
              "segment open refuses Q36_MAXT=1025 cleanly");
        unsetenv("Q36_MAXT");
    }

    /* Segment: opens, and g_expert_gs is the slot's group layout */
    g_expert_gs = 0;   /* prove model_init_range sets it, not main */
    error[0] = 0;
    int rc = coli_segment_engine_open("qwen36", &sopts, &seg,
                                      error, sizeof(error));
    CHECK(rc == 0 && seg != NULL, "segment open on Menger dir");
    if (rc != 0) printf("  error: %s\n", error);
    CHECK(g_expert_gs == 128, "g_expert_gs == 128 after segment open");
    if (seg) {
        ColiSegmentCapabilities cap = {.struct_size = sizeof(cap)};
        CHECK(coli_segment_engine_capabilities(seg, &cap,
                                               error, sizeof(error)) == 0 &&
              cap.state_width == 128 && cap.num_layers == 48 &&
              cap.max_context_tokens == 1024,
              "segment capabilities state_width 128, 48 layers, "
              "max_context 1024");
        ColiSegmentSessionOptions sesopts = {
            .struct_size = sizeof(sesopts), .context_tokens = 16,
        };
        ColiSegmentSession *session = NULL;
        CHECK(coli_segment_session_create(seg, &sesopts, &session,
                                          error, sizeof(error)) == 0 &&
              session != NULL, "segment session create");
        if (session) {
            float input[128], output[128];
            for (int i = 0; i < 128; i++)
                input[i] = 0.01f * (float)((i % 17) - 8);
            memset(output, 0, sizeof(output));
            ColiSegmentRunRequest run = {
                .struct_size = sizeof(run), .rows = 1, .position = 0,
                .input = input, .input_bytes = sizeof(input),
                .output = output, .output_bytes = sizeof(output),
            };
            error[0] = 0;
            rc = coli_segment_run(session, &run, error, sizeof(error));
            CHECK(rc == 0, "segment run one row through layer 0");
            if (rc != 0) printf("  error: %s\n", error);
            double sum = 0.0;
            int finite = 1;
            for (int i = 0; i < 128; i++) {
                if (!isfinite(output[i])) finite = 0;
                sum += output[i];
            }
            CHECK(finite, "segment output finite");
            printf("segment layer0 output sum %.9g first %.9g\n",
                   sum, (double)output[0]);
            coli_segment_session_destroy(session);
        }
        CHECK(coli_segment_engine_close(seg, error, sizeof(error)) == 0,
              "segment close");
    }

    /* B1.4 KV budget: a fake meminfo with nothing available
     * refuses the open cleanly (scratch reservation); with the
     * fake gone the budget epoch re-prices and the open succeeds
     * again -- host alive throughout. */
    {
        char path[] = "/tmp/menger-meminfo-XXXXXX";
        int fd = mkstemp(path);
        CHECK(fd >= 0, "write fake meminfo");
        if (fd >= 0) {
            const char *text = "MemTotal: 32768000 kB\n"
                               "MemAvailable: 1024 kB\n";
            if (write(fd, text, strlen(text)) < 0)
                CHECK(0, "write fake meminfo body");
            close(fd);
        }
        setenv("COLI_MENGER_MEMINFO", path, 1);
        setenv("COLI_MENGER_RESERVE_BYTES", "0", 1);
        error[0] = 0;
        CHECK(coli_segment_engine_open("qwen36", &sopts, &seg,
                                       error, sizeof(error)) != 0 &&
              !seg && (strstr(error, "KV budget exceeded") ||
                       strstr(error, "expert cache room")),
              "segment open refuses over KV budget cleanly");
        printf("segment kv-budget error: %s\n", error);
        /* Stale peek: the refused open reserved nothing, so
         * rewriting the SAME meminfo file ample and reopening
         * with the hook still set must re-price the epoch --
         * the old key-matched cache kept the tiny total. */
        {
            FILE *f = fopen(path, "wb");
            if (f) {
                fputs("MemTotal: 32768000 kB\n"
                      "MemAvailable: 16777216 kB\n", f);
                fclose(f);
            }
            error[0] = 0;
            CHECK(coli_segment_engine_open("qwen36", &sopts, &seg,
                                           error, sizeof(error)) == 0 &&
                  seg != NULL,
                  "segment open re-prices a stale peek (reserved==0)");
            if (seg)
                CHECK(coli_segment_engine_close(seg, error,
                                                sizeof(error)) == 0,
                      "segment close after stale-peek re-price");
            seg = NULL;
        }
        unsetenv("COLI_MENGER_MEMINFO");
        unsetenv("COLI_MENGER_RESERVE_BYTES");
        unlink(path);
        error[0] = 0;
        CHECK(coli_segment_engine_open("qwen36", &sopts, &seg,
                                       error, sizeof(error)) == 0 &&
              seg != NULL,
              "segment open succeeds after budget epoch re-prices");
        if (seg)
            CHECK(coli_segment_engine_close(seg, error,
                                            sizeof(error)) == 0,
                  "segment close after re-price");
    }
    /* Budget accounting, direct: over-release is fail-closed and
     * a peek with nothing reserved re-prices. */
    {
        char berr[512];
        CHECK(menger_kv_reserve(1000, berr, sizeof berr) == 0,
              "budget reserve for release check");
        CHECK(menger_kv_release(1001) != 0 &&
              g_menger_kv_reserved == 1000,
              "over-release keeps the reservation (fail-closed)");
        CHECK(menger_kv_release(1000) == 0 &&
              g_menger_kv_reserved == 0,
              "exact release empties the epoch");
    }
    /* B1.4 re-review: ensure_kv growth rollback under fault
     * injection at every allocation ordinal, and the budget
     * mutex under concurrent reserve/release/peek. */
    test_ensure_kv_fault_injection();
    test_budget_mutex_concurrency();
    if (fails) { printf("%d FAILURES\n", fails); return 1; }
    printf("all menger_q30_segment tests passed\n");
    return 0;
}
