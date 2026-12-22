/* B2.1 byte-priced expert cache: slot bits/bytes + expert_fetch_bits.
 *
 * Synthetic Q30P packages (hidden 128, inter 768, group 128, one
 * layer, experts 0..1) in a temp dir; a hand-built Model with a
 * 2-slot cache drives the real expert_fetch_bits. Proof shape from
 * the checklist: delta upgrade reads exactly header + missing-plane
 * bytes (no re-read of resident planes/scales), q2->q6 slot content
 * equals a direct q6 load, a higher resident level serves a lower
 * request with 0 IO and unchanged content, q0 zoom-out is exact
 * with 0 IO, q0->level full-loads (no scales to delta from), an
 * upgrade waits while the slot is busy-held, and the default
 * expert_fetch wrapper still serves the fixed COLI_MENGER_BITS
 * level. Also the B2.1 NOSTREAM smallfix: print_decoded_to writes
 * the generated text to the caller's stream (stderr in the
 * non-stream branch), not always stdout.
 *
 * Build (from c/):
 *   cc -O1 -fopenmp -Wall -Wextra -Werror -Wno-unused-parameter \
 *      -Wno-misleading-indentation -Wno-unused-function \
 *      -Wno-unused-variable -include pthread.h -DQWEN36_NO_MAIN \
 *      tests/test_menger_q30_cache.c qwen36_tier.c qwen36_qpack.c \
 *      -o /tmp/test_menger_q30_cache -lm -lpthread -ldl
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
#define NCODES (INTER * HIDDEN)
#define NSCALES (INTER * (HIDDEN / GROUP))   /* gate/up; down is equal here */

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

static int8_t ref_g[NCODES], ref_u[NCODES], ref_d[NCODES];
static float ref_gs[NSCALES], ref_us[NSCALES], ref_ds[NSCALES];

static void load_ref(const char *dir, int bits, int eid) {
    char err[256]; uint64_t br = 0;
    int rc = menger_q30_load_slot(dir, bits, 0, eid, HIDDEN, INTER, GROUP,
                                  ref_g, ref_u, ref_d,
                                  ref_gs, ref_us, ref_ds,
                                  &br, err, sizeof err);
    if (rc != 0) { printf("FAIL ref load q%d: %s\n", bits, err); fails++; }
}

static int slot_eq_ref(const Slot *s) {
    return memcmp(s->g, ref_g, NCODES) == 0 &&
           memcmp(s->u, ref_u, NCODES) == 0 &&
           memcmp(s->d, ref_d, NCODES) == 0 &&
           memcmp(s->gs, ref_gs, NSCALES * sizeof(float)) == 0 &&
           memcmp(s->us, ref_us, NSCALES * sizeof(float)) == 0 &&
           memcmp(s->ds, ref_ds, NSCALES * sizeof(float)) == 0;
}

static Model model;
static char dir[512];

static Slot *fetch(int eid, int bits, uint64_t *br) {
    Slot *s = NULL;
    expert_fetch_bits(&model, 0, eid, bits, &s, 0, br);
    return s;
}

/* Busy-wait proof: an upgrade fetch must not rewrite codes while a
 * holder computes from the slot, and must complete after release. */
static _Atomic int upgrade_done;
static uint64_t upgrade_bytes;
static void *upgrade_thread(void *arg) {
    (void)arg;
    Slot *s = NULL;
    expert_fetch_bits(&model, 0, 0, 8, &s, 0, &upgrade_bytes);
    __atomic_store_n(&upgrade_done, 1, __ATOMIC_RELEASE);
    return NULL;
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/q30cache-test-XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) { printf("FAIL mkdtemp %s\n", dir); return 1; }
    static uint8_t buf[400000];
    for (int e = 0; e < 2; e++) {
        size_t len = build_package(buf, 0, (uint32_t)e);
        char path[1024];
        snprintf(path, sizeof path, "%s/layer00-expert%03d.q30p", dir, e);
        FILE *f = fopen(path, "wb");
        if (!f || fwrite(buf, 1, len, f) != len) {
            printf("FAIL write package %d\n", e); return 1;
        }
        fclose(f);
    }

    memset(&model, 0, sizeof model);
    model.c.menger_q30p = 1;
    model.c.menger_bits = 4;            /* fixed default level */
    model.c.hidden = HIDDEN;
    model.c.inter = INTER;
    model.c.expert_gs = GROUP;
    model.c.n_layers = 1;
    model.c.n_experts = 2;
    model.menger_dir = strdup(dir);
    model.cache = calloc(1, sizeof(LCache));
    model.cache[0].cap = 2;
    model.cache[0].slots = calloc(2, sizeof(Slot));
    for (int i = 0; i < 2; i++) model.cache[0].slots[i].menger_bits = -1;
    model.cache[0].slot_by_expert = malloc(2 * sizeof(int));
    model.cache[0].slot_by_expert[0] = model.cache[0].slot_by_expert[1] = -1;
    model.is_pinned = calloc(2, 1);

    const uint64_t hdr = MENGER_Q30_HEADER_READ;
    uint64_t br = 0;
    Slot *s;

    /* miss at q2: header + prefix, slot priced at q2 */
    s = fetch(0, 2, &br);
    printf("q2 miss: %llu bytes\n", (unsigned long long)br);
    CHECK(br == hdr + menger_q30_level_bytes(HIDDEN, INTER, GROUP, 2),
          "q2 miss reads header+prefix exactly");
    CHECK(s->menger_bits == 2 &&
          s->menger_bytes == menger_q30_level_bytes(HIDDEN, INTER, GROUP, 2),
          "slot carries bits=2 and q2 prefix bytes");
    load_ref(dir, 2, 0);
    CHECK(slot_eq_ref(s), "q2 slot == direct q2 load");

    /* sufficient hit: 0 IO */
    Slot *s2 = fetch(0, 2, &br);
    CHECK(s2 == s && br == 0, "q2 hit reads 0 bytes, same slot");

    /* delta upgrade q2->q6: header + missing planes only */
    s = fetch(0, 6, &br);
    printf("q2->q6 upgrade: %llu bytes (delta planes %llu)\n",
           (unsigned long long)br,
           (unsigned long long)menger_q30_delta_bytes(HIDDEN, INTER, 2, 6));
    CHECK(br == hdr + menger_q30_delta_bytes(HIDDEN, INTER, 2, 6),
          "q2->q6 reads header+delta planes exactly, no resident re-read");
    CHECK(s->menger_bits == 6 &&
          s->menger_bytes == menger_q30_level_bytes(HIDDEN, INTER, GROUP, 6),
          "slot repriced to q6 after upgrade");
    load_ref(dir, 6, 0);
    CHECK(slot_eq_ref(s), "q2->q6 slot == direct q6 load (codes+scales)");
    CHECK(model.menger_upgrades == 1, "upgrade counter counts the delta");

    /* higher resident serves lower request as-is: 0 IO, unchanged */
    s = fetch(0, 4, &br);
    CHECK(br == 0 && s->menger_bits == 6 && slot_eq_ref(s),
          "q4 request on q6 resident: 0 IO, q6 content kept");

    /* q0 zoom-out exact, 0 IO */
    s = fetch(0, 0, &br);
    int zero = 1;
    for (int i = 0; i < NCODES; i++) if (s->g[i] || s->u[i] || s->d[i]) zero = 0;
    for (int i = 0; i < NSCALES; i++)
        if (s->gs[i] != 0.f || s->us[i] != 0.f || s->ds[i] != 0.f) zero = 0;
    CHECK(br == 0 && s->menger_bits == 0 && s->menger_bytes == 0 && zero,
          "q0 zoom-out: 0 IO, zero slot, bits/bytes 0");
    s = fetch(0, 0, &br);
    CHECK(br == 0 && s->menger_bits == 0, "q0 hit reads 0 bytes");

    /* q0 -> q4 cannot delta (no scales): full prefix load */
    s = fetch(0, 4, &br);
    printf("q0->q4 full load: %llu bytes\n", (unsigned long long)br);
    CHECK(br == hdr + menger_q30_level_bytes(HIDDEN, INTER, GROUP, 4),
          "q0->q4 full-loads header+prefix exactly");
    load_ref(dir, 4, 0);
    CHECK(s->menger_bits == 4 && slot_eq_ref(s),
          "q0->q4 slot == direct q4 load");
    CHECK(model.menger_upgrades == 1,
          "q0->q4 full load is not counted as a delta upgrade");

    /* default wrapper: fixed level q4 hit, then fixed q8 upgrade */
    Slot *sw = NULL;
    expert_fetch(&model, 0, 0, &sw, 0);
    CHECK(sw == s && sw->menger_bits == 4,
          "expert_fetch wrapper serves fixed q4 resident");
    model.c.menger_bits = 8;
    expert_fetch(&model, 0, 0, &sw, 0);
    load_ref(dir, 8, 0);
    CHECK(sw->menger_bits == 8 && slot_eq_ref(sw),
          "expert_fetch wrapper at fixed q8 upgrades q4->q8 content");
    model.c.menger_bits = 4;

    /* busy hold blocks an upgrade until release */
    s = fetch(0, 2, &br);               /* q8 resident serves q2 as-is */
    CHECK(br == 0 && s->menger_bits == 8, "q2 request on q8 resident: 0 IO");
    s = fetch(0, 0, &br);               /* zoom to q0, then q2 full load */
    s = fetch(0, 2, &br);
    CHECK(s->menger_bits == 2, "back at q2 for the busy test");
    slot_hold(s);
    pthread_t th;
    __atomic_store_n(&upgrade_done, 0, __ATOMIC_RELEASE);
    if (pthread_create(&th, NULL, upgrade_thread, NULL) != 0) {
        printf("FAIL pthread_create\n"); return 1;
    }
    usleep(150000);
    CHECK(!__atomic_load_n(&upgrade_done, __ATOMIC_ACQUIRE) &&
          s->menger_bits == 2,
          "upgrade waits while slot is busy-held (codes untouched)");
    slot_release(s);
    pthread_join(th, NULL);
    load_ref(dir, 8, 0);
    CHECK(__atomic_load_n(&upgrade_done, __ATOMIC_ACQUIRE) &&
          s->menger_bits == 8 && slot_eq_ref(s) &&
          upgrade_bytes == hdr + menger_q30_delta_bytes(HIDDEN, INTER, 2, 8),
          "upgrade completes after release, header+delta bytes exactly");

    /* second expert loads independently; fetch byte counter is exact */
    uint64_t before = model.menger_fetch_bytes;
    Slot *s1 = fetch(1, 4, &br);
    CHECK(s1 != s && s1->menger_bits == 4 &&
          br == hdr + menger_q30_level_bytes(HIDDEN, INTER, GROUP, 4) &&
          model.menger_fetch_bytes == before + br,
          "expert 1 miss priced; cumulative fetch bytes exact");
    printf("cumulative fetch bytes %llu, upgrades %llu, hits %llu miss %llu\n",
           (unsigned long long)model.menger_fetch_bytes,
           (unsigned long long)model.menger_upgrades,
           (unsigned long long)model.hits,
           (unsigned long long)model.miss);

    /* NOSTREAM smallfix: decoded text goes to the caller's stream */
    build_byte_sym();
    g_tok = calloc(4, sizeof(char *));
    g_tok[1] = strdup("Stockholm");
    g_tok[2] = strdup(",");
    g_tok[3] = strdup("Madrid");
    g_tok_n = 4;
    int ids[3] = {1, 2, 3};
    FILE *tf = tmpfile();
    CHECK(tf != NULL, "tmpfile for decoded text");
    if (tf) {
        fprintf(tf, "Text      : ");
        print_decoded_to(tf, ids, 0, 3);
        fprintf(tf, "\n");
        fflush(tf);
        rewind(tf);
        char line[128] = "";
        if (!fgets(line, sizeof line, tf)) line[0] = 0;
        fclose(tf);
        CHECK(!strcmp(line, "Text      : Stockholm,Madrid\n"),
              "print_decoded_to writes text on the label's stream");
    }

    for (int e = 0; e < 2; e++) {
        char path[1024];
        snprintf(path, sizeof path, "%s/layer00-expert%03d.q30p", dir, e);
        unlink(path);
    }
    rmdir(dir);
    if (fails) { printf("%d FAILURES\n", fails); return 1; }
    printf("all menger_q30_cache tests passed\n");
    return 0;
}
