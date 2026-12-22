/* B2.2 q0-skip without renormalisation.
 *
 * A hand-built Model (hidden 128, inter 768, group 128, one layer,
 * experts 0..1, topk 2) runs the real moe_ex with logits_in pinning
 * both experts. menger_level_of sets expert 0 to q4 and expert 1 to
 * q0: expert 1 must be SKIPPED -- not fetched, not computed -- and
 * the router weights, renormalised over the full top-k before the
 * skip, must NOT be renormalised again over the survivor.
 *
 * Proof shape (checklist B2.2): the output equals the reference
 * val0 * FFN_q4(expert0, x) with val0 the full-topk-renormalised
 * weight, and differs measurably from the renormalise-after-skip
 * variant (val0' = 1). With E=2/topk=2 the softmax weights already
 * sum to 1, so the post-skip renorm variant is exactly val0'=1:
 * the two references differ by the factor 1/val0, far above float
 * noise. Also: fixed COLI_MENGER_BITS=0 skips every routed expert
 * (output exactly zero from the routed branch), and the skip
 * counter counts every skip.
 *
 * Build (from c/):
 *   cc -O1 -fopenmp -Wall -Wextra -Werror -Wno-unused-parameter \
 *      -Wno-misleading-indentation -Wno-unused-function \
 *      -Wno-unused-variable -include pthread.h -DQWEN36_NO_MAIN \
 *      tests/test_menger_q0_skip.c qwen36_tier.c qwen36_qpack.c \
 *      -o /tmp/test_menger_q0_skip -lm -lpthread -ldl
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

int main(void) {
    const char *tmp = getenv("TMPDIR");
    static char dir[512];
    snprintf(dir, sizeof dir, "%s/q30skip-test-XXXXXX",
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

    static Model model;
    memset(&model, 0, sizeof model);
    model.c.menger_q30p = 1;
    model.c.menger_bits = 4;
    model.c.hidden = HIDDEN;
    model.c.inter = INTER;
    model.c.expert_gs = GROUP;
    model.c.n_layers = 1;
    model.c.n_experts = 2;
    model.c.topk = 2;
    model.c.norm_topk = 1;
    model.menger_dir = strdup(dir);
    model.cache = calloc(1, sizeof(LCache));
    model.cache[0].cap = 2;
    model.cache[0].slots = calloc(2, sizeof(Slot));
    for (int i = 0; i < 2; i++) model.cache[0].slots[i].menger_bits = -1;
    model.cache[0].slot_by_expert = malloc(2 * sizeof(int));
    model.cache[0].slot_by_expert[0] = model.cache[0].slot_by_expert[1] = -1;
    model.is_pinned = calloc(2, 1);
    model.is_queued = calloc(2, 1);

    /* deterministic input row */
    float x[HIDDEN];
    for (int i = 0; i < HIDDEN; i++)
        x[i] = 0.01f * (float)((i * 37) % 11) - 0.05f;

    /* reference: expert 0's q4 FFN on x, from its published slot */
    Slot *s0 = NULL;
    expert_fetch_bits(&model, 0, 0, 4, &s0, 0, NULL);
    float *g = falloc(INTER), *u = falloc(INTER), *hh = falloc(HIDDEN);
    matmul_qe(g, x, s0->g, s0->gs, HIDDEN, INTER);
    matmul_qe(u, x, s0->u, s0->us, HIDDEN, INTER);
    for (int i = 0; i < INTER; i++) { float gv = g[i]; g[i] = (gv / (1.f + expf(-gv))) * u[i]; }
    matmul_qd(hh, g, s0->d, s0->ds, INTER, HIDDEN);

    /* router: logits (2,1) -> softmax (0.731059, 0.268941); topk=2
     * renormalisation over both is the identity here, so the
     * no-renorm-after-skip reference weight is 0.731059 and the
     * renorm-after-skip variant would use exactly 1. */
    const float p0 = 1.0f / (1.0f + expf(-1.0f));
    float logits_in[2] = {2.0f, 1.0f};
    static Layer layer;
    memset(&layer, 0, sizeof layer);
    float out[HIDDEN];

    int levels[2] = {4, 0};
    model.menger_level_of = levels;
    uint64_t skips0 = model.menger_q0_skips;
    uint64_t bytes0 = model.menger_fetch_bytes;
    moe_ex(&model, &layer, 0, x, 1, out, logits_in, 1);
    double max_ref = 0, max_renorm = 0;
    for (int d = 0; d < HIDDEN; d++) {
        double ref = (double)p0 * hh[d];
        double ren = (double)hh[d];
        double dr = fabs((double)out[d] - ref), dn = fabs((double)out[d] - ren);
        if (dr > max_ref) max_ref = dr;
        if (dn > max_renorm) max_renorm = dn;
    }
    printf("q0-skip: max|out - no-renorm ref|=%.3g  "
           "max|out - renorm variant|=%.3g  skips=%llu\n",
           max_ref, max_renorm,
           (unsigned long long)(model.menger_q0_skips - skips0));
    /* hh magnitudes are ~1e3 here, so the no-renorm match is judged
     * relatively: float noise ~1e-4 absolute vs a renorm gap ~1e3. */
    CHECK(max_ref < 1e-3 && max_ref * 1000.0 < max_renorm,
          "q0 expert skipped, weights NOT renormalised");
    CHECK(max_renorm > 1e-3, "renormalise-after-skip variant does NOT match");
    CHECK(model.menger_q0_skips - skips0 == 1, "skip counter counts the q0 expert");
    CHECK(model.menger_fetch_bytes == bytes0,
          "the skipped expert was never fetched (0 IO for it)");
    pthread_mutex_lock(&g_pilot_mx);
    Slot *e1 = slot_indexed(&model, 0, 1);
    pthread_mutex_unlock(&g_pilot_mx);
    CHECK(e1 == NULL, "the skipped expert is not resident afterwards");

    /* fixed q0 for the whole model: every routed expert skipped */
    model.menger_level_of = NULL;
    model.c.menger_bits = 0;
    skips0 = model.menger_q0_skips;
    moe_ex(&model, &layer, 0, x, 1, out, logits_in, 1);
    int zero = 1;
    for (int d = 0; d < HIDDEN; d++) if (out[d] != 0.f) zero = 0;
    CHECK(zero && model.menger_q0_skips - skips0 == 2,
          "fixed q0 skips all routed experts, routed output exactly zero");
    model.c.menger_bits = 4;

    for (int e = 0; e < 2; e++) {
        char path[1024];
        snprintf(path, sizeof path, "%s/layer00-expert%03d.q30p", dir, e);
        unlink(path);
    }
    rmdir(dir);
    if (fails) { printf("%d FAILURES\n", fails); return 1; }
    printf("all menger_q0_skip tests passed\n");
    return 0;
}
