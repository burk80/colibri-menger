/* B1.2 adapter: synthetic Q30P package -> slot buffers.
 * Slot content must equal direct A2 q30p_load_level unpacking at every
 * level, bytes read must equal header + prefix theory, q0 reads/opens
 * nothing, wrong geometry/group/layer and corrupt files are rejected,
 * and detection needs manifest.json AND nonexpert.safetensors. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include "../menger_q30_slot.h"

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL %s\n", msg); fails++; } } while (0)

/* Real Qwen30 expert geometry: hidden 2048 would make the fixture
 * 4.7 MB; hidden 128 keeps group=128 and inter=768 exact. */
#define HIDDEN 128
#define INTER 768
#define GROUP 128
#define NCODES (INTER * HIDDEN)              /* per matrix */
#define NSCALES_GU (INTER * (HIDDEN / GROUP))
#define NSCALES_D (HIDDEN * (INTER / GROUP))

static int8_t orig[3][NCODES];
static float orig_scales[3][NSCALES_GU > NSCALES_D ? NSCALES_GU : NSCALES_D];

static void put16(uint8_t **p, uint16_t v) { (*p)[0]=v; (*p)[1]=v>>8; *p+=2; }
static void put32(uint8_t **p, uint32_t v) { (*p)[0]=v; (*p)[1]=v>>8; (*p)[2]=v>>16; (*p)[3]=v>>24; *p+=4; }

static size_t build_package(uint8_t *buf, uint32_t layer, uint32_t expert,
                            int group, int rows0) {
    static const int ROWS[3] = {INTER, INTER, HIDDEN};
    static const int COLS[3] = {HIDDEN, HIDDEN, INTER};
    uint8_t *p = buf;
    memcpy(p, "Q30P", 4); p += 4;
    put16(&p, 1); put16(&p, (uint16_t)group); put32(&p, layer); put32(&p, expert);
    for (int m = 0; m < 3; m++) {
        int rows = (m == 0 && rows0 > 0) ? rows0 : ROWS[m], cols = COLS[m];
        int n = rows * cols, ns = n / group;
        put32(&p, (uint32_t)rows); put32(&p, (uint32_t)cols);
        for (int i = 0; i < ns; i++) {
            orig_scales[m][i] = 0.0005f * (float)(i + 1);
            memcpy(p, &orig_scales[m][i], 4); p += 4;
        }
        for (int i = 0; i < n; i++)
            orig[m][i] = (int8_t)(((i * 37 + m * 91) % 255) - 127);
        for (int plane = 0; plane < 4; plane++)
            for (int i = 0; i < n / 4; i++) {
                uint8_t byte = 0;
                for (int k = 0; k < 4; k++) {
                    int code = orig[m][i * 4 + k] + 128;
                    byte |= (uint8_t)(((code >> (6 - 2 * plane)) & 3) << (6 - 2 * k));
                }
                *p++ = byte;
            }
    }
    return (size_t)(p - buf);
}

static int write_file(const char *path, const uint8_t *buf, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fwrite(buf, 1, len, f) == len;
    fclose(f);
    return ok ? 0 : -1;
}

int main(void) {
    char dir[512];
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/q30slot-test-XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) { printf("FAIL mkdtemp %s\n", dir); return 1; }
    char path[1024];

    /* detection: neither file -> off; manifest alone -> off; both -> on */
    CHECK(menger_q30_detect(dir) == 0, "detect empty dir off");
    snprintf(path, sizeof path, "%s/manifest.json", dir);
    CHECK(write_file(path, (const uint8_t *)"{}", 2) == 0, "write manifest");
    CHECK(menger_q30_detect(dir) == 0, "manifest alone is not Menger");
    snprintf(path, sizeof path, "%s/nonexpert.safetensors", dir);
    CHECK(write_file(path, (const uint8_t *)"x", 1) == 0, "write nonexpert");
    CHECK(menger_q30_detect(dir) == 1, "manifest+nonexpert is Menger");
    CHECK(menger_q30_detect(NULL) == 0 && menger_q30_detect("") == 0, "detect null/empty");

    /* env level parsing: default 8, exact levels, loud -1 otherwise */
    CHECK(menger_q30_bits_parse(NULL) == 8, "bits default 8");
    CHECK(menger_q30_bits_parse("") == 8, "bits empty 8");
    CHECK(menger_q30_bits_parse("0") == 0 && menger_q30_bits_parse("2") == 2 &&
          menger_q30_bits_parse("4") == 4 && menger_q30_bits_parse("6") == 6 &&
          menger_q30_bits_parse("8") == 8, "bits levels");
    CHECK(menger_q30_bits_parse("3") == -1 && menger_q30_bits_parse("q4") == -1 &&
          menger_q30_bits_parse("44") == -1 && menger_q30_bits_parse("-2") == -1,
          "bits invalid rejected");

    static uint8_t buf[400000];
    size_t len = build_package(buf, 5, 17, GROUP, 0);
    char pkg[1024];
    snprintf(pkg, sizeof pkg, "%s/layer05-expert017.q30p", dir);
    CHECK(write_file(pkg, buf, len) == 0, "write package");

    static int8_t slot_g[NCODES], slot_u[NCODES], slot_d[NCODES];
    static float slot_gs[NSCALES_GU], slot_us[NSCALES_GU], slot_ds[NSCALES_D];
    static int8_t ref[3][NCODES];
    static float ref_scales[3][NSCALES_GU > NSCALES_D ? NSCALES_GU : NSCALES_D];

    for (int bits = 2; bits <= 8; bits += 2) {
        char err[256] = "";
        uint64_t br = 0;
        memset(slot_g, 0x55, NCODES); memset(slot_gs, 0x55, sizeof slot_gs);
        int rc = menger_q30_load_slot(dir, bits, 5, 17, HIDDEN, INTER, GROUP,
                                      slot_g, slot_u, slot_d,
                                      slot_gs, slot_us, slot_ds,
                                      &br, err, sizeof err);
        CHECK(rc == 0, "slot load ok");
        if (rc != 0) printf("  bits=%d err=%s\n", bits, err);

        /* reference: direct A2 unpack of the same package */
        int fd = open(pkg, O_RDONLY);
        struct stat st; fstat(fd, &st);
        Q30pHeader h; uint64_t rbr = 0;
        CHECK(q30p_parse_header(fd, (uint64_t)st.st_size, 5, 17, &h, &rbr) == 0,
              "ref parse");
        int8_t *rcodes[3] = {ref[0], ref[1], ref[2]};
        float *rscales[3] = {ref_scales[0], ref_scales[1], ref_scales[2]};
        static uint8_t scratch[65536];
        CHECK(q30p_load_level(fd, &h, bits, rcodes, rscales,
                              scratch, sizeof scratch, &rbr) == 0, "ref load");
        close(fd);
        CHECK(memcmp(slot_g, ref[0], NCODES) == 0 &&
              memcmp(slot_u, ref[1], NCODES) == 0 &&
              memcmp(slot_d, ref[2], NCODES) == 0, "slot codes == A2 unpack");
        CHECK(memcmp(slot_gs, ref_scales[0], NSCALES_GU * sizeof(float)) == 0 &&
              memcmp(slot_us, ref_scales[1], NSCALES_GU * sizeof(float)) == 0 &&
              memcmp(slot_ds, ref_scales[2], NSCALES_D * sizeof(float)) == 0,
              "slot scales == A2 unpack");
        CHECK(br == rbr, "adapter bytes == A2 bytes");
        CHECK(br == MENGER_Q30_HEADER_READ + q30p_level_bytes(&h, bits),
              "bytes == header + prefix theory");
        printf("q%d: %llu bytes read (file %zu)\n", bits,
               (unsigned long long)br, len);
        if (bits < 8) CHECK(br < len, "prefix reads less than whole file");
    }

    /* q0: zeroed slot, 0 bytes, package file not even opened */
    {
        char err[256] = ""; uint64_t br = 99;
        memset(slot_g, 0x55, NCODES); memset(slot_ds, 0x55, sizeof slot_ds);
        int rc = menger_q30_load_slot(dir, 0, 9, 99, HIDDEN, INTER, GROUP,
                                      slot_g, slot_u, slot_d,
                                      slot_gs, slot_us, slot_ds,
                                      &br, err, sizeof err);
        CHECK(rc == 0 && br == 0, "q0 zero bytes, missing package ok");
        int zero = 1;
        for (int i = 0; i < NCODES; i++) if (slot_g[i] || slot_u[i] || slot_d[i]) zero = 0;
        for (int i = 0; i < NSCALES_D; i++) if (slot_ds[i] != 0.f) zero = 0;
        CHECK(zero, "q0 slot zeroed");
    }

    /* rejections: missing package, wrong layer/expert, bad bits/geometry */
    {
        char err[256]; uint64_t br;
        CHECK(menger_q30_load_slot(dir, 4, 5, 18, HIDDEN, INTER, GROUP,
              slot_g, slot_u, slot_d, slot_gs, slot_us, slot_ds,
              &br, err, sizeof err) != 0 && err[0], "missing package rejected");
        CHECK(menger_q30_load_slot(dir, 3, 5, 17, HIDDEN, INTER, GROUP,
              slot_g, slot_u, slot_d, slot_gs, slot_us, slot_ds,
              &br, err, sizeof err) != 0, "bits=3 rejected");
        CHECK(menger_q30_load_slot(dir, 4, 5, 17, HIDDEN, INTER, 64,
              slot_g, slot_u, slot_d, slot_gs, slot_us, slot_ds,
              &br, err, sizeof err) != 0, "group 64 vs package 128 rejected");
        CHECK(menger_q30_load_slot(dir, 4, 5, 17, 256, INTER, GROUP,
              slot_g, slot_u, slot_d, slot_gs, slot_us, slot_ds,
              &br, err, sizeof err) != 0, "hidden mismatch rejected");
        /* the adapter itself refuses a group that would truncate in the
         * uint16 header compare (65664 -> 128) or is not a power of two,
         * without relying on the caller's meta guard */
        err[0] = 0;
        CHECK(menger_q30_load_slot(dir, 4, 5, 17, HIDDEN, INTER, 65664,
              slot_g, slot_u, slot_d, slot_gs, slot_us, slot_ds,
              &br, err, sizeof err) != 0 && err[0],
              "group 65664 (>65535, truncates to 128) rejected");
        CHECK(menger_q30_load_slot(dir, 4, 5, 17, 192, 192, 96,
              slot_g, slot_u, slot_d, slot_gs, slot_us, slot_ds,
              &br, err, sizeof err) != 0,
              "group 96 (not power of two) rejected");
        CHECK(menger_q30_load_slot(dir, 0, 5, 17, HIDDEN, INTER, 65664,
              slot_g, slot_u, slot_d, slot_gs, slot_us, slot_ds,
              &br, err, sizeof err) != 0,
              "q0 with truncating group rejected too");
    }
    /* package whose header lies about layer (file name layer05, header 6) */
    {
        size_t l2 = build_package(buf, 6, 17, GROUP, 0);
        CHECK(write_file(pkg, buf, l2) == 0, "rewrite lying package");
        char err[256]; uint64_t br;
        CHECK(menger_q30_load_slot(dir, 4, 5, 17, HIDDEN, INTER, GROUP,
              slot_g, slot_u, slot_d, slot_gs, slot_us, slot_ds,
              &br, err, sizeof err) != 0, "header layer mismatch rejected");
    }
    /* truncated package */
    {
        size_t l3 = build_package(buf, 5, 17, GROUP, 0);
        CHECK(write_file(pkg, buf, l3 - 10) == 0, "write truncated");
        char err[256]; uint64_t br;
        CHECK(menger_q30_load_slot(dir, 4, 5, 17, HIDDEN, INTER, GROUP,
              slot_g, slot_u, slot_d, slot_gs, slot_us, slot_ds,
              &br, err, sizeof err) != 0, "truncated rejected");
    }

    snprintf(path, sizeof path, "%s/manifest.json", dir); unlink(path);
    snprintf(path, sizeof path, "%s/nonexpert.safetensors", dir); unlink(path);
    unlink(pkg); rmdir(dir);
    if (fails) { printf("%d FAILURES\n", fails); return 1; }
    printf("all menger_q30_slot tests passed\n");
    return 0;
}
