/* Q30P reader: synthetic package, prefix reads, upgrade, corruption. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include "../menger_q30p.h"

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL %s\n", msg); fails++; } } while (0)

/* gate/up 4x128, down 128x4? cols must divide group=128: use group 4 here.
 * gate/up: 8x16, down: 16x8, group 4. Codes deterministic. */
#define GROUP 4
static const int ROWS[3] = {8, 8, 16}, COLS[3] = {16, 16, 8};
static int8_t orig[3][128];
static float orig_scales[3][32];

static void put16(uint8_t **p, uint16_t v) { (*p)[0]=v; (*p)[1]=v>>8; *p+=2; }
static void put32(uint8_t **p, uint32_t v) { (*p)[0]=v; (*p)[1]=v>>8; (*p)[2]=v>>16; (*p)[3]=v>>24; *p+=4; }

static size_t build_package(uint8_t *buf, uint32_t layer, uint32_t expert) {
    uint8_t *p = buf;
    memcpy(p, "Q30P", 4); p += 4;
    put16(&p, 1); put16(&p, GROUP); put32(&p, layer); put32(&p, expert);
    for (int m = 0; m < 3; m++) {
        int rows = ROWS[m], cols = COLS[m], n = rows * cols;
        int ns = n / GROUP;
        put32(&p, rows); put32(&p, cols);
        for (int i = 0; i < ns; i++) {
            orig_scales[m][i] = 0.001f * (i + 1);
            memcpy(p, &orig_scales[m][i], 4); p += 4;
        }
        for (int i = 0; i < n; i++)
            orig[m][i] = (int8_t)((i * 37 + m * 91) % 255 - 127);
        for (int plane = 0; plane < 4; plane++) {
            for (int i = 0; i < n / 4; i++) {
                uint8_t byte = 0;
                for (int k = 0; k < 4; k++) {
                    int code = orig[m][i * 4 + k] + 128;
                    byte |= (uint8_t)(((code >> (6 - 2 * plane)) & 3) << (6 - 2 * k));
                }
                *p++ = byte;
            }
        }
    }
    return (size_t)(p - buf);
}

static int write_tmp(const uint8_t *buf, size_t len, char *path) {
    const char *tmp = getenv("TMPDIR");
    snprintf(path, 512, "%s/q30p-test-XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    int fd = mkstemp(path);
    if (fd < 0) return -1;
    if (write(fd, buf, len) != (ssize_t)len) { close(fd); return -1; }
    return fd;
}

int main(void) {
    static uint8_t buf[8192];
    size_t len = build_package(buf, 3, 17);
    char path[512];
    int fd = write_tmp(buf, len, path);
    if (fd < 0) { printf("FAIL tmpfile in %s\n", path); return 1; }
    struct stat st; fstat(fd, &st);

    Q30pHeader h; uint64_t br = 0;
    CHECK(q30p_parse_header(fd, st.st_size, 3, 17, &h, &br) == 0, "parse ok");
    CHECK(br == 16 + 3 * 8, "header reads only header+dims");
    CHECK(h.rows[0] == 8 && h.cols[2] == 8 && h.group == GROUP, "dims");
    CHECK(q30p_parse_header(fd, st.st_size, 4, 17, &h, NULL) != 0, "layer mismatch rejected");
    CHECK(q30p_parse_header(fd, st.st_size - 1, 3, 17, &h, NULL) != 0, "truncated rejected");
    CHECK(q30p_parse_header(fd, st.st_size + 1, 3, 17, &h, NULL) != 0, "over-long rejected");
    q30p_parse_header(fd, st.st_size, 3, 17, &h, NULL);

    int8_t codes_buf[3][128]; float scales_buf[3][32];
    int8_t *codes[3] = {codes_buf[0], codes_buf[1], codes_buf[2]};
    float *scales[3] = {scales_buf[0], scales_buf[1], scales_buf[2]};
    uint8_t scratch[16];   /* small scratch: chunked plane reads */

    const int levels[5] = {0, 2, 4, 6, 8};
    int8_t direct[5][3][128];
    for (int li = 0; li < 5; li++) {
        int bits = levels[li];
        br = 0;
        CHECK(q30p_load_level(fd, &h, bits, codes, scales,
                              scratch, sizeof scratch, &br) == 0, "load level");
        CHECK(br == q30p_level_bytes(&h, bits), "prefix bytes exact");
        if (bits == 0) CHECK(br == 0 && codes[0][0] == 0, "q0 reads nothing");
        for (int m = 0; m < 3; m++) {
            memcpy(direct[li][m], codes[m], ROWS[m] * COLS[m]);
            for (int i = 0; i < ROWS[m] * COLS[m]; i++)
                CHECK(codes[m][i] == menger_truncate_i8(orig[m][i], bits),
                      "unpack == truncate semantics");
            if (bits)
                CHECK(memcmp(scales[m], orig_scales[m],
                             h.n_scales[m] * 4) == 0, "scales exact");
        }
    }
    /* upgrade q2 -> q6 reads only the 2 extra planes, equals direct q6 */
    br = 0;
    q30p_load_level(fd, &h, 2, codes, scales, scratch, sizeof scratch, &br);
    br = 0;
    CHECK(q30p_upgrade_level(fd, &h, 2, 6, codes, scratch, sizeof scratch, &br) == 0,
          "upgrade ok");
    CHECK(br == q30p_upgrade_bytes(&h, 2, 6), "upgrade bytes = delta only");
    for (int m = 0; m < 3; m++)
        CHECK(memcmp(codes[m], direct[3][m], ROWS[m] * COLS[m]) == 0,
              "upgrade == direct q6");
    CHECK(q30p_upgrade_level(fd, &h, 0, 4, codes, scratch, sizeof scratch, NULL) != 0,
          "upgrade from q0 rejected (cold load instead)");
    close(fd); unlink(path);

    /* corruption: magic, version, group, huge dims, NaN scale */
    struct { const char *msg; int off; uint8_t val; } corrupt[] = {
        {"bad magic rejected", 0, 'X'},
        {"bad version rejected", 4, 9},
        {"non-pow2 group rejected", 6, 3},
    };
    for (size_t i = 0; i < sizeof corrupt / sizeof *corrupt; i++) {
        static uint8_t bad[8192]; memcpy(bad, buf, len);
        bad[corrupt[i].off] = corrupt[i].val;
        fd = write_tmp(bad, len, path);
        CHECK(q30p_parse_header(fd, len, -1, -1, &h, NULL) != 0, corrupt[i].msg);
        close(fd); unlink(path);
    }
    {   /* rows = 0xFFFFFFFF: overflow/sanity rejection, no huge alloc */
        static uint8_t bad[8192]; memcpy(bad, buf, len);
        memset(bad + 16, 0xFF, 4);
        fd = write_tmp(bad, len, path);
        CHECK(q30p_parse_header(fd, len, -1, -1, &h, NULL) != 0, "huge dims rejected");
        close(fd); unlink(path);
    }
    {   /* NaN scale: header parses, load rejects */
        static uint8_t bad[8192]; memcpy(bad, buf, len);
        uint32_t nan_bits = 0x7fc00000u;
        memcpy(bad + 16 + 8, &nan_bits, 4);
        fd = write_tmp(bad, len, path);
        CHECK(q30p_parse_header(fd, len, 3, 17, &h, NULL) == 0, "nan-scale header parses");
        CHECK(q30p_load_level(fd, &h, 4, codes, scales,
                              scratch, sizeof scratch, NULL) != 0, "NaN scale rejected");
        close(fd); unlink(path);
    }

    /* names: integers only, no traversal */
    char name[64];
    CHECK(q30p_package_name(name, sizeof name, 3, 17) > 0 &&
          strcmp(name, "layer03-expert017.q30p") == 0, "package name");
    CHECK(q30p_package_name_valid("layer03-expert017.q30p"), "valid name");
    CHECK(!q30p_package_name_valid("../layer03-expert017.q30p"), "traversal rejected");
    CHECK(!q30p_package_name_valid("/etc/passwd"), "absolute rejected");
    CHECK(!q30p_package_name_valid("layer03-expert017.q30p.bak"), "suffix rejected");
    CHECK(!q30p_package_name_valid("layer3-expert17.q30p"), "non-canonical rejected");

    if (fails) { printf("%d FAILURES\n", fails); return 1; }
    printf("menger_q30p: all checks passed\n");
    return 0;
}
