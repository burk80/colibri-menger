/* menger_q30p.h — reader for Menger Q30P bitplane expert packages.
 *
 * Step A2 of colibri-menger. A Q30P package is one expert, forward-only:
 *   header 16 B: magic "Q30P", u16 version, u16 group, u32 layer, u32 expert
 *   per matrix (gate, up, down):
 *     u32 rows, u32 cols
 *     f32 scales[rows * cols/group]        (group along cols, row-major)
 *     4 planes, each rows*cols/4 bytes     (2 bits/weight, MSB plane first,
 *                                           4 weights per byte, row-major)
 * Level {0,2,4,6,8} reads the first bits/2 planes of each matrix plus the
 * scales; q0 reads nothing (standby). Reconstruction is the cell midpoint,
 * identical to the converter (qwen30_bitplanes_modal.py reconstruct_np) and
 * to menger_bitplane.h truncation, so levels nest exactly.
 *
 * This header is not wired into any engine yet: including it changes no
 * existing Colibri behaviour. All sizes are checked in uint64 before any
 * read; a corrupt header, wrong layer/expert, truncated or over-long file
 * is rejected before weights are touched. Reads are pread() of exactly the
 * prefix bytes for the level — never the whole file — and the byte count
 * actually read is reported so cache/IO pricing uses real bytes.
 */
#ifndef MENGER_Q30P_H
#define MENGER_Q30P_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <unistd.h>
#include "menger_bitplane.h"

#define Q30P_VERSION 1
#define Q30P_HEADER_BYTES 16
#define Q30P_NMAT 3
/* Sanity caps: far above Qwen3-30B (768x2048) and 235B experts, far below
 * anything that could overflow the offset arithmetic below. */
#define Q30P_MAX_DIM (1u << 20)
#define Q30P_MAX_WEIGHTS (1ull << 31)

typedef struct {
    uint16_t version, group;
    uint32_t layer, expert;
    uint32_t rows[Q30P_NMAT], cols[Q30P_NMAT];
    uint64_t scales_off[Q30P_NMAT];   /* file offset of f32 scales */
    uint64_t planes_off[Q30P_NMAT];   /* file offset of plane 0 */
    uint64_t n_scales[Q30P_NMAT];
    uint64_t plane_bytes[Q30P_NMAT];  /* one plane = rows*cols/4 */
    uint64_t file_size;               /* exact expected size */
} Q30pHeader;

static inline int q30p_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a && b > UINT64_MAX / a) return -1;
    *out = a * b;
    return 0;
}
static inline int q30p_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return -1;
    *out = a + b;
    return 0;
}
static inline uint16_t q30p_rd16(const uint8_t *p) {
    return (uint16_t)(p[0] | (p[1] << 8));
}
static inline uint32_t q30p_rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* pread exactly len bytes at off; -1 on EOF/error. Counts into *bytes_read. */
static inline int q30p_pread_full(int fd, void *buf, uint64_t len,
                                  uint64_t off, uint64_t *bytes_read) {
    uint8_t *p = (uint8_t *)buf;
    while (len) {
        ssize_t r = pread(fd, p, (size_t)len, (off_t)off);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;                       /* truncated */
        p += r; off += (uint64_t)r; len -= (uint64_t)r;
        if (bytes_read) *bytes_read += (uint64_t)r;
    }
    return 0;
}

/* Parse and validate the header + matrix dims. Reads only 16 + 3*8 bytes.
 * expect_layer/expect_expert < 0 means "any". file_size is the real size
 * from fstat; the package must match the computed size exactly (a longer
 * file is a different format, not a prefix). Returns 0 ok, -1 reject. */
static inline int q30p_parse_header(int fd, uint64_t file_size,
                                    int64_t expect_layer, int64_t expect_expert,
                                    Q30pHeader *h, uint64_t *bytes_read) {
    uint8_t raw[Q30P_HEADER_BYTES + 8];   /* header + first matrix dims */
    if (file_size < Q30P_HEADER_BYTES + Q30P_NMAT * 8) return -1;
    if (q30p_pread_full(fd, raw, sizeof raw, 0, bytes_read)) return -1;
    if (memcmp(raw, "Q30P", 4)) return -1;
    memset(h, 0, sizeof *h);
    h->version = q30p_rd16(raw + 4);
    h->group   = q30p_rd16(raw + 6);
    h->layer   = q30p_rd32(raw + 8);
    h->expert  = q30p_rd32(raw + 12);
    if (h->version != Q30P_VERSION) return -1;
    if (h->group == 0 || (h->group & (h->group - 1))) return -1;  /* power of 2 */
    if (expect_layer >= 0 && h->layer != (uint32_t)expect_layer) return -1;
    if (expect_expert >= 0 && h->expert != (uint32_t)expect_expert) return -1;

    /* Dims sit interleaved with scales/planes in the file, so walk offsets. */
    uint64_t off = Q30P_HEADER_BYTES;
    for (int m = 0; m < Q30P_NMAT; m++) {
        uint8_t dim[8];
        if (m == 0) memcpy(dim, raw + Q30P_HEADER_BYTES, 8);
        else if (q30p_pread_full(fd, dim, 8, off, bytes_read)) return -1;
        uint32_t rows = q30p_rd32(dim), cols = q30p_rd32(dim + 4);
        if (!rows || !cols || rows > Q30P_MAX_DIM || cols > Q30P_MAX_DIM)
            return -1;
        if (cols % h->group || cols % 4) return -1;
        uint64_t weights, scales, plane, scales_bytes, planes_bytes, next;
        if (q30p_mul_u64(rows, cols, &weights) || weights > Q30P_MAX_WEIGHTS)
            return -1;
        scales = weights / h->group;
        plane = weights / 4;
        if (q30p_mul_u64(scales, 4, &scales_bytes) ||
            q30p_mul_u64(plane, 4, &planes_bytes)) return -1;
        h->rows[m] = rows; h->cols[m] = cols;
        h->n_scales[m] = scales; h->plane_bytes[m] = plane;
        if (q30p_add_u64(off, 8, &h->scales_off[m]) ||
            q30p_add_u64(h->scales_off[m], scales_bytes, &h->planes_off[m]) ||
            q30p_add_u64(h->planes_off[m], planes_bytes, &next)) return -1;
        off = next;
    }
    if (off != file_size) return -1;    /* truncated or over-long: reject */
    h->file_size = file_size;
    return 0;
}

/* Bytes a level occupies on disk / costs to load cold (scales + prefix
 * planes). q0 = 0: standby loads nothing, not even scales. Header bytes
 * are not counted here; they are read once per package open. */
static inline uint64_t q30p_level_bytes(const Q30pHeader *h, int bits) {
    if (bits <= 0) return 0;
    uint64_t total = 0;
    for (int m = 0; m < Q30P_NMAT; m++)
        total += h->n_scales[m] * 4 + h->plane_bytes[m] * (uint64_t)(bits / 2);
    return total;
}
/* Extra bytes to zoom from old_bits to new_bits (scales already resident). */
static inline uint64_t q30p_upgrade_bytes(const Q30pHeader *h,
                                          int old_bits, int new_bits) {
    if (new_bits <= old_bits) return 0;
    uint64_t total = 0;
    for (int m = 0; m < Q30P_NMAT; m++)
        total += h->plane_bytes[m] * (uint64_t)((new_bits - old_bits) / 2);
    return total;
}

static inline int q30p_midpoint(int bits) {
    return bits >= 8 ? 0 : (1 << (7 - bits));
}

/* Unpack planes [first_plane, first_plane+n_planes) of one matrix into
 * int8 codes already holding (midpoint_old - 128). Reads only those
 * planes, in caller-scratch chunks; no allocation here. */
static inline int q30p_unpack_planes(int fd, const Q30pHeader *h, int m,
                                     int first_plane, int n_planes,
                                     int8_t *codes, uint8_t *scratch,
                                     size_t scratch_len, uint64_t *bytes_read) {
    if (!scratch || scratch_len < 1) return -1;
    uint64_t plane = h->plane_bytes[m];
    for (int p = first_plane; p < first_plane + n_planes; p++) {
        uint64_t done = 0;
        int shift = 6 - 2 * p;
        while (done < plane) {
            uint64_t chunk = plane - done;
            if (chunk > scratch_len) chunk = scratch_len;
            if (q30p_pread_full(fd, scratch, chunk,
                                h->planes_off[m] + (uint64_t)p * plane + done,
                                bytes_read)) return -1;
            for (uint64_t i = 0; i < chunk; i++) {
                uint8_t byte = scratch[i];
                int8_t *c = codes + (done + i) * 4;
                c[0] = (int8_t)(c[0] + (int)(((byte >> 6) & 3) << shift));
                c[1] = (int8_t)(c[1] + (int)(((byte >> 4) & 3) << shift));
                c[2] = (int8_t)(c[2] + (int)(((byte >> 2) & 3) << shift));
                c[3] = (int8_t)(c[3] + (int)((byte & 3) << shift));
            }
            done += chunk;
        }
    }
    return 0;
}

/* Load one expert at `bits` into int8 codes + f32 scales (gate, up, down).
 * Buffers are caller-owned, sized rows*cols and n_scales per matrix.
 * q0: zeroes codes/scales, reads nothing. Scales must be finite and >= 0
 * (0 = dead group, converter semantics); anything else rejects the load. */
static inline int q30p_load_level(int fd, const Q30pHeader *h, int bits,
                                  int8_t *codes[Q30P_NMAT],
                                  float *scales[Q30P_NMAT],
                                  uint8_t *scratch, size_t scratch_len,
                                  uint64_t *bytes_read) {
    if (!menger_bits_valid(bits)) return -1;
    for (int m = 0; m < Q30P_NMAT; m++) {
        uint64_t weights = (uint64_t)h->rows[m] * h->cols[m];
        if (bits == 0) {
            memset(codes[m], 0, (size_t)weights);
            memset(scales[m], 0, (size_t)h->n_scales[m] * sizeof(float));
            continue;
        }
        if (q30p_pread_full(fd, scales[m], h->n_scales[m] * 4,
                            h->scales_off[m], bytes_read)) return -1;
        for (uint64_t i = 0; i < h->n_scales[m]; i++)
            if (!isfinite(scales[m][i]) || scales[m][i] < 0.f) return -1;
        memset(codes[m], q30p_midpoint(bits) - 128, (size_t)weights);
        if (q30p_unpack_planes(fd, h, m, 0, bits / 2, codes[m],
                               scratch, scratch_len, bytes_read)) return -1;
    }
    return 0;
}

/* Zoom a resident expert from old_bits to new_bits > old_bits, reading
 * only the extra planes (scales stay). Codes must currently hold the
 * old_bits reconstruction. Zooming out needs no IO: menger_truncate_i8. */
static inline int q30p_upgrade_level(int fd, const Q30pHeader *h,
                                     int old_bits, int new_bits,
                                     int8_t *codes[Q30P_NMAT],
                                     uint8_t *scratch, size_t scratch_len,
                                     uint64_t *bytes_read) {
    if (!menger_bits_valid(old_bits) || !menger_bits_valid(new_bits) ||
        new_bits <= old_bits || old_bits == 0) return -1;
    int adjust = q30p_midpoint(new_bits) - q30p_midpoint(old_bits);
    for (int m = 0; m < Q30P_NMAT; m++) {
        uint64_t weights = (uint64_t)h->rows[m] * h->cols[m];
        for (uint64_t i = 0; i < weights; i++)
            codes[m][i] = (int8_t)(codes[m][i] + adjust);
        if (q30p_unpack_planes(fd, h, m, old_bits / 2,
                               (new_bits - old_bits) / 2, codes[m],
                               scratch, scratch_len, bytes_read)) return -1;
    }
    return 0;
}

/* Package file name for (layer, expert): integers only, so a manifest or
 * caller can never smuggle a path. Returns length or -1. */
static inline int q30p_package_name(char *buf, size_t cap,
                                    uint32_t layer, uint32_t expert) {
    if (layer > 9999 || expert > 99999) return -1;
    int n = snprintf(buf, cap, "layer%02u-expert%03u.q30p", layer, expert);
    return (n < 0 || (size_t)n >= cap) ? -1 : n;
}
/* Accept only exactly the name q30p_package_name would produce for some
 * (layer, expert) — rejects "..", "/", absolute paths, extra suffixes. */
static inline int q30p_package_name_valid(const char *name) {
    if (!name) return 0;
    unsigned layer, expert; char tail;
    if (sscanf(name, "layer%u-expert%u.q30p%c", &layer, &expert, &tail) != 2)
        return 0;
    char expect[64];
    if (q30p_package_name(expect, sizeof expect, layer, expert) < 0) return 0;
    return strcmp(name, expect) == 0;
}
#endif
