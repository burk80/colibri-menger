/* menger_q30_slot.h — B1.2 adapter: Q30P package -> expert slot.
 *
 * Bridges the A2 reader (menger_q30p.h) and qwen36.c's expert slot
 * (int8 codes g/u/d + f32 group scales gs/us/ds). B1 loaded one fixed
 * level; B2.1 adds per-slot levels: menger_q30_upgrade_slot zooms a
 * resident slot in by reading only the missing planes (delta IO via
 * q30p_upgrade_level; scales and resident planes are never re-read).
 * The slot buffers are caller-owned and must be
 * sized exactly as qwen36's slot_ensure_allocated sizes them for
 * expert_gs == group: gate/up inter*hidden codes and
 * inter*(hidden/group) scales, down hidden*inter codes and
 * hidden*(inter/group) scales. Dims are checked against the package
 * header before any weight byte is read, so a package for another
 * geometry can never overflow the slot.
 *
 * Detection is deliberately narrow: a directory is a Menger Q30P
 * model only when BOTH manifest.json and nonexpert.safetensors are
 * present (the converter's output layout). A Colibri container that
 * happens to carry a manifest.json is therefore untouched, and with
 * Menger off nothing in this header runs.
 *
 * q0 is standby: the slot is zeroed and no file is opened (0 bytes
 * read), matching A2 semantics. B2.2 later skips q0 in moe() instead
 * of computing a zero expert. Upgrading FROM q0 is not a delta: a q0
 * slot holds neither scales nor the midpoint base, so the caller
 * full-loads the requested level instead (menger_q30_load_slot).
 *
 * Threading: load_expert_merged is called from pilot/parallel loader
 * threads. Each load opens its own fd (pread on a private fd, closed
 * before return) and uses thread-local scratch, so concurrent loads
 * share no mutable state. An fd cache is deliberately NOT kept: a
 * cached fd shared across threads needs refcounting against eviction
 * (fd-reuse hazard), and open/close per miss is noise next to the
 * prefix pread; the page cache does the real caching.
 */
#ifndef MENGER_Q30_SLOT_H
#define MENGER_Q30_SLOT_H
#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include "menger_q30p.h"

/* Header bytes q30p_parse_header reads: 16-byte header + 3x8 dims. */
#define MENGER_Q30_HEADER_READ (Q30P_HEADER_BYTES + Q30P_NMAT * 8)

/* Parse COLI_MENGER_BITS value: NULL/empty -> 8 (reference level),
 * "0"/"2"/"4"/"6"/"8" -> that level, anything else -> -1 (loud error
 * at startup, never a silent fallback level). */
static inline int menger_q30_bits_parse(const char *env) {
    if (!env || !*env) return 8;
    if (env[1] != '\0') return -1;
    switch (env[0]) {
    case '0': return 0;
    case '2': return 2;
    case '4': return 4;
    case '6': return 6;
    case '8': return 8;
    default: return -1;
    }
}

static inline int menger_q30_file_present(const char *dir, const char *name) {
    char path[4096];
    int n = snprintf(path, sizeof path, "%s/%s", dir, name);
    if (n < 0 || (size_t)n >= sizeof path) return 0;
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

/* 1 when dir is a Menger Q30P model directory (see header comment). */
static inline int menger_q30_detect(const char *dir) {
    if (!dir || !*dir) return 0;
    return menger_q30_file_present(dir, "manifest.json") &&
           menger_q30_file_present(dir, "nonexpert.safetensors");
}


/* Resident prefix bytes of a slot at `bits` for this geometry: scales
 * plus prefix planes, header excluded (q30p_level_bytes of the same
 * package). This is the slot's byte price (B2.1); disk bytes a fetch
 * actually read additionally include the 40-byte header/dims read on
 * every package open. q0 = 0. Caller geometry is the validated slot
 * geometry, so plain uint64 arithmetic cannot overflow here. */
static inline uint64_t menger_q30_level_bytes(int hidden, int inter,
                                              int group, int bits) {
    if (bits <= 0) return 0;
    uint64_t weights = (uint64_t)hidden * (uint64_t)inter; /* per matrix */
    uint64_t scales = 3 * (weights / (uint64_t)group);
    uint64_t planes = 3 * (weights / 4) * (uint64_t)(bits / 2);
    return scales * 4 + planes;
}

/* Delta plane bytes to zoom old_bits -> new_bits (scales resident):
 * q30p_upgrade_bytes of the same package, from geometry alone. */
static inline uint64_t menger_q30_delta_bytes(int hidden, int inter,
                                              int old_bits, int new_bits) {
    if (new_bits <= old_bits) return 0;
    uint64_t weights = (uint64_t)hidden * (uint64_t)inter;
    return 3 * (weights / 4) * (uint64_t)((new_bits - old_bits) / 2);
}

static inline int menger_q30_geometry_bad(int hidden, int inter, int group,
                                          int layer, int eid) {
    /* group is a uint16 in the package header and a power of two by
     * format: refuse a group that would truncate in the header compare
     * (65664 -> 128) or is not a power of two, here in the adapter
     * itself, not only in the caller's meta guard. */
    return hidden <= 0 || inter <= 0 || group <= 0 || group > 65535 ||
           (group & (group - 1)) != 0 ||
           hidden % group || inter % group || layer < 0 || eid < 0;
}

/* Open expert (layer, eid)'s package and validate its header against
 * the slot geometry before any weight byte is read. On success *fd is
 * open (caller closes), *h is the parsed header and *bytes_read counts
 * the header/dims read. Returns 0 ok, -1 with err set. */
static inline int menger_q30_open_package(const char *dir,
                                          int layer, int eid,
                                          int hidden, int inter, int group,
                                          int *fd_out, Q30pHeader *h,
                                          uint64_t *bytes_read,
                                          char *err, size_t err_cap) {
    char name[64], path[4096];
    if (q30p_package_name(name, sizeof name, (uint32_t)layer,
                          (uint32_t)eid) < 0) {
        if (err && err_cap)
            snprintf(err, err_cap, "layer %d expert %d out of package range",
                     layer, eid);
        return -1;
    }
    int n = snprintf(path, sizeof path, "%s/%s", dir, name);
    if (n < 0 || (size_t)n >= sizeof path) {
        if (err && err_cap) snprintf(err, err_cap, "path too long: %.300s/%.64s", dir, name);
        return -1;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (err && err_cap) snprintf(err, err_cap, "open %.300s failed", path);
        return -1;
    }
    struct stat st;
    int rc = -1;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        if (err && err_cap) snprintf(err, err_cap, "fstat %.300s failed", path);
    } else if (q30p_parse_header(fd, (uint64_t)st.st_size, layer, eid,
                                 h, bytes_read) != 0) {
        if (err && err_cap)
            snprintf(err, err_cap, "%.64s: corrupt Q30P header or layer/expert "
                     "mismatch (want layer %d expert %d)", name, layer, eid);
    } else if (h->group != (uint16_t)group ||
               h->rows[0] != (uint32_t)inter || h->cols[0] != (uint32_t)hidden ||
               h->rows[1] != (uint32_t)inter || h->cols[1] != (uint32_t)hidden ||
               h->rows[2] != (uint32_t)hidden || h->cols[2] != (uint32_t)inter) {
        if (err && err_cap)
            snprintf(err, err_cap, "%.64s: geometry group=%u gate=%ux%u up=%ux%u "
                     "down=%ux%u, slot wants group=%d gate/up=%dx%d down=%dx%d",
                     name, h->group, h->rows[0], h->cols[0], h->rows[1], h->cols[1],
                     h->rows[2], h->cols[2], group, inter, hidden, hidden, inter);
    } else {
        rc = 0;
    }
    if (rc != 0) close(fd);
    else *fd_out = fd;
    return rc;
}

static inline uint8_t *menger_q30_scratch(size_t *cap_out) {
    static _Thread_local uint8_t *scratch;
    static _Thread_local size_t scratch_cap;
    if (!scratch) {
        scratch_cap = 256u * 1024u;
        scratch = (uint8_t *)malloc(scratch_cap);
        if (!scratch) scratch_cap = 0;
    }
    *cap_out = scratch_cap;
    return scratch;
}

/* Load expert (layer, eid) at `bits` into slot buffers.
 * hidden/inter/group describe the slot geometry (group == expert_gs).
 * On success *bytes_read (if given) is the exact disk bytes read:
 * header+dims plus q30p_level_bytes, or 0 for q0. Returns 0 ok,
 * -1 with a message in err (if given) on any mismatch/corruption;
 * the slot contents are then undefined and must not be computed from. */
static inline int menger_q30_load_slot(const char *dir, int bits,
                                       int layer, int eid,
                                       int hidden, int inter, int group,
                                       int8_t *g, int8_t *u, int8_t *d,
                                       float *gs, float *us, float *ds,
                                       uint64_t *bytes_read,
                                       char *err, size_t err_cap) {
    if (bytes_read) *bytes_read = 0;
    if (!dir || !g || !u || !d || !gs || !us || !ds ||
        menger_q30_geometry_bad(hidden, inter, group, layer, eid) ||
        !menger_bits_valid(bits)) {
        if (err && err_cap)
            snprintf(err, err_cap, "bad slot geometry hidden=%d inter=%d "
                     "group=%d bits=%d layer=%d expert=%d",
                     hidden, inter, group, bits, layer, eid);
        return -1;
    }
    int8_t *codes[Q30P_NMAT] = {g, u, d};
    float *scales[Q30P_NMAT] = {gs, us, ds};
    if (bits == 0) {   /* standby: zero slot, no IO at all */
        memset(g, 0, (size_t)inter * (size_t)hidden);
        memset(u, 0, (size_t)inter * (size_t)hidden);
        memset(d, 0, (size_t)hidden * (size_t)inter);
        memset(gs, 0, (size_t)inter * (size_t)(hidden / group) * sizeof(float));
        memset(us, 0, (size_t)inter * (size_t)(hidden / group) * sizeof(float));
        memset(ds, 0, (size_t)hidden * (size_t)(inter / group) * sizeof(float));
        return 0;
    }
    int fd; Q30pHeader h; uint64_t br = 0;
    if (menger_q30_open_package(dir, layer, eid, hidden, inter, group,
                                &fd, &h, &br, err, err_cap) != 0) {
        if (bytes_read) *bytes_read = br;
        return -1;
    }
    int rc = -1;
    size_t scratch_cap;
    uint8_t *scratch = menger_q30_scratch(&scratch_cap);
    if (!scratch) {
        if (err && err_cap)
            snprintf(err, err_cap, "OOM scratch for layer %d expert %d",
                     layer, eid);
    } else if (q30p_load_level(fd, &h, bits, codes, scales,
                               scratch, scratch_cap, &br) != 0) {
        if (err && err_cap)
            snprintf(err, err_cap, "layer %d expert %d: level q%d load "
                     "failed (truncated or bad scale)", layer, eid, bits);
    } else if (br != MENGER_Q30_HEADER_READ + q30p_level_bytes(&h, bits)) {
        if (err && err_cap)
            snprintf(err, err_cap, "layer %d expert %d: read %llu bytes, "
                     "prefix theory says %llu", layer, eid,
                     (unsigned long long)br,
                     (unsigned long long)(MENGER_Q30_HEADER_READ +
                                          q30p_level_bytes(&h, bits)));
    } else {
        rc = 0;
    }
    close(fd);
    if (bytes_read) *bytes_read = br;
    return rc;
}

/* Zoom a resident slot from old_bits to new_bits > old_bits (B2.1),
 * reading only the missing planes: disk bytes are exactly the
 * header/dims read plus menger_q30_delta_bytes -- scales and resident
 * planes are never re-read. Codes must currently hold the old_bits
 * reconstruction; scales are untouched. old_bits == 0 is refused: a
 * q0 slot has no scales or midpoint base to delta from, the caller
 * full-loads instead. On failure the codes are undefined (the
 * midpoint adjustment may already be applied) and must not be
 * computed from; the engine treats it as fatal, like a load failure. */
static inline int menger_q30_upgrade_slot(const char *dir,
                                          int old_bits, int new_bits,
                                          int layer, int eid,
                                          int hidden, int inter, int group,
                                          int8_t *g, int8_t *u, int8_t *d,
                                          uint64_t *bytes_read,
                                          char *err, size_t err_cap) {
    if (bytes_read) *bytes_read = 0;
    if (!dir || !g || !u || !d ||
        menger_q30_geometry_bad(hidden, inter, group, layer, eid) ||
        !menger_bits_valid(old_bits) || !menger_bits_valid(new_bits) ||
        old_bits == 0 || new_bits <= old_bits) {
        if (err && err_cap)
            snprintf(err, err_cap, "bad upgrade geometry hidden=%d inter=%d "
                     "group=%d q%d->q%d layer=%d expert=%d",
                     hidden, inter, group, old_bits, new_bits, layer, eid);
        return -1;
    }
    int8_t *codes[Q30P_NMAT] = {g, u, d};
    int fd; Q30pHeader h; uint64_t br = 0;
    if (menger_q30_open_package(dir, layer, eid, hidden, inter, group,
                                &fd, &h, &br, err, err_cap) != 0) {
        if (bytes_read) *bytes_read = br;
        return -1;
    }
    int rc = -1;
    size_t scratch_cap;
    uint8_t *scratch = menger_q30_scratch(&scratch_cap);
    if (!scratch) {
        if (err && err_cap)
            snprintf(err, err_cap, "OOM scratch for layer %d expert %d",
                     layer, eid);
    } else if (q30p_upgrade_level(fd, &h, old_bits, new_bits, codes,
                                  scratch, scratch_cap, &br) != 0) {
        if (err && err_cap)
            snprintf(err, err_cap, "layer %d expert %d: upgrade q%d->q%d "
                     "failed (truncated package)", layer, eid,
                     old_bits, new_bits);
    } else if (br != MENGER_Q30_HEADER_READ +
                     q30p_upgrade_bytes(&h, old_bits, new_bits)) {
        if (err && err_cap)
            snprintf(err, err_cap, "layer %d expert %d: upgrade read %llu "
                     "bytes, delta theory says %llu", layer, eid,
                     (unsigned long long)br,
                     (unsigned long long)(MENGER_Q30_HEADER_READ +
                         q30p_upgrade_bytes(&h, old_bits, new_bits)));
    } else {
        rc = 0;
    }
    close(fd);
    if (bytes_read) *bytes_read = br;
    return rc;
}
#endif
