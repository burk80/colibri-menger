/* menger_q30_identity.h — B1.3 cache identity for a Menger Q30P model.
 *
 * The expert slot cache is keyed by (layer, expert) inside one Model.
 * That is only a safe key if the slot also names WHICH model its bytes
 * came from: swap the directory contents (new revision, new
 * nonexpert, new tokenizer) under a resident cache and (layer, expert)
 * alone would answer with the old model's expert — silently plausible
 * numbers, the worst failure shape. So every Menger slot is stamped
 * with this identity digest at publish time and a lookup whose stamp
 * differs from the model's current identity is a miss, never a hit.
 *
 * The digest binds, domain-separated and length-prefixed:
 *   manifest repo + revision + format version (Q30P_VERSION; a
 *   manifest "format_version" field, when present, must equal it),
 *   group + levels + layer/expert shape, and SHA-256 of manifest.json
 *   itself (which carries the per-expert package hashes), of
 *   nonexpert.safetensors, config.json, qwen36_meta.json,
 *   generation_config.json (or an explicit absent marker — its
 *   eos_token_id steers stopping), tokenizer.json, and the optional
 *   tokenizer_config.json / chat_template.jinja (or absent markers):
 *   the qwen36 engine itself never reads those two, but the serve
 *   gateway (openai_server.py detect_chat_flavor, qwen36 family)
 *   substring-matches them to pick the chat renderer, so a swapped
 *   template would silently re-render every prompt under an unchanged
 *   identity. Any byte change in any of them is a different identity
 *   and therefore a cache miss. A gguf.json in the directory refuses
 *   outright: in main() it would steer the open onto the GGUF path
 *   before this gate ever runs (main refuses it first; this is the
 *   same refusal for the Segment path, which has no GGUF branch).
 *
 * Computing the identity is also the structural gate for the whole
 * directory, run once at model open before any weight is read:
 *   - manifest: allowlisted keys, no duplicates, repo/revision in a
 *     log-safe charset, group a power of two, levels exactly
 *     {0,2,4,6,8}, and the entry set EXACTLY {0..layers-1} x
 *     {0..experts-1} for the geometry the caller loaded from
 *     meta/config (a same-count substitution like L47E127 -> L48E0
 *     refuses), each entry with the exact package name
 *     q30p_package_name builds, a positive package size and a 64-hex
 *     package SHA-256.
 *   - EVERY expert package is then verified against the manifest at
 *     open: regular file, exact package_bytes, streaming SHA-256
 *     equal to package_sha256, stable across the read. The pool is
 *     bounded by available parallelism (the minimum of the CPU
 *     affinity mask, any cgroup CPU quota and online CPUs;
 *     COLI_MENGER_VERIFY_THREADS may only lower it — reserve cores —
 *     never widen the pool past what the host actually grants), each
 *     worker streams through a fixed 64 KiB buffer, so memory is
 *     threads x 64 KiB however large the expert set is. This closes
 *     the mixed-catalogue hole: a same-size byte flip in any package,
 *     routed or not (q0 included — it reads nothing at load, so open
 *     verification is its only check), refuses the open instead of
 *     silently changing logits under an unchanged identity. Bytes
 *     verified and wall time land in the identity struct for the
 *     caller's log line.
 *   - nonexpert.safetensors: strict safetensors header validation
 *     beyond st.h's indexing checks — no duplicate tensor names, each
 *     tensor exactly {dtype, shape, data_offsets}, dtype one this
 *     path reads, shape dims positive with numel*esz == byte span for
 *     EVERY dtype (st.h skips that cross-check for U8/I8), and the
 *     data spans covering [0, data_len) exactly: no overlap, no gap,
 *     no trailing bytes. Any second *.safetensors name in the
 *     directory refuses — including a file named exactly
 *     ".safetensors", which st.h's shard scan also indexes — and so
 *     does model.safetensors.index.json, whose overlay map st.h would
 *     consult to pick between duplicate tensors: either would let an
 *     extra shard silently replace e.g. lm_head under an unchanged
 *     identity.
 *   - config.json / qwen36_meta.json / tokenizer.json: must exist as
 *     regular files (tokenizer absence is a refusal, not an "absent"
 *     identity component a later tokenizer could collide with).
 *     generation_config.json, tokenizer_config.json and
 *     chat_template.jinja are hashed when present (absent markers
 *     otherwise), each under its byte cap.
 *
 * The engine parses config/meta/generation_config/tokenizer BEFORE
 * this gate runs (geometry and encoding come first), so those parses
 * are budgeted checked parses in Menger mode with the budgets below
 * (MENGER_ID_*_NODES/STR/DEPTH): a crafted file cannot amplify into
 * RSS ahead of the gate, and the byte caps here are the same caps
 * the pre-gate readers enforce.
 *
 * JSON parsing here is budgeted (json_parse_checked_budget): byte
 * caps sized to the real files plus node/string/depth budgets sized
 * to the entry/tensor counts, so a crafted manifest cannot amplify
 * ~35x into RSS and a malloc failure refuses instead of exiting.
 *
 * Files are hashed on the same fd they were fstat'd on, size/inode/
 * mtime re-checked after the read, so a file swapped mid-hash refuses
 * instead of producing an identity for bytes nobody has.
 *
 * TOCTOU, stated plainly: verification happens at open. A package (or
 * nonexpert) whose bytes are swapped AFTER open, during serve, is
 * not re-hashed per load — the slot loader still validates the Q30P
 * header, geometry and scales, but not the SHA-256. The directory
 * must therefore be treated as immutable while serving (read-only
 * mount / snapshot); the slot stamp prevents a resident slot from
 * answering for a different identity inside the process, it does not
 * detect same-identity mutation of the files under a running engine.
 * This is an integrity gate against stale/mixed directories, not a
 * security boundary against an attacker who can rewrite the
 * directory between open and load.
 *
 * No exit() here: every failure returns -1 with a message, so the
 * caller decides (engine open refuses; the unit test asserts).
 * All allocations are bounded by explicit caps and checked; hashing
 * streams in fixed buffers, so a multi-GiB nonexpert or expert set
 * costs time and page cache, not RAM.
 */
#ifndef MENGER_Q30_IDENTITY_H
#define MENGER_Q30_IDENTITY_H
#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <pthread.h>
#include <time.h>
#include <sys/stat.h>
#include "json.h"
#include "evidence_digest.h"
#include "menger_q30p.h"

/* Bounded reads, sized to the real files: manifest ~1 MiB at
 * 48x128 entries, ~4.3 MiB at 94x256; config/meta/generation_config
 * are KiB; tokenizer ~10 MiB; the nonexpert header ~100-200 KiB
 * (~700-1400 tensors). Caps keep 3-40x headroom over those and far
 * below an OOM a crafted file could ask for; exceeding one is a
 * refusal, never a truncation. The JSON node/string budgets in the
 * parsers below bound RSS inside these byte caps. */
#define MENGER_ID_MANIFEST_MAX (16u << 20)
#define MENGER_ID_CONFIG_MAX   (4u << 20)
#define MENGER_ID_META_MAX     (1u << 20)
#define MENGER_ID_GENCFG_MAX   (1u << 20)
/* Real Qwen3-30B tokenizer.json is ~11 MiB; 64 MiB is ~6x headroom
 * and bounds the pre-gate read in main() (the node/string budgets
 * below bound what the parse makes of it). */
#define MENGER_ID_TOKENIZER_MAX (64ull << 20)
#define MENGER_ID_TOKCFG_MAX   (4u << 20)  /* tokenizer_config.json */
#define MENGER_ID_CHATTPL_MAX  (4u << 20)  /* chat_template.jinja */
#define MENGER_ID_HEADER_MAX   (8u << 20)
/* Pre-gate parse budgets (json_parse_checked_budget), sized to the
 * real Q30 files with headroom: config/meta/generation_config are
 * KiB-scale flat objects (meta's layer_types is the largest array);
 * tokenizer.json carries ~152k vocab entries and ~151k merges
 * (~0.61M nodes, a few MiB of strings). RSS inside a budget is
 * roughly nodes x (sizeof(jval)+slots) + string bytes, so a crafted
 * "0,0,0,..." file hits the budget, not the OOM killer. */
#define MENGER_ID_CONFIG_NODES 8192
#define MENGER_ID_CONFIG_STR   (64u << 10)
#define MENGER_ID_CONFIG_DEPTH 32
#define MENGER_ID_META_NODES   4096
#define MENGER_ID_META_STR     (32u << 10)
#define MENGER_ID_META_DEPTH   16
#define MENGER_ID_GENCFG_NODES 1024
#define MENGER_ID_GENCFG_STR   (16u << 10)
#define MENGER_ID_GENCFG_DEPTH 16
#define MENGER_ID_TOKENIZER_NODES 1500000
#define MENGER_ID_TOKENIZER_STR   (24u << 20)
#define MENGER_ID_TOKENIZER_DEPTH 64
/* Encoder hash tables in qwen36.c are fixed 1<<19 slots with linear
 * probing and no growth: vocab/merges/added_tokens each stay at or
 * below half the table (real: ~152k/151k/~20), or a crafted merges
 * list would probe a full table forever before the gate. */
#define MENGER_ID_TOKENIZER_TABLE_MAX (1 << 18)
/* Geometry sanity for the exact entry set: the meta guard pins
 * 48x128 today; these bounds keep a bogus caller geometry from
 * sizing the bitmap/records allocations. */
#define MENGER_ID_MAX_LAYERS   512
#define MENGER_ID_MAX_EXPERTS  1024
#define MENGER_ID_REPO_CAP     256
#define MENGER_ID_REVISION_CAP 128

typedef struct {
    char repo[MENGER_ID_REPO_CAP];
    char revision[MENGER_ID_REVISION_CAP];
    int format_version;            /* Q30P_VERSION */
    int group;
    int n_entries;                 /* manifest expert entries */
    int n_tensors;                 /* nonexpert tensors */
    uint8_t digest[32];            /* the slot-cache identity */
    char hex[65];
    uint8_t manifest_sha256[32];
    uint8_t nonexpert_sha256[32];
    uint8_t config_sha256[32];
    uint8_t meta_sha256[32];              /* qwen36_meta.json */
    uint8_t generation_config_sha256[32]; /* valid iff has_generation_config */
    int has_generation_config;
    uint8_t tokenizer_sha256[32];
    uint8_t tokenizer_config_sha256[32]; /* valid iff has_tokenizer_config */
    int has_tokenizer_config;
    uint8_t chat_template_sha256[32];    /* valid iff has_chat_template */
    int has_chat_template;
    uint64_t nonexpert_bytes;
    /* Open-time package verification evidence for the caller's log:
     * every manifest package byte-checked, however the level reads. */
    int packages_verified;
    uint64_t package_bytes_total;
    int verify_threads;
    double verify_seconds;
} MengerQ30Identity;

/* 1 when a slot stamped `stamp` may answer for identity `digest`.
 * The whole B1.3 contract in one comparison: different model, miss. */
static inline int menger_q30_identity_match(const uint8_t digest[32],
                                            const uint8_t stamp[32]) {
    return digest && stamp && memcmp(digest, stamp, 32) == 0;
}

static int menger_id_fail(char *err, size_t err_cap, const char *fmt,
                          const char *a, const char *b) {
    if (err && err_cap) snprintf(err, err_cap, fmt, a, b);
    return -1;
}

static void menger_id_hex(const uint8_t raw[32], char out[65]) {
    static const char hexd[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[2 * i] = hexd[raw[i] >> 4];
        out[2 * i + 1] = hexd[raw[i] & 15];
    }
    out[64] = 0;
}
static int menger_id_unhex(const char *hex, uint8_t raw[32]) {
    for (int i = 0; i < 32; i++) {
        int v[2];
        for (int k = 0; k < 2; k++) {
            char c = hex[2 * i + k];
            v[k] = (c >= '0' && c <= '9') ? c - '0'
                 : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : -1;
            if (v[k] < 0) return -1;
        }
        raw[i] = (uint8_t)(v[0] * 16 + v[1]);
    }
    return hex[64] == 0 ? 0 : -1;
}

/* Repo/revision charset: HF names and hex revisions, log-safe (no
 * whitespace or control bytes a crafted manifest could use to forge
 * log lines). Also used by the meta guard for the same strings. */
static inline int menger_id_name_valid(const char *s, size_t cap) {
    if (!s || !*s || strlen(s) >= cap) return 0;
    for (const char *p = s; *p; p++) {
        char c = *p;
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
              (c >= '0' && c <= '9') || c == '.' || c == '_' ||
              c == '-' || c == '/'))
            return 0;
    }
    return 1;
}

static int menger_id_path(char *path, size_t cap, const char *dir,
                          const char *name, char *err, size_t err_cap) {
    int n = snprintf(path, cap, "%s/%s", dir, name);
    if (n < 0 || (size_t)n >= cap)
        return menger_id_fail(err, err_cap, "path too long: %.200s/%s",
                              dir, name);
    return 0;
}

/* Open dir/name as a regular file; fstat into *st. */
static int menger_id_open(const char *dir, const char *name, int *fd_out,
                          struct stat *st, char *err, size_t err_cap) {
    char path[4096];
    if (menger_id_path(path, sizeof path, dir, name, err, err_cap))
        return -1;
    /* O_NONBLOCK: a FIFO in place of a bound file must refuse on
     * the fstat below, not hang the gate waiting for a writer.
     * Harmless on regular files (pread semantics unchanged). */
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0)
        return menger_id_fail(err, err_cap, "cannot open %.300s (%s)",
                              path, strerror(errno));
    if (fstat(fd, st) != 0 || !S_ISREG(st->st_mode) || st->st_size < 0) {
        close(fd);
        return menger_id_fail(err, err_cap,
                              "%.300s is not a regular file (%s)",
                              path, "fstat");
    }
    *fd_out = fd;
    return 0;
}

/* The file must not have changed under the hash: same inode, size and
 * mtime as when it was opened. */
static int menger_id_stable(int fd, const struct stat *before,
                            const char *name, char *err, size_t err_cap) {
    struct stat after;
    if (fstat(fd, &after) != 0 || after.st_ino != before->st_ino ||
        after.st_dev != before->st_dev ||
        after.st_size != before->st_size ||
        after.st_mtime != before->st_mtime ||
        after.st_mtim.tv_nsec != before->st_mtim.tv_nsec)
        return menger_id_fail(err, err_cap,
                              "%s changed while it was being hashed (%s)",
                              name, "refusing a mixed identity");
    return 0;
}

static int menger_id_pread_full(int fd, void *buf, uint64_t len,
                                uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    while (len) {
        ssize_t r = pread(fd, p, (size_t)len, (off_t)off);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        p += r; off += (uint64_t)r; len -= (uint64_t)r;
    }
    return 0;
}

/* Read a whole bounded file into malloc'd memory (NUL-terminated for
 * the JSON parser) and hash the exact bytes read. */
static int menger_id_read_small(const char *dir, const char *name,
                                uint64_t max_bytes, char **buf_out,
                                uint64_t *len_out, uint8_t sha_out[32],
                                char *err, size_t err_cap) {
    *buf_out = NULL; *len_out = 0;
    int fd; struct stat st;
    if (menger_id_open(dir, name, &fd, &st, err, err_cap)) return -1;
    int rc = -1;
    char *buf = NULL;
    if ((uint64_t)st.st_size > max_bytes) {
        menger_id_fail(err, err_cap, "%s is %s bytes, over the identity "
                       "read cap -- refusing", name, "too many");
    } else if (!(buf = (char *)malloc((size_t)st.st_size + 1))) {
        menger_id_fail(err, err_cap, "OOM reading %s (%s)", name, "malloc");
    } else if (menger_id_pread_full(fd, buf, (uint64_t)st.st_size, 0)) {
        menger_id_fail(err, err_cap, "short read of %s (%s)", name, "pread");
    } else if (menger_id_stable(fd, &st, name, err, err_cap)) {
        /* err set */
    } else if (memchr(buf, 0, (size_t)st.st_size)) {
        menger_id_fail(err, err_cap, "%s contains a NUL byte (%s)",
                       name, "not the JSON it claims to be");
    } else {
        buf[st.st_size] = 0;
        char hex[65];
        evidence_sha256_hex(buf, (size_t)st.st_size, hex);
        if (menger_id_unhex(hex, sha_out) == 0) {
            *buf_out = buf; *len_out = (uint64_t)st.st_size;
            buf = NULL; rc = 0;
        }
    }
    free(buf);
    close(fd);
    return rc;
}

/* Stream-hash a whole file on its open fd (nonexpert, tokenizer). */
static int menger_id_hash_fd(int fd, uint64_t size, uint8_t sha_out[32],
                             const char *name, char *err, size_t err_cap) {
    EvidenceSha256 s;
    evidence_sha256_init(&s);
    uint8_t chunk[65536];
    uint64_t off = 0;
    while (off < size) {
        uint64_t want = size - off;
        if (want > sizeof chunk) want = sizeof chunk;
        if (menger_id_pread_full(fd, chunk, want, off))
            return menger_id_fail(err, err_cap, "short read hashing %s (%s)",
                                  name, "pread");
        evidence_sha256_update(&s, chunk, (size_t)want);
        off += want;
    }
    evidence_sha256_final(&s, sha_out);
    return 0;
}

static int menger_id_cmp_str(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}
/* Duplicate keys in a JSON object: json_get takes the first, so a
 * second value would be invisible to every reader — refuse instead.
 * Sorted-pointer scan, O(n log n) even for 24k manifest entries. */
static int menger_id_no_dup_keys(jval *obj, const char *where,
                                 char *err, size_t err_cap) {
    if (obj->len < 2) return 0;
    char **keys = (char **)malloc((size_t)obj->len * sizeof(char *));
    if (!keys)
        return menger_id_fail(err, err_cap, "OOM checking %s keys (%s)",
                              where, "malloc");
    memcpy(keys, obj->keys, (size_t)obj->len * sizeof(char *));
    qsort(keys, (size_t)obj->len, sizeof(char *), menger_id_cmp_str);
    int rc = 0;
    for (int i = 1; i < obj->len && rc == 0; i++)
        if (!strcmp(keys[i - 1], keys[i]))
            rc = menger_id_fail(err, err_cap, "%s repeats key \"%s\"",
                                where, keys[i]);
    free(keys);
    return rc;
}

static int menger_id_is_int(jval *v, double lo, double hi) {
    return v && v->t == J_NUM && isfinite(v->num) &&
           floor(v->num) == v->num && v->num >= lo && v->num <= hi;
}

/* One manifest entry, retained for open-time package verification. */
typedef struct {
    uint32_t layer, expert;
    uint64_t bytes;
    uint8_t sha256[32];
} MengerIdPackage;

/* ---- manifest.json ---- */
/* Parses and validates the manifest for exactly n_layers x n_experts;
 * on success *pkgs_out holds n_layers*n_experts records (caller
 * frees) in manifest order. */
static int menger_id_manifest(const char *dir, int n_layers, int n_experts,
                              MengerQ30Identity *id,
                              MengerIdPackage **pkgs_out,
                              char *err, size_t err_cap) {
    *pkgs_out = NULL;
    char *buf = NULL; uint64_t len = 0;
    if (menger_id_read_small(dir, "manifest.json", MENGER_ID_MANIFEST_MAX,
                             &buf, &len, id->manifest_sha256, err, err_cap))
        return -1;
    /* Budgets sized to the geometry: a real entry is 9 nodes
     * (object, package, bytes, sha, gate_cosine object + 4 values)
     * and ~150 string bytes; 12 nodes / 320 string bytes per entry
     * is headroom, and RSS stays bounded however the file is shaped. */
    long want_entries = (long)n_layers * (long)n_experts;
    jval *root = json_parse_checked_budget(
        buf, 1024 + want_entries * 12, 8192 + want_entries * 320, 8);
    MengerIdPackage *pkgs = NULL;
    uint8_t *seen = NULL;
    int rc = -1;
    if (!root || root->t != J_OBJ) {
        menger_id_fail(err, err_cap, "manifest.json is not a JSON object (%s)",
                       "parse", "checked");
        goto out;
    }
    if (menger_id_no_dup_keys(root, "manifest.json", err, err_cap)) goto out;
    {
        static const char *allowed[] = {
            "repo", "revision", "group", "levels", "entries",
            "format_version",
        };
        for (int i = 0; i < root->len; i++) {
            int ok = 0;
            for (size_t k = 0; k < sizeof allowed / sizeof *allowed; k++)
                if (!strcmp(root->keys[i], allowed[k])) { ok = 1; break; }
            if (!ok) {
                menger_id_fail(err, err_cap, "manifest.json carries unknown "
                               "field \"%s\" -- a format this reader does "
                               "not implement", root->keys[i], "");
                goto out;
            }
        }
    }
    {
        jval *repo = json_get(root, "repo");
        jval *rev = json_get(root, "revision");
        if (!repo || repo->t != J_STR ||
            !menger_id_name_valid(repo->str, sizeof id->repo)) {
            menger_id_fail(err, err_cap, "manifest.json repo is missing or "
                           "not a plain repo name (%s)", "repo", "");
            goto out;
        }
        if (!rev || rev->t != J_STR ||
            !menger_id_name_valid(rev->str, sizeof id->revision)) {
            menger_id_fail(err, err_cap, "manifest.json revision is "
                           "missing or not a plain revision (%s)",
                           "revision", "");
            goto out;
        }
        strcpy(id->repo, repo->str);
        strcpy(id->revision, rev->str);
    }
    id->format_version = Q30P_VERSION;
    {
        jval *fv = json_get(root, "format_version");
        if (fv && !menger_id_is_int(fv, Q30P_VERSION, Q30P_VERSION)) {
            menger_id_fail(err, err_cap, "manifest.json format_version is "
                           "not %s -- packages of another format version",
                           "1", "");
            goto out;
        }
    }
    {
        jval *g = json_get(root, "group");
        if (!menger_id_is_int(g, 1, 65535) ||
            ((int)g->num & ((int)g->num - 1)) != 0) {
            menger_id_fail(err, err_cap, "manifest.json group is not a "
                           "power of two in 1..65535 (%s)", "group", "");
            goto out;
        }
        id->group = (int)g->num;
        jval *lv = json_get(root, "levels");
        static const int want_levels[5] = {0, 2, 4, 6, 8};
        int ok = lv && lv->t == J_ARR && lv->len == 5;
        for (int i = 0; ok && i < 5; i++)
            ok = menger_id_is_int(lv->kids[i], want_levels[i],
                                  want_levels[i]);
        if (!ok) {
            menger_id_fail(err, err_cap, "manifest.json levels is not "
                           "exactly [0,2,4,6,8] (%s)", "levels", "");
            goto out;
        }
    }
    {
        jval *entries = json_get(root, "entries");
        if (!entries || entries->t != J_OBJ || entries->len < 1) {
            menger_id_fail(err, err_cap, "manifest.json entries is missing "
                           "or empty (%s)", "entries", "");
            goto out;
        }
        if (menger_id_no_dup_keys(entries, "manifest.json entries",
                                  err, err_cap))
            goto out;
        /* Exact set, not just exact count: L47E127 replaced by L48E0
         * keeps the count and must still refuse. Range + bitmap below
         * pin every (layer, expert) in {0..layers-1}x{0..experts-1}
         * exactly once. */
        if ((long)entries->len != want_entries) {
            char want[64];
            snprintf(want, sizeof want, "%d layers x %d experts = %ld",
                     n_layers, n_experts, want_entries);
            menger_id_fail(err, err_cap, "manifest.json entries count is "
                           "not %s -- incomplete or foreign expert set",
                           want, "");
            goto out;
        }
        id->n_entries = entries->len;
        pkgs = (MengerIdPackage *)calloc((size_t)want_entries,
                                         sizeof(MengerIdPackage));
        seen = (uint8_t *)calloc((size_t)want_entries, 1);
        if (!pkgs || !seen) {
            menger_id_fail(err, err_cap, "OOM validating manifest "
                           "entries (%s)", "calloc", "");
            goto out;
        }
        for (int i = 0; i < entries->len; i++) {
            const char *key = entries->keys[i];
            jval *e = entries->kids[i];
            unsigned layer, expert; char tail;
            char canon[32], pkg[64];
            /* length first: sscanf %u overflow is undefined, and the
             * longest canonical key is L9999E99999 */
            if (strlen(key) > 11 ||
                sscanf(key, "L%uE%u%c", &layer, &expert, &tail) != 2 ||
                snprintf(canon, sizeof canon, "L%uE%u", layer, expert) < 0 ||
                strcmp(key, canon) != 0 ||
                q30p_package_name(pkg, sizeof pkg, layer, expert) < 0) {
                menger_id_fail(err, err_cap, "manifest.json entry key "
                               "\"%s\" is not canonical L<layer>E<expert>",
                               key, "");
                goto out;
            }
            if (!e || e->t != J_OBJ ||
                menger_id_no_dup_keys(e, "manifest entry", err, err_cap)) {
                if (err && err_cap && !err[0])
                    menger_id_fail(err, err_cap, "manifest.json entry %s "
                                   "is not an object", key, "");
                goto out;
            }
            static const char *e_allowed[] = {
                "package", "package_bytes", "package_sha256",
                "gate_cosine",
            };
            for (int k = 0; k < e->len; k++) {
                int ok = 0;
                for (size_t a = 0; a < sizeof e_allowed / sizeof *e_allowed; a++)
                    if (!strcmp(e->keys[k], e_allowed[a])) { ok = 1; break; }
                if (!ok) {
                    menger_id_fail(err, err_cap, "manifest.json entry %s "
                                   "carries unknown field \"%s\"",
                                   key, e->keys[k]);
                    goto out;
                }
            }
            jval *package = json_get(e, "package");
            jval *bytes = json_get(e, "package_bytes");
            jval *sha = json_get(e, "package_sha256");
            jval *cos = json_get(e, "gate_cosine");
            uint8_t raw[32];
            /* gate_cosine is per level: {"2":..,"4":..,"6":..,"8":..}
             * in the real manifest; a bare number is also accepted. */
            int cos_ok = 1;
            if (cos && cos->t == J_NUM) {
                cos_ok = isfinite(cos->num) && cos->num >= -1.0 &&
                         cos->num <= 1.0;
            } else if (cos) {
                static const char *cos_levels[4] = {"2", "4", "6", "8"};
                cos_ok = cos->t == J_OBJ && cos->len == 4 &&
                         menger_id_no_dup_keys(cos, "gate_cosine",
                                               err, err_cap) == 0;
                for (int c = 0; cos_ok && c < 4; c++) {
                    jval *cv = json_get(cos, cos_levels[c]);
                    cos_ok = cv && cv->t == J_NUM &&
                             isfinite(cv->num) && cv->num >= -1.0 &&
                             cv->num <= 1.0;
                }
            }
            if (!package || package->t != J_STR ||
                strcmp(package->str, pkg) != 0 ||
                !menger_id_is_int(bytes, 1, 1099511627776.0) ||
                !sha || sha->t != J_STR ||
                menger_id_unhex(sha->str, raw) != 0 || !cos_ok) {
                menger_id_fail(err, err_cap, "manifest.json entry %s lacks "
                               "the exact package name, a positive "
                               "package_bytes or a 64-hex package_sha256",
                               key, "");
                goto out;
            }
            if (layer >= (unsigned)n_layers ||
                expert >= (unsigned)n_experts) {
                char shape[64];
                snprintf(shape, sizeof shape, "%d layers x %d experts",
                         n_layers, n_experts);
                menger_id_fail(err, err_cap, "manifest.json entry %s is "
                               "outside the %s expert set -- a same-count "
                               "substitution is still a foreign model",
                               key, shape);
                goto out;
            }
            {
                size_t slot = (size_t)layer * (size_t)n_experts + expert;
                if (seen[slot]) {
                    menger_id_fail(err, err_cap, "manifest.json entry %s "
                                   "repeats an expert (%s)", key, "set");
                    goto out;
                }
                seen[slot] = 1;
                pkgs[i].layer = layer;
                pkgs[i].expert = expert;
                pkgs[i].bytes = (uint64_t)bytes->num;
                memcpy(pkgs[i].sha256, raw, 32);
            }
        }
    }
    *pkgs_out = pkgs;
    pkgs = NULL;
    rc = 0;
out:
    free(pkgs);
    free(seen);
    json_free(root);
    free(buf);
    return rc;
}

/* ---- nonexpert.safetensors: strict header + whole-file hash ---- */
typedef struct { uint64_t begin, end; } MengerIdSpan;
static int menger_id_cmp_span(const void *a, const void *b) {
    const MengerIdSpan *x = (const MengerIdSpan *)a;
    const MengerIdSpan *y = (const MengerIdSpan *)b;
    return x->begin < y->begin ? -1 : x->begin > y->begin ? 1 : 0;
}
static int menger_id_dtype_esz(const char *dtype) {
    if (!strcmp(dtype, "BF16") || !strcmp(dtype, "F16")) return 2;
    if (!strcmp(dtype, "F32")) return 4;
    if (!strcmp(dtype, "I8") || !strcmp(dtype, "U8")) return 1;
    return 0;
}

static int menger_id_nonexpert(const char *dir, MengerQ30Identity *id,
                               char *err, size_t err_cap) {
    int fd; struct stat st;
    if (menger_id_open(dir, "nonexpert.safetensors", &fd, &st, err, err_cap))
        return -1;
    int rc = -1;
    char *hdr = NULL;
    jval *root = NULL;
    MengerIdSpan *spans = NULL;
    uint64_t fsize = (uint64_t)st.st_size;
    id->nonexpert_bytes = fsize;
    uint8_t raw_len[8];
    if (fsize < 10 || menger_id_pread_full(fd, raw_len, 8, 0)) {
        menger_id_fail(err, err_cap, "nonexpert.safetensors is too small "
                       "for a safetensors header (%s)", "header", "");
        goto out;
    }
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; i--) hlen = (hlen << 8) | raw_len[i];
    if (hlen < 2 || hlen > MENGER_ID_HEADER_MAX || hlen > fsize - 8) {
        menger_id_fail(err, err_cap, "nonexpert.safetensors header length "
                       "is out of bounds (%s)", "header", "");
        goto out;
    }
    hdr = (char *)malloc((size_t)hlen + 1);
    if (!hdr) {
        menger_id_fail(err, err_cap, "OOM reading nonexpert header (%s)",
                       "malloc", "");
        goto out;
    }
    if (menger_id_pread_full(fd, hdr, hlen, 8) ||
        memchr(hdr, 0, (size_t)hlen)) {
        menger_id_fail(err, err_cap, "nonexpert.safetensors header is "
                       "truncated or contains a NUL (%s)", "header", "");
        goto out;
    }
    hdr[hlen] = 0;
    /* ~11 nodes and ~150 string bytes per tensor at ~1400 tensors;
     * budgets keep header RSS bounded inside the 8 MiB byte cap. */
    root = json_parse_checked_budget(hdr, 131072, 4L << 20, 8);
    if (!root || root->t != J_OBJ || root->len < 1) {
        menger_id_fail(err, err_cap, "nonexpert.safetensors header is not "
                       "a JSON object (%s)", "header", "");
        goto out;
    }
    if (menger_id_no_dup_keys(root, "nonexpert.safetensors header",
                              err, err_cap))
        goto out;
    spans = (MengerIdSpan *)malloc((size_t)root->len * sizeof(MengerIdSpan));
    if (!spans) {
        menger_id_fail(err, err_cap, "OOM validating nonexpert header (%s)",
                       "malloc", "");
        goto out;
    }
    {
        uint64_t data_len = fsize - 8 - hlen;
        int n = 0;
        for (int i = 0; i < root->len; i++) {
            const char *name = root->keys[i];
            jval *t = root->kids[i];
            if (!strcmp(name, "__metadata__")) {
                int ok = t && t->t == J_OBJ &&
                         menger_id_no_dup_keys(t, "__metadata__",
                                               err, err_cap) == 0;
                for (int k = 0; ok && k < t->len; k++)
                    ok = t->kids[k] && t->kids[k]->t == J_STR;
                if (!ok) {
                    if (err && err_cap && !err[0])
                        menger_id_fail(err, err_cap,
                                       "nonexpert.safetensors "
                                       "__metadata__ is not a string map "
                                       "(%s)", "header", "");
                    goto out;
                }
                continue;
            }
            if (!*name || strlen(name) > 512) {
                menger_id_fail(err, err_cap, "nonexpert.safetensors tensor "
                               "name is empty or overlong (%s)",
                               "header", "");
                goto out;
            }
            for (const char *p = name; *p; p++)
                if ((unsigned char)*p < 0x20 || (unsigned char)*p == 0x7f) {
                    menger_id_fail(err, err_cap, "nonexpert.safetensors "
                                   "tensor name carries control bytes "
                                   "(%s)", "header", "");
                    goto out;
                }
            if (!t || t->t != J_OBJ || t->len != 3 ||
                menger_id_no_dup_keys(t, "nonexpert tensor", err, err_cap)) {
                if (err && err_cap && !err[0])
                    menger_id_fail(err, err_cap, "nonexpert.safetensors "
                                   "tensor %s is not exactly {dtype, "
                                   "shape, data_offsets}", name, "");
                goto out;
            }
            jval *dt = json_get(t, "dtype");
            jval *shp = json_get(t, "shape");
            jval *off = json_get(t, "data_offsets");
            int esz = (dt && dt->t == J_STR) ? menger_id_dtype_esz(dt->str)
                                             : 0;
            if (!esz || !shp || shp->t != J_ARR || shp->len < 1 ||
                shp->len > 8 || !off || off->t != J_ARR || off->len != 2) {
                menger_id_fail(err, err_cap, "nonexpert.safetensors tensor "
                               "%s has an unread dtype or malformed "
                               "shape/data_offsets", name, "");
                goto out;
            }
            uint64_t numel = 1;
            int bad = 0;
            for (int k = 0; k < shp->len && !bad; k++) {
                if (!menger_id_is_int(shp->kids[k], 1, 2147483647.0)) {
                    bad = 1;
                } else {
                    uint64_t d = (uint64_t)shp->kids[k]->num;
                    if (numel > UINT64_MAX / d) bad = 1;
                    else numel *= d;
                }
            }
            if (!menger_id_is_int(off->kids[0], 0, 9.0e18) ||
                !menger_id_is_int(off->kids[1], 0, 9.0e18))
                bad = 1;
            if (bad) {
                menger_id_fail(err, err_cap, "nonexpert.safetensors tensor "
                               "%s shape/offsets are not positive exact "
                               "integers", name, "");
                goto out;
            }
            uint64_t begin = (uint64_t)off->kids[0]->num;
            uint64_t end = (uint64_t)off->kids[1]->num;
            if (end < begin || end > data_len ||
                numel > UINT64_MAX / (uint64_t)esz ||
                numel * (uint64_t)esz != end - begin) {
                menger_id_fail(err, err_cap, "nonexpert.safetensors tensor "
                               "%s byte span disagrees with shape*dtype "
                               "or leaves the file", name, "");
                goto out;
            }
            spans[n].begin = begin;
            spans[n].end = end;
            n++;
        }
        if (n < 1) {
            menger_id_fail(err, err_cap, "nonexpert.safetensors holds no "
                           "tensors (%s)", "header", "");
            goto out;
        }
        id->n_tensors = n;
        /* Exact coverage: sorted spans must tile [0, data_len). An
         * overlap aliases two tensors onto the same bytes; a gap or
         * trailing bytes mean the file is not the one its header
         * describes. */
        qsort(spans, (size_t)n, sizeof(MengerIdSpan), menger_id_cmp_span);
        uint64_t at = 0;
        for (int i = 0; i < n; i++) {
            if (spans[i].begin != at) {
                menger_id_fail(err, err_cap, "nonexpert.safetensors data "
                               "spans overlap or leave a gap (%s)",
                               "header", "");
                goto out;
            }
            at = spans[i].end;
        }
        if (at != data_len) {
            menger_id_fail(err, err_cap, "nonexpert.safetensors has "
                           "trailing bytes its header does not describe "
                           "(%s)", "header", "");
            goto out;
        }
    }
    if (menger_id_hash_fd(fd, fsize, id->nonexpert_sha256,
                          "nonexpert.safetensors", err, err_cap))
        goto out;
    if (menger_id_stable(fd, &st, "nonexpert.safetensors", err, err_cap))
        goto out;
    rc = 0;
out:
    free(spans);
    json_free(root);
    free(hdr);
    close(fd);
    return rc;
}

/* gguf.json steers main() onto the GGUF path before load_cfg, so a
 * Menger directory carrying one would never reach this gate from
 * main(); main refuses it there, and the scan below refuses it here
 * too (Segment open has no GGUF branch and would otherwise ignore
 * the file that changes what main() does with the same directory).
 *
 * st_init indexes EVERY *.safetensors name in the directory — its
 * scan matches on the ".safetensors" suffix, so a file named exactly
 * ".safetensors" is a shard too — and consults
 * model.safetensors.index.json to resolve duplicate tensor names.
 * In a Menger directory the only shard may be nonexpert.safetensors
 * and no overlay index may exist: either would let extra bytes
 * replace a tensor (lm_head included) under an unchanged identity. */
static int menger_id_no_extra_shards(const char *dir, char *err,
                                     size_t err_cap) {
    DIR *d = opendir(dir);
    if (!d)
        return menger_id_fail(err, err_cap, "cannot list %.300s (%s)",
                              dir, strerror(errno));
    /* Deterministic priority, not readdir order: gguf.json (it
     * changes which engine path runs at all), then the overlay
     * index (it picks the bytes), then an extra shard. The same
     * directory must refuse with the same name on every fs. */
    int have_gguf = 0, have_index = 0;
    char extra[256] = "";
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        size_t n = strlen(e->d_name);
        if (!strcmp(e->d_name, "gguf.json"))
            have_gguf = 1;
        else if (!strcmp(e->d_name, "model.safetensors.index.json"))
            have_index = 1;
        else if (n >= 12 && !strcmp(e->d_name + n - 12, ".safetensors") &&
                 strcmp(e->d_name, "nonexpert.safetensors") != 0 &&
                 !extra[0])
            snprintf(extra, sizeof extra, "%s", e->d_name);
    }
    closedir(d);
    if (have_gguf)
        return menger_id_fail(err, err_cap, "gguf.json beside "
                              "manifest.json/nonexpert.safetensors -- "
                              "it would steer main() onto the GGUF "
                              "path and skip this identity gate (%s)",
                              "refusing", "");
    if (have_index)
        return menger_id_fail(err, err_cap, "model.safetensors.index.json "
                              "beside nonexpert.safetensors -- its "
                              "overlay map would pick tensor bytes the "
                              "identity does not bind (%s)",
                              "refusing", "");
    if (extra[0])
        return menger_id_fail(err, err_cap, "extra safetensors shard "
                              "\"%s\" beside nonexpert.safetensors -- "
                              "it would silently join the model",
                              extra, "");
    return 0;
}

/* ---- open-time verification of every expert package ---- */
typedef struct {
    const char *dir;
    const MengerIdPackage *pkgs;
    int n;
    int next;              /* next package index, under mx */
    int stop;              /* an error is recorded; take no new work */
    int err_index;         /* lowest failing index, under mx */
    char err[512];
    pthread_mutex_t mx;
} MengerIdVerify;

static void menger_id_verify_one(MengerIdVerify *v, int i) {
    const MengerIdPackage *pkg = &v->pkgs[i];
    char name[64], err[512];
    err[0] = 0;
    if (q30p_package_name(name, sizeof name, pkg->layer, pkg->expert) < 0) {
        snprintf(err, sizeof err, "package L%uE%u has no canonical name",
                 pkg->layer, pkg->expert);
    } else {
        int fd; struct stat st;
        if (menger_id_open(v->dir, name, &fd, &st, err, sizeof err) == 0) {
            if ((uint64_t)st.st_size != pkg->bytes) {
                snprintf(err, sizeof err,
                         "%s is %lld bytes, manifest package_bytes says "
                         "%llu -- mixed catalogue, refusing", name,
                         (long long)st.st_size,
                         (unsigned long long)pkg->bytes);
            } else {
                uint8_t sha[32];
                if (menger_id_hash_fd(fd, pkg->bytes, sha, name,
                                      err, sizeof err) == 0 &&
                    menger_id_stable(fd, &st, name, err, sizeof err) == 0 &&
                    memcmp(sha, pkg->sha256, 32) != 0) {
                    char got[65], want[65];
                    menger_id_hex(sha, got);
                    menger_id_hex(pkg->sha256, want);
                    snprintf(err, sizeof err,
                             "%s sha256 %s, manifest package_sha256 says "
                             "%s -- mixed catalogue, refusing",
                             name, got, want);
                }
            }
            close(fd);
        }
    }
    if (err[0]) {
        pthread_mutex_lock(&v->mx);
        if (v->err_index < 0 || i < v->err_index) {
            v->err_index = i;
            snprintf(v->err, sizeof v->err, "%s", err);
        }
        v->stop = 1;
        pthread_mutex_unlock(&v->mx);
    }
}

static void *menger_id_verify_worker(void *arg) {
    MengerIdVerify *v = (MengerIdVerify *)arg;
    for (;;) {
        pthread_mutex_lock(&v->mx);
        int i = (v->stop || v->next >= v->n) ? -1 : v->next++;
        pthread_mutex_unlock(&v->mx);
        if (i < 0) return NULL;
        menger_id_verify_one(v, i);
    }
}

/* Available parallelism for the verification pool: the minimum of
 * what the host actually grants — CPU affinity mask, cgroup CPU
 * quota, online CPUs. Online CPUs alone oversubscribe a container
 * pinned to 2 cores on a 64-core host, and a quota of 2.5 CPUs is
 * not 64 workers either. Read from /proc and /sys directly (no
 * sched_getaffinity: it needs _GNU_SOURCE, which a TU including
 * this header may not have defined before its own includes).
 * Anything unreadable simply does not vote; the result is >= 1. */
static long menger_id_cpus_allowed(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[1024];
    long total = 0;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "Cpus_allowed_list:", 18) != 0) continue;
        const char *p = line + 18;
        while (*p == ' ' || *p == '\t') p++;
        total = 0;
        int ok = 1;
        while (*p && *p != '\n') {
            char *end = NULL;
            long lo = strtol(p, &end, 10);
            if (end == p || lo < 0 || lo > (1L << 20)) { ok = 0; break; }
            long hi = lo;
            p = end;
            if (*p == '-') {
                hi = strtol(p + 1, &end, 10);
                if (end == p + 1 || hi < lo || hi > (1L << 20)) {
                    ok = 0; break;
                }
                p = end;
            }
            total += hi - lo + 1;
            if (*p == ',') { p++; continue; }
            if (*p && *p != '\n' && *p != '\r') ok = 0;
            break;
        }
        if (!ok || total < 1) total = 0;
        break;
    }
    fclose(f);
    return total;
}

/* One cgroup quota file pair -> ceil(quota/period) CPUs, 0 = no vote
 * (unlimited, absent or unreadable). v2 cpu.max is "quota period"
 * or "max period" in one file; v1 splits quota/period over two. */
static long menger_id_cgroup_quota_v2(const char *dir) {
    char path[1024];
    if (snprintf(path, sizeof path, "%s/cpu.max", dir) >= (int)sizeof path)
        return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char a[64], b[64];
    int n = fscanf(f, "%63s %63s", a, b);
    fclose(f);
    if (n != 2 || !strcmp(a, "max")) return 0;
    char *ea = NULL, *eb = NULL;
    long long quota = strtoll(a, &ea, 10);
    long long period = strtoll(b, &eb, 10);
    if (!ea || *ea || !eb || *eb || quota < 1 || period < 1) return 0;
    return (long)((quota + period - 1) / period);
}
static long menger_id_cgroup_quota_v1(const char *dir) {
    char path[1024];
    long long vals[2];
    static const char *names[2] = {"cpu.cfs_quota_us", "cpu.cfs_period_us"};
    for (int i = 0; i < 2; i++) {
        if (snprintf(path, sizeof path, "%s/%s", dir, names[i]) >=
            (int)sizeof path)
            return 0;
        FILE *f = fopen(path, "r");
        if (!f) return 0;
        int ok = fscanf(f, "%lld", &vals[i]) == 1;
        fclose(f);
        if (!ok) return 0;
    }
    if (vals[0] < 1 || vals[1] < 1) return 0;   /* quota -1: unlimited */
    return (long)((vals[0] + vals[1] - 1) / vals[1]);
}

/* The process's own cgroup (v2 unified line, else the v1 cpu line),
 * quota-checked at every ancestor up to the mount root: a limit set
 * on a parent slice binds just as much as one on the leaf. */
static long menger_id_cgroup_cpus(void) {
    FILE *f = fopen("/proc/self/cgroup", "r");
    if (!f) return 0;
    char line[1024], rel[768];
    rel[0] = 0;
    int v2 = 0;
    while (fgets(line, sizeof line, f)) {
        char *c1 = strchr(line, ':');
        char *c2 = c1 ? strchr(c1 + 1, ':') : NULL;
        if (!c2) continue;
        const char *path = c2 + 1;
        size_t len = strcspn(path, "\r\n");
        if (len >= sizeof rel) continue;
        if (line[0] == '0' && c1 == line + 1 && c2 == line + 2) {
            memcpy(rel, path, len); rel[len] = 0; v2 = 1; break;
        }
        if (!rel[0] && strstr(line, "cpu")) {
            memcpy(rel, path, len); rel[len] = 0;
        }
    }
    fclose(f);
    if (!rel[0]) return 0;
    const char *root = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/cpu";
    long best = 0;
    for (;;) {
        char dir[1024];
        if (snprintf(dir, sizeof dir, "%s%s", root, rel) < (int)sizeof dir) {
            long q = v2 ? menger_id_cgroup_quota_v2(dir)
                        : menger_id_cgroup_quota_v1(dir);
            if (q > 0 && (best == 0 || q < best)) best = q;
        }
        if (!strcmp(rel, "/") || !rel[0]) break;
        char *slash = strrchr(rel, '/');
        if (!slash) break;
        if (slash == rel) rel[1] = 0;
        else *slash = 0;
    }
    return best;
}

static long menger_id_available_parallelism(void) {
    long best = sysconf(_SC_NPROCESSORS_ONLN);
    if (best < 1) best = 1;
    long affinity = menger_id_cpus_allowed();
    if (affinity > 0 && affinity < best) best = affinity;
    long quota = menger_id_cgroup_cpus();
    if (quota > 0 && quota < best) best = quota;
    return best < 1 ? 1 : best;
}

/* Worker count: available parallelism, clamped by the package
 * count. COLI_MENGER_VERIFY_THREADS may only LOWER the pool
 * (reserve cores for the host); a value above available
 * parallelism clamps to it instead of widening the pool to
 * thousands of threads on a pinned container — the actual count
 * lands in id->verify_threads and the caller's log line. A
 * malformed value refuses loudly rather than silently picking a
 * number. */
static int menger_id_verify_threads(int n_pkgs, char *err, size_t err_cap) {
    long avail = menger_id_available_parallelism();
    long want = avail;
    /* B1.4: COLI_MENGER_THREADS is the one reservation knob for
     * every Menger pool; the verify-specific env may lower further.
     * Neither may widen past available parallelism. */
    static const char *const envs[] = {
        "COLI_MENGER_THREADS", "COLI_MENGER_VERIFY_THREADS", NULL
    };
    for (int i = 0; envs[i]; i++) {
        const char *env = getenv(envs[i]);
        if (env && *env) {
            char *end = NULL;
            errno = 0;
            long asked = strtol(env, &end, 10);
            if (errno || !end || *end || asked < 1) {
                menger_id_fail(err, err_cap, "%s=%s is not a "
                               "positive thread count", envs[i], env);
                return -1;
            }
            if (asked < want) want = asked;
        }
    }
    if (want > n_pkgs) want = n_pkgs;
    if (want < 1) want = 1;
    return (int)want;
}

static double menger_id_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

/* Verify all packages; fills id->packages_verified/package_bytes_total/
 * verify_threads/verify_seconds. thread_cap > 0 additionally caps the
 * pool (the caller reserved one thread of the same available-
 * parallelism budget for the overlapped nonexpert hash, B2.1).
 * 0 ok, -1 refusal with message. */
static int menger_id_verify_packages(const char *dir,
                                     const MengerIdPackage *pkgs, int n,
                                     MengerQ30Identity *id, int thread_cap,
                                     char *err, size_t err_cap) {
    int threads = menger_id_verify_threads(n, err, err_cap);
    if (threads < 0) return -1;
    if (thread_cap > 0 && threads > thread_cap) threads = thread_cap;
    MengerIdVerify v;
    memset(&v, 0, sizeof v);
    v.dir = dir; v.pkgs = pkgs; v.n = n; v.err_index = -1;
    pthread_mutex_init(&v.mx, NULL);
    double t0 = menger_id_now_s();
    pthread_t *pool = NULL;
    int created = 0;
    if (threads > 1)
        pool = (pthread_t *)malloc((size_t)(threads - 1) * sizeof(pthread_t));
    if (pool) {
        /* B1.4 fault injection: a spawn failure degrades to the
         * calling thread alone, never a panic. */
        const char *fail = getenv("COLI_MENGER_FAIL_THREAD_SPAWN");
        int inject = fail && !strcmp(fail, "1");
        for (int i = 0; i < threads - 1; i++) {
            if (inject ||
                pthread_create(&pool[i], NULL, menger_id_verify_worker,
                               &v) != 0)
                break;   /* fewer workers: the queue still drains */
            created++;
        }
        if (created < threads - 1)
            fprintf(stderr, "[menger] package verification pool "
                    "degraded: %d of %d worker threads started "
                    "(spawn failure); the calling thread verifies "
                    "the rest\n", created + 1, threads);
    }
    menger_id_verify_worker(&v);   /* the calling thread works too */
    for (int i = 0; i < created; i++) pthread_join(pool[i], NULL);
    free(pool);
    id->verify_seconds = menger_id_now_s() - t0;
    id->verify_threads = created + 1;
    pthread_mutex_destroy(&v.mx);
    if (v.err_index >= 0)
        return menger_id_fail(err, err_cap, "expert package "
                              "verification: %s", v.err, "");
    id->packages_verified = n;
    id->package_bytes_total = 0;
    for (int i = 0; i < n; i++) id->package_bytes_total += pkgs[i].bytes;
    return 0;
}

static void menger_id_feed(EvidenceSha256 *s, const void *data, size_t len) {
    uint8_t len_le[8];
    uint64_t n = (uint64_t)len;
    for (int i = 0; i < 8; i++) len_le[i] = (uint8_t)(n >> (8 * i));
    evidence_sha256_update(s, len_le, sizeof len_le);
    evidence_sha256_update(s, data, len);
}

/* Hash an optional small file: absent (ENOENT) is a distinct identity
 * component, any other failure refuses. */
static int menger_id_hash_optional(const char *dir, const char *name,
                                   uint64_t max_bytes, uint8_t sha_out[32],
                                   int *present, char *err, size_t err_cap) {
    char path[4096];
    if (menger_id_path(path, sizeof path, dir, name, err, err_cap))
        return -1;
    struct stat st;
    if (stat(path, &st) != 0) {
        if (errno == ENOENT) { *present = 0; return 0; }
        return menger_id_fail(err, err_cap, "cannot stat %.300s (%s)",
                              path, strerror(errno));
    }
    char *buf = NULL; uint64_t len = 0;
    if (menger_id_read_small(dir, name, max_bytes, &buf, &len, sha_out,
                             err, err_cap))
        return -1;
    free(buf);
    *present = 1;
    return 0;
}

/* B2.1 startup overlap: the nonexpert hash is a single sequential
 * SHA-256 stream over ~3 GB (scalar SHA, no chunk parallelism
 * possible without changing the digest), and it used to run AFTER
 * the parallel package verification, adding its whole wall time to
 * startup. It now runs on one thread of the same available-
 * parallelism budget while the package pool uses the rest: same
 * bytes hashed, same digests, same refusals, total threads never
 * above the budget. The job writes only the nonexpert fields of
 * *id; the package pool writes only the verify fields; the caller
 * joins before reading either. */
typedef struct {
    const char *dir;
    MengerQ30Identity *id;
    int rc;
    char err[512];
} MengerIdNonexpertJob;

static void *menger_id_nonexpert_worker(void *arg) {
    MengerIdNonexpertJob *job = (MengerIdNonexpertJob *)arg;
    job->rc = menger_id_nonexpert(job->dir, job->id,
                                  job->err, sizeof job->err);
    return NULL;
}

/* Compute the identity of the Menger directory `dir` for the geometry
 * n_layers x n_experts (from meta/config; the manifest entry set must
 * match it exactly and every package is verified at open). 0 ok, -1
 * with a message in err on any structural problem; `id` is then
 * unusable. */
static inline int menger_q30_identity_compute(const char *dir,
                                              int n_layers, int n_experts,
                                              MengerQ30Identity *id,
                                              char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!dir || !*dir || !id)
        return menger_id_fail(err, err_cap, "no model directory (%s)",
                              "identity", "");
    if (n_layers < 1 || n_layers > MENGER_ID_MAX_LAYERS ||
        n_experts < 1 || n_experts > MENGER_ID_MAX_EXPERTS)
        return menger_id_fail(err, err_cap, "geometry %s is outside the "
                              "identity gate's bounds", "layers/experts", "");
    memset(id, 0, sizeof *id);
    (void)json_parse;   /* json.h's legacy entry: unused in this TU
                         * (checked parsing only), referenced so
                         * -Wunused-function stays clean standalone */
    (void)json_parse_checked;   /* budgeted variant only, same reason */
    MengerIdPackage *pkgs = NULL;
    int rc = -1;
    if (menger_id_manifest(dir, n_layers, n_experts, id, &pkgs,
                           err, err_cap))
        goto out;
    if (menger_id_no_extra_shards(dir, err, err_cap)) goto out;
    {
        /* Overlap the nonexpert hash with package verification when
         * the thread budget has a spare thread (see the job comment
         * above). Spawn failure (or the B1.4 fault injection) degrades
         * to the sequential order; error precedence is preserved:
         * a package refusal is reported before a nonexpert one. */
        int budget = menger_id_verify_threads(id->n_entries, err, err_cap);
        if (budget < 0) goto out;
        MengerIdNonexpertJob job;
        memset(&job, 0, sizeof job);
        job.dir = dir; job.id = id; job.rc = -1;
        pthread_t ne_thread;
        const char *fail = getenv("COLI_MENGER_FAIL_THREAD_SPAWN");
        int overlapped = budget >= 2 && !(fail && !strcmp(fail, "1")) &&
            pthread_create(&ne_thread, NULL,
                           menger_id_nonexpert_worker, &job) == 0;
        int pkg_rc = menger_id_verify_packages(
            dir, pkgs, id->n_entries, id,
            overlapped ? budget - 1 : 0, err, err_cap);
        if (overlapped) pthread_join(ne_thread, NULL);
        if (pkg_rc) goto out;
        if (overlapped) {
            if (job.rc) {
                if (err && err_cap)
                    snprintf(err, err_cap, "%s", job.err);
                goto out;
            }
        } else if (menger_id_nonexpert(dir, id, err, err_cap)) {
            goto out;
        }
    }
    {
        char *buf = NULL; uint64_t len = 0;
        if (menger_id_read_small(dir, "config.json", MENGER_ID_CONFIG_MAX,
                                 &buf, &len, id->config_sha256,
                                 err, err_cap))
            goto out;
        free(buf);
        buf = NULL;
        if (menger_id_read_small(dir, "qwen36_meta.json",
                                 MENGER_ID_META_MAX, &buf, &len,
                                 id->meta_sha256, err, err_cap))
            goto out;
        free(buf);
    }
    if (menger_id_hash_optional(dir, "generation_config.json",
                                MENGER_ID_GENCFG_MAX,
                                id->generation_config_sha256,
                                &id->has_generation_config, err, err_cap))
        goto out;
    if (menger_id_hash_optional(dir, "tokenizer_config.json",
                                MENGER_ID_TOKCFG_MAX,
                                id->tokenizer_config_sha256,
                                &id->has_tokenizer_config, err, err_cap))
        goto out;
    if (menger_id_hash_optional(dir, "chat_template.jinja",
                                MENGER_ID_CHATTPL_MAX,
                                id->chat_template_sha256,
                                &id->has_chat_template, err, err_cap))
        goto out;
    {
        int fd; struct stat st;
        if (menger_id_open(dir, "tokenizer.json", &fd, &st, err, err_cap))
            goto out;
        int bad = (uint64_t)st.st_size > MENGER_ID_TOKENIZER_MAX ||
                  st.st_size < 2;
        if (!bad)
            bad = menger_id_hash_fd(fd, (uint64_t)st.st_size,
                                    id->tokenizer_sha256, "tokenizer.json",
                                    err, err_cap) != 0;
        if (!bad)
            bad = menger_id_stable(fd, &st, "tokenizer.json",
                                   err, err_cap) != 0;
        close(fd);
        if (bad) {
            if (err && err_cap && !err[0])
                menger_id_fail(err, err_cap, "tokenizer.json size is out "
                               "of bounds (%s)", "tokenizer", "");
            goto out;
        }
    }
    {
        EvidenceSha256 s;
        evidence_sha256_init(&s);
        /* /2: meta + generation_config joined the bound files and the
         * layer/expert shape joined the words. /3: tokenizer_config +
         * chat_template joined (the gateway's chat-renderer pick). */
        static const char domain[] = "menger-q30p-identity/3";
        menger_id_feed(&s, domain, sizeof domain - 1);
        menger_id_feed(&s, id->repo, strlen(id->repo));
        menger_id_feed(&s, id->revision, strlen(id->revision));
        uint8_t words[20];   /* little-endian, so the identity is the
                              * same digest on any host */
        uint32_t vals[5] = {(uint32_t)id->format_version,
                            (uint32_t)id->group, (uint32_t)id->n_entries,
                            (uint32_t)n_layers, (uint32_t)n_experts};
        for (int i = 0; i < 5; i++)
            for (int k = 0; k < 4; k++)
                words[4 * i + k] = (uint8_t)(vals[i] >> (8 * k));
        menger_id_feed(&s, words, sizeof words);
        static const uint8_t levels[5] = {0, 2, 4, 6, 8};
        menger_id_feed(&s, levels, sizeof levels);
        menger_id_feed(&s, id->manifest_sha256, 32);
        menger_id_feed(&s, id->nonexpert_sha256, 32);
        menger_id_feed(&s, id->config_sha256, 32);
        menger_id_feed(&s, id->meta_sha256, 32);
        {
            uint8_t present = id->has_generation_config ? 1 : 0;
            menger_id_feed(&s, &present, 1);
            if (present)
                menger_id_feed(&s, id->generation_config_sha256, 32);
        }
        menger_id_feed(&s, id->tokenizer_sha256, 32);
        {
            uint8_t present = id->has_tokenizer_config ? 1 : 0;
            menger_id_feed(&s, &present, 1);
            if (present)
                menger_id_feed(&s, id->tokenizer_config_sha256, 32);
            present = id->has_chat_template ? 1 : 0;
            menger_id_feed(&s, &present, 1);
            if (present)
                menger_id_feed(&s, id->chat_template_sha256, 32);
        }
        evidence_sha256_final(&s, id->digest);
        menger_id_hex(id->digest, id->hex);
    }
    rc = 0;
out:
    free(pkgs);
    return rc;
}
#endif
