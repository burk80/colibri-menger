/* B1.3 cache identity: synthetic Menger directory -> identity digest.
 *
 * Proof shape from the checklist: change the revision in the manifest
 * and the identity changes, so a slot stamped with the old identity
 * can never answer for the new model (menger_q30_identity_match is
 * the slot lookup's comparison); a corrupt nonexpert header is
 * rejected before any weight byte is trusted. Also: repo, config,
 * tokenizer, nonexpert data and manifest entry hashes all feed the
 * digest; structural corruption in manifest/header refuses loudly.
 *
 * Build/run:
 *   cc -O1 -Wall -Wextra -Werror -o /tmp/t_id \
 *      c/tests/test_menger_q30_identity.c -lm -lpthread && /tmp/t_id
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include "../menger_q30_identity.h"

static int fails = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL %s\n", msg); fails++; } \
    else printf("ok %s\n", msg); \
} while (0)

static char dir[512];

static int write_text(const char *name, const char *text) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fwrite(text, 1, strlen(text), f) == strlen(text);
    fclose(f);
    return ok ? 0 : -1;
}
static int write_bytes(const char *name, const uint8_t *buf, size_t len) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fwrite(buf, 1, len, f) == len;
    fclose(f);
    return ok ? 0 : -1;
}

/* Packages are real files whose bytes hash to the manifest values:
 * open-time verification must pass for the valid dir and refuse a
 * same-size byte flip. Geometry is 1 layer x 2 experts. */
static uint8_t pkg_data[2][100];
static char pkg_sha[2][65];
static const char *PKG_NAMES[2] = {"layer00-expert000.q30p",
                                   "layer00-expert001.q30p"};

static void write_manifest(const char *revision) {
    char manifest[2048];
    snprintf(manifest, sizeof manifest,
             "{\"repo\":\"synthetic/qwen30\",\"revision\":\"%s\","
             "\"group\":128,\"levels\":[0,2,4,6,8],\"entries\":{"
             "\"L0E0\":{\"package\":\"layer00-expert000.q30p\","
             "\"package_bytes\":100,\"package_sha256\":\"%s\","
             "\"gate_cosine\":{\"2\":0.927,\"4\":0.994,\"6\":0.999,\"8\":0.9994}},"
             "\"L0E1\":{\"package\":\"layer00-expert001.q30p\","
             "\"package_bytes\":100,\"package_sha256\":\"%s\"}}}",
             revision, pkg_sha[0], pkg_sha[1]);
    write_text("manifest.json", manifest);
}

/* Valid nonexpert: __metadata__ + two BF16 tensors tiling the data. */
static size_t build_nonexpert(uint8_t *buf, const char *header,
                              const uint8_t *data, size_t data_len) {
    uint64_t hlen = strlen(header);
    memcpy(buf, &hlen, 8);
    memcpy(buf + 8, header, (size_t)hlen);
    memcpy(buf + 8 + hlen, data, data_len);
    return 8 + (size_t)hlen + data_len;
}
static const char *NE_HEADER =
    "{\"__metadata__\":{\"format\":\"pt\"},"
    "\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],"
    "\"data_offsets\":[0,64]},"
    "\"model.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[8],"
    "\"data_offsets\":[64,80]}}";
static uint8_t ne_data[80];

static void write_valid_dir(const char *revision) {
    for (int e = 0; e < 2; e++) {
        for (int i = 0; i < 100; i++)
            pkg_data[e][i] = (uint8_t)(e * 31 + i * 7 + 3);
        evidence_sha256_hex(pkg_data[e], 100, pkg_sha[e]);
        write_bytes(PKG_NAMES[e], pkg_data[e], 100);
    }
    write_manifest(revision);
    write_text("config.json", "{\"hidden_size\":128}");
    write_text("qwen36_meta.json", "{\"menger_q30p\":true}");
    write_text("tokenizer.json", "{\"model\":{\"vocab\":{}}}");
    char path[1024];
    snprintf(path, sizeof path, "%s/generation_config.json", dir);
    unlink(path);
    snprintf(path, sizeof path, "%s/tokenizer_config.json", dir);
    unlink(path);
    snprintf(path, sizeof path, "%s/chat_template.jinja", dir);
    unlink(path);
    snprintf(path, sizeof path, "%s/gguf.json", dir);
    unlink(path);
    for (int i = 0; i < 80; i++) ne_data[i] = (uint8_t)(i * 7 + 1);
    static uint8_t buf[4096];
    size_t len = build_nonexpert(buf, NE_HEADER, ne_data, sizeof ne_data);
    write_bytes("nonexpert.safetensors", buf, len);
}

static int compute(MengerQ30Identity *id, char *err, size_t cap) {
    return menger_q30_identity_compute(dir, 1, 2, id, err, cap);
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/q30id-test-XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) { printf("FAIL mkdtemp %s\n", dir); return 1; }
    char err[512];
    MengerQ30Identity a, b;

    write_valid_dir("rev-one");
    CHECK(compute(&a, err, sizeof err) == 0, "valid dir identity computes");
    if (err[0]) printf("  err=%s\n", err);
    CHECK(!strcmp(a.repo, "synthetic/qwen30") &&
          !strcmp(a.revision, "rev-one") && a.format_version == 1 &&
          a.group == 128 && a.n_entries == 2 && a.n_tensors == 2,
          "repo/revision/format_version/group/entries/tensors parsed");
    CHECK(strlen(a.hex) == 64, "identity hex is a SHA-256");
    printf("identity rev-one: %s\n", a.hex);

    /* stable: same directory, same identity, slot stamp matches */
    CHECK(compute(&b, err, sizeof err) == 0 &&
          menger_q30_identity_match(b.digest, a.digest),
          "recompute is stable; resident slot would hit");

    /* THE checklist proof: revision change -> different identity ->
     * a slot stamped with the old model misses, never hits */
    write_valid_dir("rev-two");
    CHECK(compute(&b, err, sizeof err) == 0, "rev-two identity computes");
    CHECK(memcmp(a.digest, b.digest, 32) != 0,
          "revision change changes the identity");
    CHECK(!menger_q30_identity_match(b.digest, a.digest),
          "old slot stamp misses for the new revision");
    printf("identity rev-two: %s\n", b.hex);
    write_valid_dir("rev-one");

    /* every hashed file feeds the digest */
    write_text("config.json", "{\"hidden_size\":256}");
    CHECK(compute(&b, err, sizeof err) == 0 &&
          memcmp(a.digest, b.digest, 32) != 0, "config change re-identifies");
    write_valid_dir("rev-one");
    write_text("tokenizer.json", "{\"model\":{\"vocab\":{\"x\":1}}}");
    CHECK(compute(&b, err, sizeof err) == 0 &&
          memcmp(a.digest, b.digest, 32) != 0,
          "tokenizer change re-identifies");
    write_valid_dir("rev-one");
    {
        static uint8_t buf[4096];
        ne_data[40] ^= 0xff;   /* one data byte, header untouched */
        size_t len = build_nonexpert(buf, NE_HEADER, ne_data, sizeof ne_data);
        write_bytes("nonexpert.safetensors", buf, len);
        CHECK(compute(&b, err, sizeof err) == 0 &&
              memcmp(a.digest, b.digest, 32) != 0,
              "nonexpert data change re-identifies");
    }
    write_valid_dir("rev-one");
    {
        /* A manifest hash that does not match the package bytes is a
         * mixed catalogue: refuse, never re-identify and run. */
        char manifest[2048];
        snprintf(manifest, sizeof manifest,
                 "{\"repo\":\"synthetic/qwen30\",\"revision\":\"rev-one\","
                 "\"group\":128,\"levels\":[0,2,4,6,8],\"entries\":{"
                 "\"L0E0\":{\"package\":\"layer00-expert000.q30p\","
                 "\"package_bytes\":100,\"package_sha256\":\"%s\"},"
                 "\"L0E1\":{\"package\":\"layer00-expert001.q30p\","
                 "\"package_bytes\":100,\"package_sha256\":\"%s\"}}}",
                 "cccccccccccccccccccccccccccccccc"
                 "cccccccccccccccccccccccccccccccc", pkg_sha[1]);
        write_text("manifest.json", manifest);
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 &&
              strstr(err, "package_sha256") != NULL,
              "manifest hash != package bytes refused");
    }
    write_valid_dir("rev-one");
    {
        /* B2.1 overlap precedence: package AND nonexpert both corrupt
         * refuses with the package error, as the sequential order did
         * (the overlapped nonexpert thread must not win the race to
         * report). */
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", dir, PKG_NAMES[0]);
        FILE *f = fopen(path, "r+b");
        CHECK(f != NULL, "open package for byte flip");
        if (f) { fseek(f, 50, SEEK_SET); fputc(0xaa, f); fclose(f); }
        static uint8_t buf[4096];
        size_t len = build_nonexpert(buf, "not json at all.....",
                                     ne_data, sizeof ne_data);
        write_bytes("nonexpert.safetensors", buf, len);
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 &&
              strstr(err, "package_sha256") != NULL,
              "package+nonexpert corrupt: package error wins (overlap)");
    }
    write_valid_dir("rev-one");

    /* nonexpert streaming hash == one-shot SHA-256 of the file bytes */
    {
        char path[1024];
        snprintf(path, sizeof path, "%s/nonexpert.safetensors", dir);
        FILE *f = fopen(path, "rb");
        static uint8_t whole[4096];
        size_t n = fread(whole, 1, sizeof whole, f);
        fclose(f);
        char hex[65], want[65];
        evidence_sha256_hex(whole, n, hex);
        menger_id_hex(a.nonexpert_sha256, want);
        CHECK(!strcmp(hex, want), "nonexpert sha256 is the file's SHA-256");
    }

    /* corrupt nonexpert headers refuse (checklist proof 2) */
    {
        static const struct { const char *what, *header; size_t data; }
        cases[] = {
            {"header not JSON", "not json at all.....", 80},
            {"duplicate tensor name",
             "{\"w\":{\"dtype\":\"BF16\",\"shape\":[8],"
             "\"data_offsets\":[0,16]},\"w\":{\"dtype\":\"BF16\","
             "\"shape\":[8],\"data_offsets\":[16,32]}}", 32},
            {"overlapping spans",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[8],"
             "\"data_offsets\":[0,16]},\"b\":{\"dtype\":\"BF16\","
             "\"shape\":[8],\"data_offsets\":[8,24]}}", 24},
            {"gap between spans",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[8],"
             "\"data_offsets\":[0,16]},\"b\":{\"dtype\":\"BF16\","
             "\"shape\":[8],\"data_offsets\":[32,48]}}", 48},
            {"trailing bytes",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[8],"
             "\"data_offsets\":[0,16]}}", 32},
            {"offset past EOF",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[8],"
             "\"data_offsets\":[0,1600]}}", 80},
            {"shape/span mismatch",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[9],"
             "\"data_offsets\":[0,16]}}", 16},
            {"I8 shape/span mismatch (st.h skips this check)",
             "{\"a\":{\"dtype\":\"I8\",\"shape\":[9],"
             "\"data_offsets\":[0,16]}}", 16},
            {"unknown dtype",
             "{\"a\":{\"dtype\":\"F64\",\"shape\":[2],"
             "\"data_offsets\":[0,16]}}", 16},
            {"data_offsets length 3",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[8],"
             "\"data_offsets\":[0,16,16]}}", 16},
            {"extra tensor key",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[8],"
             "\"data_offsets\":[0,16],\"extra\":1}}", 16},
            {"zero dim",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[0],"
             "\"data_offsets\":[0,0]}}", 0},
            {"fractional offset",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[8],"
             "\"data_offsets\":[0.5,16.5]}}", 80},
            {"metadata not a string map",
             "{\"__metadata__\":{\"format\":3},"
             "\"a\":{\"dtype\":\"BF16\",\"shape\":[8],"
             "\"data_offsets\":[0,16]}}", 16},
            {"no tensors", "{\"__metadata__\":{\"format\":\"pt\"}}", 0},
        };
        static uint8_t buf[4096];
        for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
            size_t len = build_nonexpert(buf, cases[i].header, ne_data,
                                         cases[i].data);
            write_bytes("nonexpert.safetensors", buf, len);
            err[0] = 0;
            int rc = compute(&b, err, sizeof err);
            char msg[128];
            snprintf(msg, sizeof msg, "corrupt nonexpert refused: %s",
                     cases[i].what);
            CHECK(rc != 0 && err[0], msg);
            if (rc == 0) printf("  accepted %s\n", cases[i].what);
        }
        /* header length past EOF */
        write_valid_dir("rev-one");
        {
            uint64_t huge = 1ull << 40;
            char path[1024];
            snprintf(path, sizeof path, "%s/nonexpert.safetensors", dir);
            FILE *f = fopen(path, "r+b");
            fwrite(&huge, 8, 1, f);
            fclose(f);
            CHECK(compute(&b, err, sizeof err) != 0 && err[0],
                  "corrupt nonexpert refused: header length past EOF");
        }
    }
    write_valid_dir("rev-one");

    /* corrupt manifests refuse */
#define SHA_A "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    {
        static const struct { const char *what, *text; } cases[] = {
            {"duplicate top key",
             "{\"repo\":\"a/b\",\"repo\":\"a/c\",\"revision\":\"r\","
             "\"group\":128,\"levels\":[0,2,4,6,8],\"entries\":{}}"},
            {"unknown field",
             "{\"repo\":\"a/b\",\"revision\":\"r\",\"group\":128,"
             "\"levels\":[0,2,4,6,8],\"surprise\":1,\"entries\":{}}"},
            {"format_version 2",
             "{\"repo\":\"a/b\",\"revision\":\"r\",\"group\":128,"
             "\"levels\":[0,2,4,6,8],\"format_version\":2,\"entries\":{}}"},
            {"repo with space (log forgery)",
             "{\"repo\":\"a/b c\",\"revision\":\"r\",\"group\":128,"
             "\"levels\":[0,2,4,6,8],\"entries\":{}}"},
            {"group not power of two",
             "{\"repo\":\"a/b\",\"revision\":\"r\",\"group\":96,"
             "\"levels\":[0,2,4,6,8],\"entries\":{}}"},
            {"levels wrong",
             "{\"repo\":\"a/b\",\"revision\":\"r\",\"group\":128,"
             "\"levels\":[0,2,4,8],\"entries\":{}}"},
            {"entry package name mismatch",
             "{\"repo\":\"a/b\",\"revision\":\"r\",\"group\":128,"
             "\"levels\":[0,2,4,6,8],\"entries\":{\"L0E0\":{"
             "\"package\":\"../evil.q30p\",\"package_bytes\":1,"
             "\"package_sha256\":\"" SHA_A "\"}}}"},
            {"entry sha not hex",
             "{\"repo\":\"a/b\",\"revision\":\"r\",\"group\":128,"
             "\"levels\":[0,2,4,6,8],\"entries\":{\"L0E0\":{"
             "\"package\":\"layer00-expert000.q30p\",\"package_bytes\":1,"
             "\"package_sha256\":\"xyz\"}}}"},
            {"entry key not canonical",
             "{\"repo\":\"a/b\",\"revision\":\"r\",\"group\":128,"
             "\"levels\":[0,2,4,6,8],\"entries\":{\"L00E0\":{"
             "\"package\":\"layer00-expert000.q30p\",\"package_bytes\":1,"
             "\"package_sha256\":\"" SHA_A "\"}}}"},
            {"duplicate entry key",
             "{\"repo\":\"a/b\",\"revision\":\"r\",\"group\":128,"
             "\"levels\":[0,2,4,6,8],\"entries\":{"
             "\"L0E0\":{\"package\":\"layer00-expert000.q30p\","
             "\"package_bytes\":1,\"package_sha256\":\"" SHA_A "\"},"
             "\"L0E0\":{\"package\":\"layer00-expert000.q30p\","
             "\"package_bytes\":2,\"package_sha256\":\"" SHA_A "\"}}}"},
        };
        for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
            write_text("manifest.json", cases[i].text);
            err[0] = 0;
            int rc = compute(&b, err, sizeof err);
            char msg[128];
            snprintf(msg, sizeof msg, "corrupt manifest refused: %s",
                     cases[i].what);
            CHECK(rc != 0 && err[0], msg);
        }
        /* format_version present and correct is accepted */
        write_valid_dir("rev-one");
        char manifest[2048];
        snprintf(manifest, sizeof manifest,
                 "{\"repo\":\"synthetic/qwen30\",\"revision\":\"rev-one\","
                 "\"group\":128,\"levels\":[0,2,4,6,8],\"entries\":{"
                 "\"L0E0\":{\"package\":\"layer00-expert000.q30p\","
                 "\"package_bytes\":100,\"package_sha256\":\"%s\"},"
                 "\"L0E1\":{\"package\":\"layer00-expert001.q30p\","
                 "\"package_bytes\":100,\"package_sha256\":\"%s\"}}}",
                 pkg_sha[0], pkg_sha[1]);
        /* splice format_version in before the closing brace */
        char with_fv[2200];
        snprintf(with_fv, sizeof with_fv, "%.*s,\"format_version\":1}",
                 (int)strlen(manifest) - 1, manifest);
        write_text("manifest.json", with_fv);
        CHECK(compute(&b, err, sizeof err) == 0 && b.format_version == 1,
              "explicit format_version 1 accepted");
    }
    write_valid_dir("rev-one");

    /* missing tokenizer / extra shard refuse */
    {
        char path[1024];
        snprintf(path, sizeof path, "%s/tokenizer.json", dir);
        unlink(path);
        CHECK(compute(&b, err, sizeof err) != 0 && err[0],
              "missing tokenizer.json refused");
        write_valid_dir("rev-one");
        write_bytes("model.safetensors", ne_data, 16);
        CHECK(compute(&b, err, sizeof err) != 0 &&
              strstr(err, "extra safetensors") != NULL,
              "extra .safetensors shard refused");
        snprintf(path, sizeof path, "%s/model.safetensors", dir);
        unlink(path);
        CHECK(compute(&b, err, sizeof err) == 0 &&
              menger_q30_identity_match(b.digest, a.digest),
              "restored dir is the original identity again");
    }

    /* ---- B1.3 fix proofs: package verification ---- */
    write_valid_dir("rev-one");
    CHECK(compute(&b, err, sizeof err) == 0 &&
          b.packages_verified == 2 && b.package_bytes_total == 200 &&
          b.verify_threads >= 1 && b.verify_seconds >= 0.0,
          "all packages verified at open, stats recorded");
    printf("verify: %d packages %llu bytes %.4f s %d threads\n",
           b.packages_verified,
           (unsigned long long)b.package_bytes_total,
           b.verify_seconds, b.verify_threads);
    {
        /* same-size byte flip in a package: identity must not stay
         * silently valid -- the open refuses */
        uint8_t flipped[100];
        memcpy(flipped, pkg_data[1], 100);
        flipped[50] ^= 0xff;
        write_bytes(PKG_NAMES[1], flipped, 100);
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 &&
              strstr(err, "sha256") != NULL &&
              strstr(err, "mixed catalogue") != NULL,
              "same-size package byte flip refused");
        write_bytes(PKG_NAMES[1], pkg_data[1], 99);
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 &&
              strstr(err, "package_bytes") != NULL,
              "truncated package refused");
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", dir, PKG_NAMES[1]);
        unlink(path);
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 && err[0],
              "missing package refused");
    }
    write_valid_dir("rev-one");
    {
        /* exact entry set: same count, wrong members */
        char manifest[2048];
        snprintf(manifest, sizeof manifest,
                 "{\"repo\":\"synthetic/qwen30\",\"revision\":\"rev-one\","
                 "\"group\":128,\"levels\":[0,2,4,6,8],\"entries\":{"
                 "\"L0E0\":{\"package\":\"layer00-expert000.q30p\","
                 "\"package_bytes\":100,\"package_sha256\":\"%s\"},"
                 "\"L1E0\":{\"package\":\"layer01-expert000.q30p\","
                 "\"package_bytes\":100,\"package_sha256\":\"%s\"}}}",
                 pkg_sha[0], pkg_sha[1]);
        write_text("manifest.json", manifest);
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 &&
              strstr(err, "outside") != NULL,
              "same-count entry substitution L0E1->L1E0 refused");
        snprintf(manifest, sizeof manifest,
                 "{\"repo\":\"synthetic/qwen30\",\"revision\":\"rev-one\","
                 "\"group\":128,\"levels\":[0,2,4,6,8],\"entries\":{"
                 "\"L0E0\":{\"package\":\"layer00-expert000.q30p\","
                 "\"package_bytes\":100,\"package_sha256\":\"%s\"}}}",
                 pkg_sha[0]);
        write_text("manifest.json", manifest);
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 &&
              strstr(err, "entries count") != NULL,
              "incomplete entry set refused");
    }
    write_valid_dir("rev-one");
    {
        /* extra shard exactly ".safetensors" + index overlay */
        char path[1024];
        write_bytes(".safetensors", ne_data, 16);
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 &&
              strstr(err, "extra safetensors") != NULL,
              "shard named exactly .safetensors refused");
        snprintf(path, sizeof path, "%s/.safetensors", dir);
        unlink(path);
        write_text("model.safetensors.index.json",
                   "{\"weight_map\":{\"lm_head.weight\":\".safetensors\"}}");
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 &&
              strstr(err, "index.json") != NULL,
              "model.safetensors.index.json overlay refused");
        snprintf(path, sizeof path, "%s/model.safetensors.index.json", dir);
        unlink(path);
        CHECK(compute(&b, err, sizeof err) == 0 &&
              menger_q30_identity_match(b.digest, a.digest),
              "overlay removed: original identity again");
    }
    {
        /* meta + generation_config feed the digest */
        write_text("qwen36_meta.json", "{\"menger_q30p\":true,\"x\":1}");
        CHECK(compute(&b, err, sizeof err) == 0 &&
              memcmp(a.digest, b.digest, 32) != 0,
              "qwen36_meta.json change re-identifies");
        write_valid_dir("rev-one");
        CHECK(compute(&b, err, sizeof err) == 0 &&
              !b.has_generation_config,
              "generation_config absent is recorded");
        write_text("generation_config.json", "{\"eos_token_id\":151645}");
        CHECK(compute(&b, err, sizeof err) == 0 &&
              b.has_generation_config &&
              memcmp(a.digest, b.digest, 32) != 0,
              "generation_config appearing re-identifies");
        MengerQ30Identity g = b;
        write_text("generation_config.json", "{\"eos_token_id\":2}");
        CHECK(compute(&b, err, sizeof err) == 0 &&
              memcmp(g.digest, b.digest, 32) != 0,
              "generation_config change re-identifies");
    }
    write_valid_dir("rev-one");
    {
        /* verify thread env: reservation honoured, garbage refuses */
        setenv("COLI_MENGER_VERIFY_THREADS", "1", 1);
        CHECK(compute(&b, err, sizeof err) == 0 &&
              b.verify_threads == 1,
              "COLI_MENGER_VERIFY_THREADS=1 honoured");
        setenv("COLI_MENGER_VERIFY_THREADS", "0", 1);
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 &&
              strstr(err, "COLI_MENGER_VERIFY_THREADS") != NULL,
              "COLI_MENGER_VERIFY_THREADS=0 refused");
        setenv("COLI_MENGER_VERIFY_THREADS", "many", 1);
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 && err[0],
              "COLI_MENGER_VERIFY_THREADS=many refused");
        /* The env may only lower the pool: 6144 asked on a host
         * granting fewer cores clamps to available parallelism
         * (affinity/cgroup/online), never widens to 6144 threads.
         * Asked directly with a package count that does not bind. */
        long avail = menger_id_available_parallelism();
        long online = sysconf(_SC_NPROCESSORS_ONLN);
        CHECK(avail >= 1 && (online < 1 || avail <= online),
              "available parallelism within online CPUs");
        setenv("COLI_MENGER_VERIFY_THREADS", "6144", 1);
        err[0] = 0;
        int clamped = menger_id_verify_threads(100000, err, sizeof err);
        CHECK(clamped >= 1 && clamped <= avail,
              "COLI_MENGER_VERIFY_THREADS=6144 clamps to available");
        CHECK(compute(&b, err, sizeof err) == 0 &&
              b.verify_threads >= 1 && b.verify_threads <= avail,
              "verify pool never exceeds available parallelism");
        setenv("COLI_MENGER_VERIFY_THREADS", "99999999999999999999", 1);
        err[0] = 0;
        CHECK(menger_id_verify_threads(100000, err, sizeof err) < 0 &&
              err[0],
              "COLI_MENGER_VERIFY_THREADS overflow refused");
        unsetenv("COLI_MENGER_VERIFY_THREADS");
        CHECK(menger_id_verify_threads(100000, err, sizeof err) ==
              (avail > 100000 ? 100000 : (int)avail),
              "default verify pool is available parallelism");
    }
    {
        /* gguf.json in a Menger directory refuses: in main() it
         * would steer the open onto the GGUF path before this gate. */
        write_text("gguf.json", "{\"gguf\":\"model.gguf\"}");
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 &&
              strstr(err, "gguf.json") != NULL,
              "gguf.json beside manifest/nonexpert refused");
        char path[1024];
        snprintf(path, sizeof path, "%s/gguf.json", dir);
        unlink(path);
        CHECK(compute(&b, err, sizeof err) == 0 &&
              menger_q30_identity_match(b.digest, a.digest),
              "gguf.json removed: original identity again");
    }
    {
        /* tokenizer_config.json / chat_template.jinja feed the
         * digest: the gateway picks its chat renderer from them. */
        CHECK(compute(&b, err, sizeof err) == 0 &&
              !b.has_tokenizer_config && !b.has_chat_template,
              "tokenizer_config/chat_template absent recorded");
        write_text("tokenizer_config.json",
                   "{\"chat_template\":\"<|im_start|>\"}");
        CHECK(compute(&b, err, sizeof err) == 0 &&
              b.has_tokenizer_config &&
              memcmp(a.digest, b.digest, 32) != 0,
              "tokenizer_config appearing re-identifies");
        MengerQ30Identity t = b;
        write_text("tokenizer_config.json",
                   "{\"chat_template\":\"macro flint_text\"}");
        CHECK(compute(&b, err, sizeof err) == 0 &&
              memcmp(t.digest, b.digest, 32) != 0,
              "tokenizer_config change re-identifies");
        t = b;
        write_text("chat_template.jinja", "<|im_start|>{{ messages }}");
        CHECK(compute(&b, err, sizeof err) == 0 &&
              b.has_chat_template &&
              memcmp(t.digest, b.digest, 32) != 0,
              "chat_template appearing re-identifies");
        t = b;
        write_text("chat_template.jinja", "macro render_tool_response");
        CHECK(compute(&b, err, sizeof err) == 0 &&
              memcmp(t.digest, b.digest, 32) != 0,
              "chat_template change re-identifies");
        /* over the 4 MiB identity cap: refusal, not a hash of a
         * file the gateway must never read unbounded */
        char path[1024];
        snprintf(path, sizeof path, "%s/chat_template.jinja", dir);
        FILE *f = fopen(path, "wb");
        for (long i = 0; i < (long)MENGER_ID_CHATTPL_MAX + 1; i++)
            fputc('x', f);
        fclose(f);
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 && err[0],
              "over-cap chat_template refused");
        /* a FIFO in place of a bound file refuses, never hangs */
        unlink(path);
        CHECK(mkfifo(path, 0600) == 0, "mkfifo chat_template");
        err[0] = 0;
        CHECK(compute(&b, err, sizeof err) != 0 && err[0],
              "FIFO chat_template refused without hanging");
        unlink(path);
    }
    write_valid_dir("rev-one");
    {
        /* JSON amplification: a ~15 MiB manifest of tiny numbers must
         * refuse on the node budget with bounded RSS, not amplify
         * ~35x (the 32 MiB -> 1.13 GiB shape). */
        struct rusage before, after;
        getrusage(RUSAGE_SELF, &before);
        char path[1024];
        snprintf(path, sizeof path, "%s/manifest.json", dir);
        FILE *f = fopen(path, "wb");
        fputs("{\"repo\":\"a/b\",\"revision\":\"r\",\"group\":128,"
              "\"levels\":[", f);
        for (int i = 0; i < 7000000; i++) fputs("0,", f);
        fputs("0],\"entries\":{}}", f);
        fclose(f);
        err[0] = 0;
        int rc = compute(&b, err, sizeof err);
        getrusage(RUSAGE_SELF, &after);
        long delta_kb = after.ru_maxrss - before.ru_maxrss;
        printf("amplification manifest refused rc=%d rss delta %ld KiB\n",
               rc, delta_kb);
        CHECK(rc != 0 && err[0], "amplified manifest refused");
        CHECK(delta_kb < 64 * 1024,
              "amplified manifest RSS bounded (<64 MiB delta)");
    }
    write_valid_dir("rev-one");
    {
        /* nonexpert header amplification likewise */
        struct rusage before, after;
        getrusage(RUSAGE_SELF, &before);
        char path[1024];
        snprintf(path, sizeof path, "%s/nonexpert.safetensors", dir);
        FILE *f = fopen(path, "wb");
        uint64_t hlen = 2 + 1000000 * 6;   /* {"a":0,...} ~6 MB */
        fwrite(&hlen, 8, 1, f);
        fputc('{', f);
        for (int i = 0; i < 1000000; i++) fputs("\"a\":0,", f);
        fputs("\"a\":0}", f);
        fclose(f);
        err[0] = 0;
        int rc = compute(&b, err, sizeof err);
        getrusage(RUSAGE_SELF, &after);
        long delta_kb = after.ru_maxrss - before.ru_maxrss;
        printf("amplification header refused rc=%d rss delta %ld KiB\n",
               rc, delta_kb);
        CHECK(rc != 0 && err[0], "amplified nonexpert header refused");
        CHECK(delta_kb < 64 * 1024,
              "amplified header RSS bounded (<64 MiB delta)");
    }
    write_valid_dir("rev-one");

    {
        const char *names[] = {"manifest.json", "config.json",
                               "qwen36_meta.json", "tokenizer.json",
                               "nonexpert.safetensors",
                               "layer00-expert000.q30p",
                               "layer00-expert001.q30p"};
        char path[1024];
        for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
            snprintf(path, sizeof path, "%s/%s", dir, names[i]);
            unlink(path);
        }
        rmdir(dir);
    }
    if (fails) { printf("%d FAILURES\n", fails); return 1; }
    printf("all menger_q30_identity tests passed\n");
    return 0;
}
