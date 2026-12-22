#!/usr/bin/env python3
"""B1.1+B1.2 end-to-end, synthetic: a tiny-geometry Q30P directory
(hidden 128, but the pinned Qwen30 MoE geometry: 48 layers, 128
experts, topk 8, inter 768, group 128) runs through the real qwen36
binary at a fixed level; missing/inexplicit meta and a bad level env
fail loudly instead of falling back to DeltaNet defaults.

Router bias pins top-8 to experts 0..7, so only those packages are
full-geometry; the other 5760 are 64-byte stubs whose manifest
package_bytes/package_sha256 are exact (open-time verification binds
their bytes; geometry-on-load is covered by the routed packages and
the slot tests). A stub ever routed would refuse loudly on load.
Runs only with QWEN36_BIN=<built qwen36> (building the engine is not
this test's job):
    cc -O1 -fopenmp c/qwen36.c c/qwen36_tier.c -o /tmp/qwen36 -lm
    QWEN36_BIN=/tmp/qwen36 python3 c/tests/test_menger_q30_engine.py
QWEN36_SEGMENT_BIN=<test_menger_q30_segment, see its header> adds the
Segment/Edge-open gate test. Temp dirs are cleaned up (addCleanup).
"""
import hashlib
import json
import math
import os
import shutil
import struct
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "tools", "make_qwen30_meta.py")
BIN = os.environ.get("QWEN36_BIN")
SEG_BIN = os.environ.get("QWEN36_SEGMENT_BIN")
# Container (non-Menger) tiny-fixture logits, DUMP rows hashed. Recorded
# from the pre-guard-fix binary 2026-12-22: the Menger guards must not
# change container numerics by one bit.
CONTAINER_LOGITS_SHA256 = (
    "c9220f666c37eab6020c76ceb77969ede9e1345177c8480368df87892f36bf23")

HIDDEN, INTER, GROUP, VOCAB = 128, 768, 128, 256
CFG = {
    "model_type": "qwen3_moe", "hidden_size": HIDDEN,
    "num_hidden_layers": 48, "num_attention_heads": 1,
    "num_key_value_heads": 1, "head_dim": 128, "vocab_size": VOCAB,
    "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "num_experts": 128,
    "num_experts_per_tok": 8, "moe_intermediate_size": INTER,
    "norm_topk_prob": True, "attention_bias": False,
    "eos_token_id": 151645,
}
def stub_package(layer, expert):
    return (b"Q30P" + struct.pack("<HHII", 1, GROUP, layer, expert)
            + bytes([layer & 0xff, expert & 0xff]) * 24)


def manifest(revision="synthetic", entries=None):
    return {
        "repo": "synthetic/qwen30", "revision": revision,
        "group": GROUP, "levels": [0, 2, 4, 6, 8],
        "entries": entries or {},
    }


def bf16(vals):
    return b"".join(struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16)
                    for v in vals)


def det(n, seed, scale=0.05):
    return [scale * math.sin(seed + i * 0.6180339887) for i in range(n)]


def write_nonexpert(path):
    tensors = {}

    def add(name, shape, vals):
        tensors[name] = (shape, bf16(vals))

    add("model.embed_tokens.weight", [VOCAB, HIDDEN], det(VOCAB * HIDDEN, 1))
    add("lm_head.weight", [VOCAB, HIDDEN], det(VOCAB * HIDDEN, 2))
    add("model.norm.weight", [HIDDEN], [1.0] * HIDDEN)
    for l in range(48):
        p = f"model.layers.{l}."
        add(p + "input_layernorm.weight", [HIDDEN], [1.0] * HIDDEN)
        add(p + "post_attention_layernorm.weight", [HIDDEN], [1.0] * HIDDEN)
        add(p + "self_attn.q_norm.weight", [HIDDEN], [1.0] * HIDDEN)
        add(p + "self_attn.k_norm.weight", [HIDDEN], [1.0] * HIDDEN)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            add(p + f"self_attn.{proj}.weight", [HIDDEN, HIDDEN],
                det(HIDDEN * HIDDEN, 10 + l))
        add(p + "mlp.gate.weight", [128, HIDDEN], [0.0] * (128 * HIDDEN))
        bias = [100.0 - e if e < 8 else -100.0 for e in range(128)]
        add(p + "mlp.gate.e_score_correction_bias", [128], bias)
    header, data, off = {}, b"", 0
    for name, (shape, blob) in tensors.items():
        header[name] = {"dtype": "BF16", "shape": shape,
                        "data_offsets": [off, off + len(blob)]}
        data += blob
        off += len(blob)
    hj = json.dumps(header).encode()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hj)) + hj + data)


def package_body():
    """One expert body (gate/up/down), pattern bytes; header per file."""
    out = b""
    for rows, cols in ((INTER, HIDDEN), (INTER, HIDDEN), (HIDDEN, INTER)):
        out += struct.pack("<II", rows, cols)
        out += struct.pack("<f", 0.001) * (rows * cols // GROUP)
        plane = bytes(range(256)) * (rows * cols // 4 // 256)
        out += plane * 4
    return out


def build_dir(root):
    with open(os.path.join(root, "config.json"), "w") as fh:
        json.dump(CFG, fh)
    body = package_body()
    entries = {}
    for l in range(48):
        for e in range(128):
            name = f"layer{l:02d}-expert{e:03d}.q30p"
            if e < 8:
                blob = b"Q30P" + struct.pack("<HHII", 1, GROUP, l, e) + body
            else:
                blob = stub_package(l, e)
            with open(os.path.join(root, name), "wb") as fh:
                fh.write(blob)
            entries[f"L{l}E{e}"] = {
                "package": name,
                "package_bytes": len(blob),
                "package_sha256": hashlib.sha256(blob).hexdigest(),
            }
    with open(os.path.join(root, "manifest.json"), "w") as fh:
        json.dump(manifest(entries=entries), fh)
    with open(os.path.join(root, "tokenizer.json"), "w") as fh:
        # A piece for every vocab id (t<id>) so generated text is
        # never empty by construction; "a" encodes the text prompt.
        vocab = {"a": 1}
        vocab.update({f"t{i}": i for i in range(VOCAB)})
        json.dump({"model": {"vocab": vocab}}, fh)
    write_nonexpert(os.path.join(root, "nonexpert.safetensors"))
    with open(os.path.join(root, "ref.json"), "w") as fh:
        json.dump({"prompt_ids": [1, 2], "full_ids": [1, 2, 3, 4]}, fh)


def build_container_dir(root):
    """Tiny ordinary Colibri container (no manifest/nonexpert): merged
    int8 experts in model.safetensors, 2 full-attention layers."""
    H, I, V, L, E = 128, 128, 256, 2, 8
    cfg = {"model_type": "qwen3_moe", "hidden_size": H,
           "num_hidden_layers": L, "num_attention_heads": 1,
           "num_key_value_heads": 1, "head_dim": H, "vocab_size": V,
           "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
           "num_experts": E, "num_experts_per_tok": 2,
           "moe_intermediate_size": I, "norm_topk_prob": True,
           "attention_bias": False, "eos_token_id": 151645}
    with open(os.path.join(root, "config.json"), "w") as fh:
        json.dump(cfg, fh)
    meta = {"hidden": H, "n_layers": L, "n_active": L, "q_heads": 1,
            "kv_heads": 1, "head_dim": H, "q_head_dim": H,
            "k_head_dim": H, "v_head_dim": H, "o_in": H, "rope_dim": H,
            "expert_gs": 0, "expert_down_bits": 0, "expert_down_gs": 0,
            "num_experts": E, "topk": 2, "moe_inter": I,
            "shared_inter": 0, "n_group": 1, "topk_group": 1,
            "dn_vheads": 0, "dn_kheads": 0, "dn_kdim": 0, "dn_vdim": 0,
            "dn_convk": 0, "dn_conv_dim": 0, "partial_rotary_factor": 1.0,
            "rope_theta": 1000000.0, "rms_eps": 1e-6,
            "attn_output_gate": False, "norm_topk_prob": True,
            "zero_centered_norms": False, "has_bias": False,
            "has_qk_norm": True, "layer_types": ["full_attention"] * L}
    with open(os.path.join(root, "qwen36_meta.json"), "w") as fh:
        json.dump(meta, fh)
    tensors = {}

    def add(name, shape, blob, dtype="BF16"):
        tensors[name] = (shape, blob, dtype)

    add("model.embed_tokens.weight", [V, H], bf16(det(V * H, 1)))
    add("lm_head.weight", [V, H], bf16(det(V * H, 2)))
    add("model.norm.weight", [H], bf16([1.0] * H))
    for l in range(L):
        p = f"model.layers.{l}."
        add(p + "input_layernorm.weight", [H], bf16([1.0] * H))
        add(p + "post_attention_layernorm.weight", [H], bf16([1.0] * H))
        add(p + "self_attn.q_norm.weight", [H], bf16([1.0] * H))
        add(p + "self_attn.k_norm.weight", [H], bf16([1.0] * H))
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            add(p + f"self_attn.{proj}.weight", [H, H],
                bf16(det(H * H, 10 + l)))
        add(p + "mlp.gate.weight", [E, H], bf16(det(E * H, 20 + l, 0.01)))
        for e in range(E):
            want = 3 * I * H
            codes = bytes(((i * 37 + e * 11 + l * 7) % 251) - 125 & 0xff
                          for i in range(want))
            add(p + f"mlp.experts.{e}.merged_weight", [want], codes, "I8")
            scales = [0.001 * (1 + ((i + e) % 5)) for i in range(2 * I + H)]
            add(p + f"mlp.experts.{e}.qs", [len(scales)],
                struct.pack("<%df" % len(scales), *scales), "F32")
    header, data, off = {}, b"", 0
    for name, (shape, blob, dtype) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [off, off + len(blob)]}
        data += blob
        off += len(blob)
    hj = json.dumps(header).encode()
    with open(os.path.join(root, "model.safetensors"), "wb") as fh:
        fh.write(struct.pack("<Q", len(hj)) + hj + data)
    with open(os.path.join(root, "ref.json"), "w") as fh:
        json.dump({"prompt_ids": [1, 2], "full_ids": [1, 2, 3, 4]}, fh)


@unittest.skipUnless(BIN, "set QWEN36_BIN to a built qwen36 binary")
class EngineQ30(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="q30engine-")
        cls.addClassCleanup(shutil.rmtree, cls.root, ignore_errors=True)
        build_dir(cls.root)

    def engine_env(self, env_extra=None, root=None):
        root = root or self.root
        env = dict(os.environ, SNAP=root, OMP_NUM_THREADS="2",
                   PILOT="0", COLI_MENGER_BITS="4", COLI_NO_OMP_TUNE="1")
        for var in ("QWEN36_BIN", "QWEN36_SEGMENT_BIN", "COLI_MENGER",
                    "DUMP", "QWEN36_EXPERTS_QC", "QWEN_DENSE_CACHE",
                    "Q36_PRELOAD", "COLI_MENGER_VERIFY_THREADS", "TOK",
                    "Q36_MAXT", "Q36_KV", "COLI_MENGER_THREADS",
                    "COLI_MENGER_RESERVE_BYTES", "COLI_MENGER_MEMINFO",
                    "COLI_MENGER_FAIL_THREAD_SPAWN",
                    "COLI_MENGER_FAIL_KV_ALLOC", "PILOT_THREADS",
                    "Q36_PRELOAD_THREADS", "SERVE", "KV_SLOTS", "TF",
                    "RAM_GB", "PPL", "COLI_LOOKUP",
                    "NOSTREAM", "N_NEW", "OPENAI",
                    "COLI_PROMPT_SNAPSHOT"):
            env.pop(var, None)
        if env_extra:
            env.update(env_extra)
        return env

    def run_engine(self, env_extra=None, root=None, stdin_text=None,
                   cap="8", prompt_file="ref.json"):
        root = root or self.root
        return subprocess.run(
            [BIN, cap, "8", os.path.join(root, prompt_file)],
            capture_output=True, text=True,
            env=self.engine_env(env_extra, root), timeout=300,
            input=stdin_text)

    def run_with_meta_patch(self, patch):
        self.gen_meta()
        meta_path = os.path.join(self.root, "qwen36_meta.json")
        with open(meta_path) as fh:
            meta = json.load(fh)
        meta.update(patch)
        with open(meta_path, "w") as fh:
            json.dump(meta, fh)
        try:
            return self.run_engine()
        finally:
            self.gen_meta()  # restore

    def gen_meta(self):
        proc = subprocess.run([sys.executable, TOOL, self.root],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_missing_meta_refuses_not_deltanet(self):
        meta = os.path.join(self.root, "qwen36_meta.json")
        if os.path.exists(meta):
            os.unlink(meta)
        proc = self.run_engine()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("make_qwen30_meta.py", proc.stderr)
        self.assertNotIn("Generated", proc.stdout)

    def test_fixed_level_forward(self):
        self.gen_meta()
        # prefix bytes: 40 header + 9216 scales + planes per level
        for bits, nbytes in ((0, 0), (2, 82984), (4, 156712), (8, 304168)):
            proc = self.run_engine({"COLI_MENGER_BITS": str(bits)})
            # ref.json is an oracle gate: synthetic weights will not
            # match full_ids, so exit 1 with "Matching tokens" is the
            # success shape; a load/architecture failure exits before.
            self.assertIn("Matching tokens:", proc.stdout,
                          proc.stderr[-3000:])
            self.assertIn("[menger] Q30P explicit meta verified",
                          proc.stderr)
            self.assertIn("expert format on disk: Menger Q30P",
                          proc.stderr)
            self.assertIn("verified 6144 expert packages", proc.stderr)
            self.assertIn("against manifest package_bytes/package_sha256",
                          proc.stderr)
            self.assertIn(f"q{bits}, {nbytes} bytes read", proc.stderr)
            self.assertIn("Expert cache hit rate", proc.stderr)
            self.assertNotIn("unknown variable COLI_MENGER", proc.stderr)

    def test_nostream_prints_generated_text(self):
        # B2.1 smallfix (B1.5: correct argmax, empty text): the
        # non-stream final print put its "Text :" label on stderr
        # but the decoded text on stdout, so the stderr log showed
        # an empty line. Label and text now share stderr; streaming
        # still emits the text on stdout as tokens are produced.
        self.gen_meta()
        with open(os.path.join(self.root, "prompt.txt"), "w") as fh:
            fh.write("a")
        proc = self.run_engine({"NOSTREAM": "1", "N_NEW": "4"},
                               prompt_file="prompt.txt")
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        match = re.search(r"^Text      : (t\d+)+$", proc.stderr, re.M)
        self.assertIsNotNone(match,
                             "NOSTREAM text line empty/missing:\n"
                             + proc.stderr[-2000:])
        self.assertNotIn("Text", proc.stdout)
        # streaming unchanged: header on stderr, text on stdout
        proc = self.run_engine({"N_NEW": "4"}, prompt_file="prompt.txt")
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("Text : ", proc.stderr)
        self.assertRegex(proc.stdout, r"^(t\d+)+")

    def test_menger_off_switch(self):
        self.gen_meta()
        proc = self.run_engine({"COLI_MENGER": "0"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("merged_weight", proc.stderr)
        self.assertNotIn("Q30P explicit meta verified", proc.stderr)

    def test_inexplicit_meta_refuses(self):
        self.gen_meta()
        meta_path = os.path.join(self.root, "qwen36_meta.json")
        with open(meta_path) as fh:
            meta = json.load(fh)
        del meta["norm_topk_prob"]  # default coincides: presence must bite
        with open(meta_path, "w") as fh:
            json.dump(meta, fh)
        proc = self.run_engine()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("norm_topk_prob", proc.stderr)
        self.gen_meta()  # restore

    def test_bad_level_env_refuses(self):
        self.gen_meta()
        proc = self.run_engine({"COLI_MENGER_BITS": "3"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("COLI_MENGER_BITS", proc.stderr)

    def test_dialect_meta_fields_refuse(self):
        # gate 1: unknown/dialect meta fields refuse by name (allowlist),
        # never applied (sigmoid routing, sinks, window, dense layers,
        # vision, nope/mlp-only) and never silently ignored
        cases = [
            {"scoring_func": "sigmoid"},
            {"scoring_func": "softmax"},
            {"lfm3": True},
            {"attn_sinks": True},
            {"sliding_window": 128},
            {"dense_inter": 512},
            {"vision": {"depth": 1}},
            {"no_rope_layers": [0]},
            {"mlp_only_layers": [0]},
            {"some_future_field": 1},
        ]
        for patch in cases:
            proc = self.run_with_meta_patch(patch)
            self.assertNotEqual(proc.returncode, 0, patch)
            self.assertIn(next(iter(patch)), proc.stderr, patch)
            self.assertNotIn("Matching tokens:", proc.stdout, patch)

    def test_numeric_meta_guard_refuses(self):
        # gate 3: integer+interval per numeric field before any cast,
        # no truncation, eps/theta > 0, q_heads*head_dim in int64
        cases = [
            ({"expert_gs": 128.9}, "expert_gs"),
            ({"hidden": 128.5}, "hidden"),
            ({"topk": 8.5}, "topk"),
            ({"q_heads": 100000, "head_dim": 100000}, "q_heads"),
            ({"q_heads": 1000, "head_dim": 1000}, "q_heads*head_dim"),
            ({"rms_eps": 0}, "rms_eps"),
            ({"rms_eps": -1e-6}, "rms_eps"),
            ({"rope_theta": 0}, "rope_theta"),
            ({"rope_theta": -5.0}, "rope_theta"),
            ({"partial_rotary_factor": 0}, "partial_rotary_factor"),
            ({"vocab_size": 0}, "vocab_size"),
            ({"attn_output_gate": 1}, "attn_output_gate"),
        ]
        for patch, needle in cases:
            proc = self.run_with_meta_patch(patch)
            self.assertNotEqual(proc.returncode, 0, patch)
            self.assertIn(needle, proc.stderr, patch)
            self.assertNotIn("Matching tokens:", proc.stdout, patch)
            self.assertNotIn("runtime error", proc.stderr, patch)

    def test_numeric_config_guard_refuses(self):
        self.gen_meta()
        cfg_path = os.path.join(self.root, "config.json")
        for patch, needle in (({"hidden_size": 128.5}, "hidden_size"),
                              ({"rms_norm_eps": -1e-6}, "rms_norm_eps"),
                              ({"rope_theta": 0}, "rope_theta")):
            cfg = dict(CFG)
            cfg.update(patch)
            with open(cfg_path, "w") as fh:
                json.dump(cfg, fh)
            try:
                proc = self.run_engine()
            finally:
                with open(cfg_path, "w") as fh:
                    json.dump(CFG, fh)
            self.assertNotEqual(proc.returncode, 0, patch)
            self.assertIn(needle, proc.stderr, patch)

    def test_hybrid_merged_weight_refuses(self):
        # gate 2: container experts beside Q30P packages (mixed size,
        # the size that would set expert_mixed) refuse in main's probe
        self.gen_meta()
        path = os.path.join(self.root, "nonexpert.safetensors")
        with open(path, "rb") as fh:
            raw = fh.read()
        hlen = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + hlen])
        data = raw[8 + hlen:]
        mixed = 2 * INTER * HIDDEN   # want*2/3 for inter 768 hidden 128
        name = "model.layers.0.mlp.experts.0.merged_weight"
        header[name] = {"dtype": "I8", "shape": [mixed],
                        "data_offsets": [len(data), len(data) + mixed]}
        hj = json.dumps(header).encode()
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hj)) + hj + data
                     + bytes(mixed))
        try:
            proc = self.run_engine()
        finally:
            write_nonexpert(path)  # restore deterministic fixture
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("hybrid", proc.stderr)
        self.assertIn("merged_weight", proc.stderr)
        self.assertIn("expert_mixed forced 0", proc.stderr)
        self.assertNotIn("Matching tokens:", proc.stdout)

    def test_coli_menger_exact_0_or_1(self):
        self.gen_meta()
        for value in ("2", "yes", "", "01", "-1"):
            proc = self.run_engine({"COLI_MENGER": value})
            self.assertNotEqual(proc.returncode, 0, value)
            self.assertIn("COLI_MENGER", proc.stderr, value)
        proc = self.run_engine({"COLI_MENGER": "1"})
        self.assertIn("Matching tokens:", proc.stdout, proc.stderr[-2000:])
        self.assertIn("[menger] Q30P explicit meta verified", proc.stderr)

    def identity_of(self, proc):
        for line in proc.stderr.splitlines():
            if "[menger] cache identity sha256=" in line:
                return line.split("sha256=")[1].split()[0], line
        return None, ""

    def test_cache_identity_revision_change(self):
        # B1.3 proof: identity is logged and stable; swapping the
        # manifest revision under the stale meta refuses (never a hit
        # on the old model); regenerating meta for the new revision
        # runs under a DIFFERENT identity.
        self.gen_meta()
        proc = self.run_engine()
        self.assertIn("Matching tokens:", proc.stdout, proc.stderr[-2000:])
        ident, line = self.identity_of(proc)
        self.assertIsNotNone(ident, proc.stderr[-2000:])
        self.assertEqual(len(ident), 64)
        self.assertIn("revision=synthetic", line)
        self.assertIn("format_version=1", line)
        self.assertIn("nonexpert_sha256=", line)
        self.assertIn("tokenizer_sha256=", line)
        proc2 = self.run_engine()
        self.assertEqual(self.identity_of(proc2)[0], ident)
        man_path = os.path.join(self.root, "manifest.json")
        with open(man_path) as fh:
            man = json.load(fh)
        man["revision"] = "synthetic-v2"
        with open(man_path, "w") as fh:
            json.dump(man, fh)
        try:
            proc = self.run_engine()   # meta still names "synthetic"
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("synthetic-v2", proc.stderr)
            self.assertIn("stale meta or swapped model", proc.stderr)
            self.assertNotIn("Matching tokens:", proc.stdout)
            self.gen_meta()            # meta now names synthetic-v2
            proc = self.run_engine()
            self.assertIn("Matching tokens:", proc.stdout,
                          proc.stderr[-2000:])
            ident2, line2 = self.identity_of(proc)
            self.assertIn("revision=synthetic-v2", line2)
            self.assertNotEqual(ident2, ident)
        finally:
            man["revision"] = "synthetic"
            with open(man_path, "w") as fh:
                json.dump(man, fh)
            self.gen_meta()

    def test_corrupt_nonexpert_header_refuses(self):
        # B1.3 proof: a corrupt nonexpert header (overlapping spans,
        # then a header length past EOF) refuses at open, before any
        # forward; the restored fixture runs again.
        self.gen_meta()
        path = os.path.join(self.root, "nonexpert.safetensors")
        with open(path, "rb") as fh:
            raw = fh.read()
        hlen = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + hlen])
        data = raw[8 + hlen:]
        names = sorted(header)
        header[names[1]]["data_offsets"] = header[names[0]]["data_offsets"]
        hj = json.dumps(header).encode()
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hj)) + hj + data)
        try:
            proc = self.run_engine()
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("cache identity", proc.stderr)
            self.assertIn("nonexpert.safetensors", proc.stderr)
            self.assertNotIn("Matching tokens:", proc.stdout)
        finally:
            write_nonexpert(path)
        with open(path, "r+b") as fh:
            fh.write(struct.pack("<Q", 1 << 40))
        try:
            proc = self.run_engine()
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("cache identity", proc.stderr)
            self.assertNotIn("Matching tokens:", proc.stdout)
        finally:
            write_nonexpert(path)

    def test_canonical_qc_not_keyed_by_identity(self):
        # canonical.qc's sample fingerprint is not the cache identity:
        # a beside file is ignored loudly, a named one refuses.
        self.gen_meta()
        qc = os.path.join(self.root, "canonical.qc")
        with open(qc, "wb") as fh:
            fh.write(b"stale dense cache")
        try:
            proc = self.run_engine()
            self.assertIn("Matching tokens:", proc.stdout,
                          proc.stderr[-2000:])
            self.assertIn("ignoring", proc.stderr)
            self.assertIn("canonical.qc", proc.stderr)
            proc = self.run_engine({"QWEN_DENSE_CACHE": qc})
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("not keyed by the cache identity", proc.stderr)
        finally:
            os.unlink(qc)

    def test_package_byteflip_refuses(self):
        # B1.3 fix proof 1: same-size byte flip in a routed package
        # AND in an unrouted stub both refuse at open (mixed
        # catalogue), identity never silently unchanged.
        self.gen_meta()
        for name in ("layer00-expert000.q30p", "layer47-expert127.q30p"):
            path = os.path.join(self.root, name)
            with open(path, "rb") as fh:
                blob = bytearray(fh.read())
            blob[-1] ^= 0xFF
            with open(path, "wb") as fh:
                fh.write(blob)
            try:
                proc = self.run_engine()
            finally:
                blob[-1] ^= 0xFF
                with open(path, "wb") as fh:
                    fh.write(blob)
            self.assertNotEqual(proc.returncode, 0, name)
            self.assertIn("mixed catalogue", proc.stderr, name)
            self.assertIn(name, proc.stderr, name)
            self.assertNotIn("Matching tokens:", proc.stdout, name)
        proc = self.run_engine()
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-2000:])

    def test_entry_substitution_refuses(self):
        # B1.3 fix proof 2: L47E127 -> L48E0 keeps the count, refuses
        # on the exact entry set.
        self.gen_meta()
        man_path = os.path.join(self.root, "manifest.json")
        with open(man_path) as fh:
            original = fh.read()
        man = json.loads(original)
        entry = man["entries"].pop("L47E127")
        entry = dict(entry, package="layer48-expert000.q30p")
        man["entries"]["L48E0"] = entry
        with open(man_path, "w") as fh:
            json.dump(man, fh)
        try:
            proc = self.run_engine()
        finally:
            with open(man_path, "w") as fh:
                fh.write(original)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("L48E0", proc.stderr)
        self.assertIn("outside", proc.stderr)
        self.assertNotIn("Matching tokens:", proc.stdout)

    def test_extra_shard_and_index_overlay_refuse(self):
        # B1.3 fix proof 3: a shard named exactly ".safetensors"
        # carrying an lm_head overlay, resolved by
        # model.safetensors.index.json, must refuse -- not silently
        # change lm_head under an unchanged identity.
        self.gen_meta()
        shard = os.path.join(self.root, ".safetensors")
        index = os.path.join(self.root, "model.safetensors.index.json")
        header = {"lm_head.weight": {"dtype": "BF16",
                                     "shape": [VOCAB, HIDDEN],
                                     "data_offsets":
                                         [0, VOCAB * HIDDEN * 2]}}
        hj = json.dumps(header).encode()
        with open(shard, "wb") as fh:
            fh.write(struct.pack("<Q", len(hj)) + hj
                     + bytes(VOCAB * HIDDEN * 2))
        with open(index, "w") as fh:
            json.dump({"weight_map": {"lm_head.weight": ".safetensors"}},
                      fh)
        try:
            proc = self.run_engine()
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("index.json", proc.stderr)
            self.assertNotIn("Matching tokens:", proc.stdout)
            os.unlink(index)
            proc = self.run_engine()
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("extra safetensors", proc.stderr)
            self.assertNotIn("Matching tokens:", proc.stdout)
        finally:
            for path in (shard, index):
                if os.path.exists(path):
                    os.unlink(path)
        proc = self.run_engine()
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-2000:])

    def test_pilot_and_preload_menger(self):
        # B1.3 fix proof 6b: PILOT prefetch and Q36_PRELOAD background
        # fill both run on Menger slots (cap 8/layer = experts 0..7,
        # the full-geometry packages).
        self.gen_meta()
        proc = self.run_engine({"PILOT": "1"})
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-3000:])
        self.assertIn("Expert cache hit rate", proc.stderr)
        # Q36_PRELOAD starts in serve mode; EOF on stdin ends it
        # after READY, with the background fill already launched.
        proc = self.run_engine({"Q36_PRELOAD": "1",
                                "Q36_PRELOAD_THREADS": "2",
                                "SERVE": "1"}, stdin_text="")
        self.assertIn("READY", proc.stdout, proc.stderr[-3000:])
        self.assertIn("preload: filling the expert cache", proc.stderr)
        self.assertIn("verified 6144 expert packages", proc.stderr)

    def test_experts_qc_refusal_and_ignore(self):
        # Yellow: named experts.qc refuses loudly, beside file is
        # ignored loudly, =0 is the documented checkpoint setting.
        self.gen_meta()
        proc = self.run_engine(
            {"QWEN36_EXPERTS_QC": os.path.join(self.root, "experts.qc")})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("QWEN36_EXPERTS_QC", proc.stderr)
        self.assertIn("not keyed by the cache identity", proc.stderr)
        self.assertNotIn("Matching tokens:", proc.stdout)
        beside = os.path.join(self.root, "experts.qc")
        with open(beside, "wb") as fh:
            fh.write(b"stale expert cache")
        try:
            proc = self.run_engine()
            self.assertIn("Matching tokens:", proc.stdout,
                          proc.stderr[-2000:])
            self.assertIn("ignoring", proc.stderr)
            self.assertIn("experts.qc", proc.stderr)
            proc = self.run_engine({"QWEN36_EXPERTS_QC": "0"})
            self.assertIn("Matching tokens:", proc.stdout,
                          proc.stderr[-2000:])
        finally:
            os.unlink(beside)

    def test_generation_config_identity(self):
        # Yellow: generation_config.json is hashed into the identity.
        self.gen_meta()
        proc = self.run_engine()
        ident, line = self.identity_of(proc)
        self.assertIn("generation_config_sha256=absent", line)
        self.assertIn("meta_sha256=", line)
        gen = os.path.join(self.root, "generation_config.json")
        with open(gen, "w") as fh:
            json.dump({"eos_token_id": 151645}, fh)
        try:
            proc = self.run_engine()
            self.assertIn("Matching tokens:", proc.stdout,
                          proc.stderr[-2000:])
            ident2, line2 = self.identity_of(proc)
            self.assertNotIn("generation_config_sha256=absent", line2)
            self.assertNotEqual(ident2, ident)
        finally:
            os.unlink(gen)

    def test_gguf_json_in_menger_dir_refuses(self):
        # Yellow: gguf.json beside manifest+nonexpert would steer
        # main() onto the GGUF path before the identity gate.
        self.gen_meta()
        gj = os.path.join(self.root, "gguf.json")
        with open(gj, "w") as fh:
            json.dump({"gguf": "model.gguf"}, fh)
        try:
            proc = self.run_engine()
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("gguf.json", proc.stderr)
            self.assertIn("identity", proc.stderr)
            self.assertNotIn("Matching tokens:", proc.stdout)
            # COLI_MENGER=0 is the explicit force-off: the GGUF
            # interpretation runs (and fails on the missing file),
            # with no Menger refusal.
            proc = self.run_engine({"COLI_MENGER": "0"})
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("skip the cache-identity gate", proc.stderr)
        finally:
            os.unlink(gj)
        proc = self.run_engine()
        self.assertIn("Matching tokens:", proc.stdout, proc.stderr[-2000:])

    def test_tokenizer_config_chat_template_identity(self):
        # Yellow: the gateway picks its chat renderer from
        # tokenizer_config.json / chat_template.jinja, so both are
        # hashed into the identity (absent markers otherwise).
        self.gen_meta()
        proc = self.run_engine()
        ident, line = self.identity_of(proc)
        self.assertIn("tokenizer_config_sha256=absent", line)
        self.assertIn("chat_template_sha256=absent", line)
        tokcfg = os.path.join(self.root, "tokenizer_config.json")
        chattpl = os.path.join(self.root, "chat_template.jinja")
        with open(tokcfg, "w") as fh:
            json.dump({"chat_template": "<|im_start|>"}, fh)
        with open(chattpl, "w") as fh:
            fh.write("<|im_start|>{{ messages }}")
        try:
            proc = self.run_engine()
            self.assertIn("Matching tokens:", proc.stdout,
                          proc.stderr[-2000:])
            ident2, line2 = self.identity_of(proc)
            self.assertNotIn("tokenizer_config_sha256=absent", line2)
            self.assertNotIn("chat_template_sha256=absent", line2)
            self.assertNotEqual(ident2, ident)
        finally:
            os.unlink(tokcfg)
            os.unlink(chattpl)

    def test_tok_override_refuses_in_menger(self):
        # The identity binds SNAP/tokenizer.json; a TOK override
        # would encode with a tokenizer it never hashed.
        self.gen_meta()
        proc = self.run_engine({"TOK": "/tmp/elsewhere-tokenizer.json"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("not bound by the cache identity", proc.stderr)
        self.assertNotIn("Matching tokens:", proc.stdout)

    def test_verify_threads_clamped_to_available(self):
        # Yellow: COLI_MENGER_VERIFY_THREADS may only lower the
        # pool, never widen it past available parallelism.
        self.gen_meta()
        proc = self.run_engine({"COLI_MENGER_VERIFY_THREADS": "6144"})
        self.assertIn("Matching tokens:", proc.stdout, proc.stderr[-2000:])
        match = re.search(r"verified 6144 expert packages, .*"
                          r"\((\d+) threads", proc.stderr)
        self.assertIsNotNone(match, proc.stderr[-2000:])
        threads = int(match.group(1))
        self.assertGreaterEqual(threads, 1)
        self.assertLessEqual(threads, os.cpu_count() or threads)

    def test_pre_gate_amplification_refuses(self):
        # Yellow: tokenizer/config/meta/generation_config are parsed
        # BEFORE the identity gate; in Menger mode each parse is
        # byte-capped and node/string/depth-budgeted, so a crafted
        # file refuses instead of amplifying into RSS. Every case
        # restores the fixture and the engine runs again at the end.
        self.gen_meta()
        tok = os.path.join(self.root, "tokenizer.json")
        cfg = os.path.join(self.root, "config.json")
        meta = os.path.join(self.root, "qwen36_meta.json")
        gen = os.path.join(self.root, "generation_config.json")

        def write(path, text):
            with open(path, "w") as fh:
                fh.write(text)

        cases = []
        # tokenizer node budget: 1.6M tiny merges entries
        cases.append((tok, '{"model":{"vocab":{"a":1},"merges":['
                           + "0," * 1600000 + "0]}}",
                      "identity parse budget"))
        # tokenizer table bound: merges past half the encoder table
        cases.append((tok, json.dumps({"model": {"vocab": {"a": 1},
                           "merges": ["a b"] * 300000}}),
                      "table/id bounds"))
        # tokenizer id bound: a cast-overflowing vocab id
        cases.append((tok, '{"model":{"vocab":{"a":10000000000}}}',
                      "table/id bounds"))
        # config node budget under the 4 MiB byte cap
        big_cfg = dict(CFG, x=[0] * 100000)
        cases.append((cfg, json.dumps(big_cfg),
                      "config.json is not a JSON object"))
        # meta node budget
        with open(meta) as fh:
            meta_obj = json.load(fh)
        meta_obj["layer_types"] = ["full_attention"] * 10000
        cases.append((meta, json.dumps(meta_obj),
                      "is not a JSON object"))
        # generation_config node budget
        cases.append((gen, json.dumps({"eos_token_id": [0] * 100000}),
                      "identity parse budget"))
        for path, text, needle in cases:
            write(path, text)
            try:
                proc = self.run_engine()
                self.assertNotEqual(proc.returncode, 0, needle)
                self.assertIn(needle, proc.stderr, proc.stderr[-2000:])
                self.assertNotIn("Matching tokens:", proc.stdout)
            finally:
                if path == tok:
                    vocab = {"a": 1}
                    vocab.update({f"t{i}": i for i in range(VOCAB)})
                    write(tok, json.dumps({"model": {"vocab": vocab}}))
                elif path == cfg:
                    write(cfg, json.dumps(CFG))
                elif path == meta:
                    self.gen_meta()
                elif path == gen and os.path.exists(gen):
                    os.unlink(gen)
        proc = self.run_engine()
        self.assertIn("Matching tokens:", proc.stdout, proc.stderr[-2000:])

    # ---- B1.4: context ceiling, KV budget, fallible pools ----

    def fake_meminfo(self, kib):
        fd, path = tempfile.mkstemp(prefix="menger-meminfo-")
        self.addCleanup(os.unlink, path)
        with os.fdopen(fd, "w") as fh:
            fh.write("MemTotal:       32768000 kB\n"
                     f"MemAvailable:   {kib} kB\n")
        return path

    def test_context_ceiling_generate_and_tf(self):
        # prompt 2 + 1023 new = 1025 total: refused cleanly on the
        # generate path and on teacher forcing, never truncated.
        self.gen_meta()
        ref = os.path.join(self.root, "ref.json")
        with open(ref, "w") as fh:
            json.dump({"prompt_ids": [1, 2],
                       "full_ids": [1, 2] + [3] * 1023}, fh)
        try:
            proc = self.run_engine()
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("prompt 2 + 1023 new exceeds the "
                          "1024-token ceiling", proc.stderr)
            self.assertIn("no silent truncation", proc.stderr)
            self.assertNotIn("Matching tokens:", proc.stdout)
            proc = self.run_engine({"TF": "1"})
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("1025 tokens exceed the 1024-token ceiling",
                          proc.stderr)
            self.assertNotIn("TEACHER-FORCING", proc.stdout)
        finally:
            with open(ref, "w") as fh:
                json.dump({"prompt_ids": [1, 2],
                           "full_ids": [1, 2, 3, 4]}, fh)
        proc = self.run_engine()
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-2000:])
        # the KV price is stated from the geometry: synthetic
        # 48 layers x 1 KV head x 256 dims x 4 bytes = 49152/token
        self.assertIn("[menger] KV: 49152 bytes/token x 1024 tokens",
                      proc.stderr)
        self.assertIn("[menger] KV budget: MemAvailable", proc.stderr)
        self.assertIn("ctx=1024", proc.stderr)

    def test_budget_env_refusals(self):
        self.gen_meta()
        cases = [
            ({"Q36_MAXT": "1025"}, "Q36_MAXT"),
            ({"Q36_MAXT": "abc"}, "Q36_MAXT"),
            ({"Q36_MAXT": "0"}, "Q36_MAXT"),
            ({"Q36_KV": "f16"}, "Q36_KV"),
            ({"COLI_MENGER_THREADS": "0"}, "COLI_MENGER_THREADS"),
            ({"COLI_MENGER_THREADS": "many"}, "COLI_MENGER_THREADS"),
            ({"COLI_MENGER_RESERVE_BYTES": "-1"},
             "COLI_MENGER_RESERVE_BYTES"),
            ({"PILOT_THREADS": "0"}, "PILOT_THREADS"),
            ({"Q36_PRELOAD_THREADS": "x"}, "Q36_PRELOAD_THREADS"),
            ({"COLI_MENGER_FAIL_THREAD_SPAWN": "yes"},
             "COLI_MENGER_FAIL_THREAD_SPAWN"),
            ({"COLI_MENGER_FAIL_KV_ALLOC": "0"},
             "COLI_MENGER_FAIL_KV_ALLOC"),
            ({"COLI_MENGER_FAIL_KV_ALLOC": "mid"},
             "COLI_MENGER_FAIL_KV_ALLOC"),
        ]
        for env_extra, needle in cases:
            proc = self.run_engine(env_extra)
            self.assertNotEqual(proc.returncode, 0, env_extra)
            self.assertIn(needle, proc.stderr, env_extra)
            self.assertNotIn("Matching tokens:", proc.stdout, env_extra)
        # Q36_MAXT may lower the ceiling; the run still works and
        # the KV allocation follows it
        proc = self.run_engine({"Q36_MAXT": "512"})
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-2000:])
        self.assertIn("49152 bytes/token x 512 tokens", proc.stderr)

    def test_kv_budget_against_memavailable(self):
        self.gen_meta()
        # fake MemAvailable far below the 1024-token KV: clean
        # refusal before allocating, no OOM, no forward. The
        # expert-room floor (1 slot/layer, explicit cap alike)
        # refuses first, naming the KV it could not sit beside.
        tiny = self.fake_meminfo(1024)
        proc = self.run_engine({"COLI_MENGER_MEMINFO": tiny,
                                "COLI_MENGER_RESERVE_BYTES": "0"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("holds no slot/layer", proc.stderr)
        self.assertIn("refusing before allocating", proc.stderr)
        self.assertNotIn("Matching tokens:", proc.stdout)
        # an explicit reserve that eats MemAvailable refuses too
        proc = self.run_engine(
            {"COLI_MENGER_RESERVE_BYTES": str(1 << 62)})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("holds no slot/layer", proc.stderr)
        # a meminfo without MemAvailable cannot verify the budget
        fd, path = tempfile.mkstemp(prefix="menger-meminfo-")
        self.addCleanup(os.unlink, path)
        with os.fdopen(fd, "w") as fh:
            fh.write("MemTotal: 32768000 kB\n")
        proc = self.run_engine({"COLI_MENGER_MEMINFO": path})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no parseable MemAvailable", proc.stderr)
        # missing file likewise
        proc = self.run_engine(
            {"COLI_MENGER_MEMINFO": "/nonexistent/meminfo"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("cannot read", proc.stderr)
        # ample fake MemAvailable with a stated reserve runs
        ample = self.fake_meminfo(16 * 1024 * 1024)
        proc = self.run_engine(
            {"COLI_MENGER_MEMINFO": ample,
             "COLI_MENGER_RESERVE_BYTES": str(512 << 20)})
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-2000:])
        self.assertIn("minus explicit reserve 536870912", proc.stderr)

    def test_serve_context_and_budget_refusals(self):
        # serve: prompt + requested past 1024 is CONTEXT_EXCEEDED,
        # not a silent clamp; the next valid request still runs.
        self.gen_meta()
        frames = ("SUBMIT r1 0 1 1025 0 1\na\n"
                  "SUBMIT r2 0 1 2 0 1\na\n")
        proc = self.run_engine({"SERVE": "1"}, stdin_text=frames)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("READY", proc.stdout)
        self.assertIn("ERROR r1 CONTEXT_EXCEEDED", proc.stdout)
        self.assertIn("capacity=1024", proc.stdout)
        self.assertIn("ACCEPT r2", proc.stdout)
        self.assertIn("DONE r2", proc.stdout)
        self.assertNotIn("clamped", proc.stderr)
        # over-budget at startup: the expert-room floor refuses
        # before READY (explicit cap 8 alike), no ERROR frame
        # because no request was ever admitted
        tiny = self.fake_meminfo(1024)
        proc = self.run_engine(
            {"SERVE": "1", "COLI_MENGER_MEMINFO": tiny,
             "COLI_MENGER_RESERVE_BYTES": "0"},
            stdin_text="SUBMIT r1 0 1 2 0 1\na\n")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("holds no slot/layer", proc.stderr)
        self.assertNotIn("READY", proc.stdout)
        self.assertNotIn("ACCEPT", proc.stdout)

    def test_serve_kv_budget_shrinks_after_ready(self):
        # The per-request KV_BUDGET_EXCEEDED frame: startup room
        # holds a slot/layer beside the KV, then MemAvailable
        # collapses before the first request allocates its KV
        # (explicit cap reserves nothing at init, so the epoch
        # re-prices). ERROR frame, process alive; room restored,
        # the next request runs.
        self.gen_meta()
        meminfo = self.fake_meminfo(64824)   # KV + 2 slots/layer
        env = self.engine_env(
            {"SERVE": "1", "COLI_MENGER_MEMINFO": meminfo,
             "COLI_MENGER_RESERVE_BYTES": "0"})
        proc = subprocess.Popen(
            [BIN, "8", "8", os.path.join(self.root, "ref.json")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, env=env)
        self.addCleanup(proc.kill)
        try:
            ready = proc.stdout.readline()
            self.assertIn("READY", ready)
            # drain CAPS/STAT lines up to the grid resend marker
            # is not needed: frames are read line-wise below and
            # non-matching lines skipped
            with open(meminfo, "w") as fh:
                fh.write("MemTotal:       32768000 kB\n"
                         "MemAvailable:   1024 kB\n")
            proc.stdin.write("SUBMIT r1 0 1 2 0 1\na\n")
            proc.stdin.flush()
            lines = []
            while not any("ERROR r1" in line for line in lines):
                line = proc.stdout.readline()
                self.assertTrue(line, "engine died: " + "".join(lines))
                lines.append(line)
            self.assertTrue(
                any("ERROR r1 KV_BUDGET_EXCEEDED" in line
                    for line in lines), lines)
            self.assertIsNone(proc.poll())
            with open(meminfo, "w") as fh:
                fh.write("MemTotal:       32768000 kB\n"
                         "MemAvailable:   16777216 kB\n")
            proc.stdin.write("SUBMIT r2 0 1 2 0 1\na\n")
            proc.stdin.flush()
            lines = []
            while not any("DONE r2" in line for line in lines):
                line = proc.stdout.readline()
                self.assertTrue(line, "engine died: " + "".join(lines))
                lines.append(line)
            self.assertTrue(any("ACCEPT r2" in line for line in lines),
                            lines)
        finally:
            proc.stdin.close()
            proc.wait(timeout=60)
        self.assertEqual(proc.returncode, 0,
                         proc.stderr.read()[-2000:])

    def test_serve_logprobs_total_refuses_not_clamps(self):
        # logprobs requests generate max_tok too: prompt 1 +
        # 1024 = 1025 is CONTEXT_EXCEEDED, never a silent clamp
        # to the room; the next valid logprobs request runs.
        self.gen_meta()
        frames = ("SUBMIT r1 0 1 1024 0 1 logprobs=1\na\n"
                  "SUBMIT r2 0 1 2 0 1 logprobs=1\na\n")
        proc = self.run_engine({"SERVE": "1"}, stdin_text=frames)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("ERROR r1 CONTEXT_EXCEEDED", proc.stdout)
        self.assertIn("capacity=1024", proc.stdout)
        self.assertIn("ACCEPT r2", proc.stdout)
        self.assertIn("DONE r2", proc.stdout)
        self.assertNotIn("clamped", proc.stderr)

    def test_malformed_ref_refuses_before_forward(self):
        self.gen_meta()
        ref = os.path.join(self.root, "ref.json")
        cases = [
            ("{not json", {}, "not a JSON object"),
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": [1, 2, 3]}) + "x", {},
             "not a JSON object"),
            (json.dumps({"prompt_ids": [], "full_ids": [1]}), {},
             "non-empty prefix"),
            (json.dumps({"prompt_ids": [1, 2, 3],
                         "full_ids": [1, 2]}), {},
             "non-empty prefix"),
            (json.dumps({"prompt_ids": [1, 9],
                         "full_ids": [1, 2, 3]}), {},
             "non-empty prefix"),
            (json.dumps({"prompt_ids": [1, -2],
                         "full_ids": [1, -2, 3]}), {},
             "not an integer"),
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": [1, 2, 256]}), {},
             "outside the vocabulary"),
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": [1, 2, 3, 4],
                         "tf_pred": [1, 2, 3, 999]}), {"TF": "1"},
             "outside the vocabulary"),
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": [1, 2, 999]}), {"TF": "1"},
             "outside the vocabulary"),
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": [1, 2]}), {"PPL": "1"},
             "scores nothing"),
            # duplicated keys: ambiguous, never first-wins -- at
            # the root and nested alike
            ('{"prompt_ids": [1, 2], "prompt_ids": [1, 2],'
             ' "full_ids": [1, 2, 3, 4]}', {},
             'key "prompt_ids" more than once'),
            ('{"prompt_ids": [1, 2], "full_ids": [1, 2, 3, 4],'
             ' "tf_pred": [1, 2, 3, 4], "tf_pred": [4, 3, 2, 1]}',
             {"TF": "1"}, 'key "tf_pred" more than once'),
            ('{"prompt_ids": [1, 2], "full_ids": [1, 2, 3, 4],'
             ' "image": {"grid_h": 1, "grid_h": 2}}', {},
             'key "grid_h" more than once'),
            # non-array fields, each named
            (json.dumps({"prompt_ids": 12,
                         "full_ids": [1, 2, 3, 4]}), {},
             'missing array "prompt_ids"'),
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": "1234"}), {},
             'missing array "full_ids"'),
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": [1, 2, 3, 4],
                         "tf_pred": 1234}), {"TF": "1"},
             'missing array "tf_pred"'),
            # element types: float, string, bool, null are not ids
            (json.dumps({"prompt_ids": [1, 2.5],
                         "full_ids": [1, 2, 3, 4]}), {},
             "not an integer"),
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": [1, 2, "3", 4]}), {},
             "not an integer"),
            (json.dumps({"prompt_ids": [1, True],
                         "full_ids": [1, 2, 3, 4]}), {},
             "not an integer"),
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": [1, 2, 3, 4],
                         "tf_pred": [1, 2, None, 4]}), {"TF": "1"},
             "not an integer"),
            # tf_pred of the wrong length, short, long and empty;
            # validated with the ref, so even without TF=1
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": [1, 2, 3, 4],
                         "tf_pred": [1, 2, 3]}), {"TF": "1"},
             "tf_pred has 3 entries, full_ids 4"),
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": [1, 2, 3, 4],
                         "tf_pred": [1, 2, 3, 4, 5]}), {},
             "tf_pred has 5 entries, full_ids 4"),
            (json.dumps({"prompt_ids": [1, 2],
                         "full_ids": [1, 2, 3, 4],
                         "tf_pred": []}), {"TF": "1"},
             "tf_pred has 0 entries, full_ids 4"),
        ]
        try:
            for text, env, needle in cases:
                with open(ref, "w") as fh:
                    fh.write(text)
                proc = self.run_engine(env)
                self.assertNotEqual(proc.returncode, 0, text)
                self.assertIn(needle, proc.stderr,
                              text + proc.stderr[-1000:])
                self.assertNotIn("Matching tokens:", proc.stdout)
                self.assertNotIn("TEACHER-FORCING", proc.stdout)
        finally:
            with open(ref, "w") as fh:
                json.dump({"prompt_ids": [1, 2],
                           "full_ids": [1, 2, 3, 4]}, fh)
        proc = self.run_engine()
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-2000:])

    def test_expert_cache_room_and_ram_gb(self):
        self.gen_meta()
        # auto cap: sized in the room beside KV + reserve, and
        # the KV state stands reserved from init
        proc = self.run_engine(cap="0")
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-2000:])
        self.assertIn("[menger] expert cache:", proc.stderr)
        self.assertIn("beside KV", proc.stderr)
        # RAM_GB above the box must not widen the room: the cap
        # stays within the experts there are, sized by the room
        proc = self.run_engine({"RAM_GB": "100000"}, cap="0")
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-2000:])
        match = re.search(r"expert cache: (\d+) slots/layer",
                          proc.stderr)
        self.assertIsNotNone(match, proc.stderr[-2000:])
        self.assertLessEqual(int(match.group(1)), 128)
        # RAM_GB tiny: no room beside KV -> clean refusal. The
        # 1 slot/layer floor is a refusal for an explicit cap
        # exactly as for auto, never a floor-clamp to 1 that
        # over-commits bytes the room does not hold.
        proc = self.run_engine({"RAM_GB": "0.001"}, cap="0")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("expert cache room", proc.stderr)
        self.assertIn("holds no slot/layer", proc.stderr)
        self.assertIn("auto cap 0", proc.stderr)
        self.assertNotIn("Matching tokens:", proc.stdout)
        proc = self.run_engine({"RAM_GB": "0.001"}, cap="128")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("holds no slot/layer", proc.stderr)
        self.assertIn("explicit cap 128", proc.stderr)
        self.assertNotIn("clamped to 1 slots/layer", proc.stderr)
        self.assertNotIn("Matching tokens:", proc.stdout)
        # a room that holds some slots still clamps an explicit
        # cap into it: fake MemAvailable = KV state (50,352,256)
        # + 2 slots/layer (2 x 7,520,256) + slack, reserve 0
        two_slots = self.fake_meminfo(64824)
        proc = self.run_engine(
            {"COLI_MENGER_MEMINFO": two_slots,
             "COLI_MENGER_RESERVE_BYTES": "0"}, cap="128")
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-2000:])
        self.assertIn("expert cache cap 128 clamped to 2 "
                      "slots/layer", proc.stderr)
        # serve, auto cap, expert room alone too small (the KV
        # budget itself is not what refuses): no READY, no
        # ACCEPT, a clean non-zero exit before either
        proc = self.run_engine(
            {"SERVE": "1", "RAM_GB": "0.001"}, cap="0",
            stdin_text="SUBMIT r1 0 1 2 0 1\na\n")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("holds no slot/layer", proc.stderr)
        self.assertNotIn("READY", proc.stdout)
        self.assertNotIn("ACCEPT", proc.stdout)
        # explicit cap in serve refuses the same way, pre-READY
        proc = self.run_engine(
            {"SERVE": "1", "RAM_GB": "0.001"}, cap="128",
            stdin_text="")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("explicit cap 128", proc.stderr)
        self.assertNotIn("READY", proc.stdout)
        # expert room alone, by MemAvailable: the KV state itself
        # fits (50,352,256) with 1 MiB to spare, but that spare
        # holds no slot/layer -- auto cap refuses pre-READY
        room_only = self.fake_meminfo(49172 + 1024)
        proc = self.run_engine(
            {"SERVE": "1", "COLI_MENGER_MEMINFO": room_only,
             "COLI_MENGER_RESERVE_BYTES": "0"}, cap="0",
            stdin_text="")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("holds no slot/layer", proc.stderr)
        self.assertIn("auto cap 0", proc.stderr)
        self.assertNotIn("READY", proc.stdout)
        # malformed RAM_GB refuses by name in Menger mode
        proc = self.run_engine({"RAM_GB": "lots"}, cap="0")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("RAM_GB=lots", proc.stderr)
        # the fake-meminfo test hook warns loudly
        ample = self.fake_meminfo(16 * 1024 * 1024)
        proc = self.run_engine({"COLI_MENGER_MEMINFO": ample})
        self.assertIn("WARNING: test hook COLI_MENGER_MEMINFO",
                      proc.stderr)

    def test_mux_slots_budgeted_together(self):
        # KV_SLOTS=2: one synthetic conversation's KV is ~50 MiB;
        # MemAvailable for one but not two refuses at startup
        # before READY, cleanly.
        self.gen_meta()
        meminfo = self.fake_meminfo(60000)
        proc = self.run_engine(
            {"SERVE": "1", "KV_SLOTS": "2",
             "COLI_MENGER_MEMINFO": meminfo,
             "COLI_MENGER_RESERVE_BYTES": "0"}, stdin_text="")
        # both conversations' KV is priced into the expert room
        # at init, so the floor refusal names it and no READY
        # is ever printed
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("holds no slot/layer", proc.stderr)
        self.assertIn("beside KV 100688000", proc.stderr)
        self.assertNotIn("READY", proc.stdout)

    def test_thread_pools_clamped_and_spawn_failure_degrades(self):
        self.gen_meta()
        # COLI_MENGER_THREADS=1: verification pool is 1, OMP team
        # clamped from an absurd env value, run still correct
        proc = self.run_engine({"COLI_MENGER_THREADS": "1",
                                "OMP_NUM_THREADS": "6144"})
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-2000:])
        self.assertIn("(1 threads", proc.stderr)
        self.assertIn("OpenMP team 6144 clamped to 1", proc.stderr)
        # spawn failure everywhere: pilot + verification degrade,
        # the forward still runs (error, not crash/panic)
        proc = self.run_engine(
            {"PILOT": "1", "PILOT_THREADS": "6144",
             "COLI_MENGER_FAIL_THREAD_SPAWN": "1"})
        self.assertIn("Matching tokens:", proc.stdout,
                      proc.stderr[-3000:])
        self.assertIn("verification pool degraded", proc.stderr)
        self.assertIn("prefetch pool degraded: 0 of", proc.stderr)
        self.assertIn("demand loads continue", proc.stderr)
        # preload spawn failure: serve still READY, preload off
        proc = self.run_engine(
            {"SERVE": "1", "Q36_PRELOAD": "1",
             "Q36_PRELOAD_THREADS": "6144",
             "COLI_MENGER_FAIL_THREAD_SPAWN": "1"}, stdin_text="")
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("READY", proc.stdout)
        self.assertIn("preload pool degraded: 0 of", proc.stderr)
        self.assertIn("preload off; demand loads continue",
                      proc.stderr)
        # preload pool clamped to available parallelism
        proc = self.run_engine(
            {"SERVE": "1", "Q36_PRELOAD": "1",
             "Q36_PRELOAD_THREADS": "6144"}, stdin_text="")
        self.assertIn("READY", proc.stdout, proc.stderr[-2000:])
        match = re.search(r"preload: filling the expert cache in "
                          r"the background \((\d+) threads",
                          proc.stderr)
        self.assertIsNotNone(match, proc.stderr[-2000:])
        self.assertLessEqual(int(match.group(1)),
                             os.cpu_count() or int(match.group(1)))

    def test_container_logits_bit_identical(self):
        # non-Menger container: guards inert, logits bit-identical to
        # the pre-fix golden hash
        root = tempfile.mkdtemp(prefix="q30container-")
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        build_container_dir(root)
        dump = os.path.join(root, "logits.bin")
        proc = self.run_engine(
            {"OMP_NUM_THREADS": "1", "DUMP": dump}, root=root)
        self.assertIn("Matching tokens:", proc.stdout, proc.stderr[-2000:])
        self.assertIn("expert format on disk: int8", proc.stderr)
        self.assertNotIn("[menger]", proc.stderr)
        with open(dump, "rb") as fh:
            blob = fh.read()
        self.assertEqual(len(blob), 2 * VOCAB * 4)
        self.assertEqual(hashlib.sha256(blob).hexdigest(),
                         CONTAINER_LOGITS_SHA256)

    @unittest.skipUnless(SEG_BIN, "set QWEN36_SEGMENT_BIN to the "
                                  "segment harness binary")
    def test_segment_open_gs_and_edge_refusal(self):
        # gate 4: segment open sets g_expert_gs=128 via
        # model_init_range; edge refuses cleanly; bad COLI_MENGER is an
        # error return in both, host alive
        self.gen_meta()
        env = dict(os.environ, OMP_NUM_THREADS="2", PILOT="0",
                   COLI_MENGER_BITS="4", COLI_NO_OMP_TUNE="1")
        env.pop("COLI_MENGER", None)
        proc = subprocess.run([SEG_BIN, self.root], capture_output=True,
                              text=True, env=env, timeout=300)
        self.assertEqual(proc.returncode, 0,
                         proc.stdout + proc.stderr[-3000:])
        self.assertIn("g_expert_gs == 128 after segment open", proc.stdout)
        self.assertIn("resident slot misses under a new identity",
                      proc.stdout)
        self.assertIn("reload restamps and hits", proc.stdout)
        self.assertIn("eviction reuse restamps", proc.stdout)
        self.assertIn("segment open refuses corrupt nonexpert cleanly",
                      proc.stdout)
        self.assertIn("segment open refuses gguf.json cleanly", proc.stdout)
        self.assertIn("segment open refuses corrupt config.json cleanly",
                      proc.stdout)
        self.assertIn("segment open refuses corrupt qwen36_meta.json "
                      "cleanly", proc.stdout)
        self.assertIn("edge open refuses corrupt config.json cleanly",
                      proc.stdout)
        self.assertIn("segment open refuses QWEN_DENSE_CACHE cleanly",
                      proc.stdout)
        self.assertIn("segment open refuses QWEN36_EXPERTS_QC cleanly",
                      proc.stdout)
        self.assertIn("edge open refuses Menger dir cleanly", proc.stdout)
        self.assertIn("segment open refuses context 1025 cleanly",
                      proc.stdout)
        self.assertIn("segment open refuses Q36_MAXT=1025 cleanly",
                      proc.stdout)
        self.assertIn("segment open refuses over KV budget cleanly",
                      proc.stdout)
        self.assertIn("segment open succeeds after budget epoch "
                      "re-prices", proc.stdout)
        # B1.4 re-review: ensure_kv fault injection at every
        # allocation ordinal rolls the old KV back whole and a
        # repeated ensure grows; the budget mutex holds under
        # concurrent reserve/release/peek and a scarce race
        for ordinal in (1, 2, 3, 4, 5, 7, 10):
            self.assertIn(
                f"ok ensure_kv ordinal {ordinal}: old KV rolled "
                f"back whole", proc.stdout)
            self.assertIn(
                f"ok ensure_kv ordinal {ordinal}: repeated ensure "
                f"grows", proc.stdout)
        self.assertIn("ok budget concurrency: 8x2000 "
                      "reserve/peek/release clean", proc.stdout)
        self.assertIn("ok budget concurrency: scarce race admits "
                      "exactly four", proc.stdout)
        self.assertIn("all menger_q30_segment tests passed", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
