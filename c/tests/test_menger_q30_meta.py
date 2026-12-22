#!/usr/bin/env python3
"""B1.1 generator: synthetic config+manifest -> explicit meta.
Every field the engine could otherwise default (DeltaNet layout,
attn gate, zero-centered norms, partial rotary, shared expert) must
be set explicitly; any missing/mismatching input fails loudly and
writes nothing."""
import copy
import json
import shutil
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "tools", "make_qwen30_meta.py")

CFG = {
    "model_type": "qwen3_moe",
    "hidden_size": 2048,
    "num_hidden_layers": 48,
    "num_attention_heads": 32,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "vocab_size": 151936,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 768,
    "norm_topk_prob": True,
    "attention_bias": False,
}
MANIFEST = {
    "repo": "Qwen/Qwen3-30B-A3B",
    "revision": "synthetic-revision",
    "group": 128,
    "levels": [0, 2, 4, 6, 8],
    "entries": {f"L{l}E{e}": {} for l in range(48) for e in range(128)},
}


class MetaGen(unittest.TestCase):
    def run_gen(self, cfg, manifest, nonexpert=True, extra=()):
        tmp = tempfile.mkdtemp(prefix="q30meta-")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        with open(os.path.join(tmp, "config.json"), "w") as fh:
            json.dump(cfg, fh)
        with open(os.path.join(tmp, "manifest.json"), "w") as fh:
            json.dump(manifest, fh)
        if nonexpert:
            open(os.path.join(tmp, "nonexpert.safetensors"), "wb").close()
        proc = subprocess.run([sys.executable, TOOL, tmp, *extra],
                              capture_output=True, text=True)
        meta_path = os.path.join(tmp, "qwen36_meta.json")
        meta = None
        if os.path.exists(meta_path):
            with open(meta_path) as fh:
                meta = json.load(fh)
        return proc, meta

    def test_explicit_meta(self):
        proc, meta = self.run_gen(CFG, MANIFEST)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIsNotNone(meta)
        # the B1.1 field list, exactly
        self.assertEqual(meta["expert_gs"], 128)
        self.assertEqual(meta["layer_types"], ["full_attention"] * 48)
        self.assertEqual(meta["n_layers"], 48)
        self.assertEqual(meta["n_active"], 48)
        self.assertEqual(meta["num_experts"], 128)
        self.assertEqual(meta["topk"], 8)
        self.assertEqual(meta["moe_inter"], 768)
        self.assertEqual(meta["shared_inter"], 0)
        self.assertIs(meta["attn_output_gate"], False)
        self.assertIs(meta["zero_centered_norms"], False)
        self.assertEqual(meta["partial_rotary_factor"], 1.0)
        self.assertIs(meta["norm_topk_prob"], True)
        # derived dims, no gate doubling, full rotary
        self.assertEqual(meta["hidden"], 2048)
        self.assertEqual(meta["q_heads"], 32)
        self.assertEqual(meta["kv_heads"], 4)
        self.assertEqual(meta["head_dim"], 128)
        self.assertEqual(meta["q_head_dim"], 128)
        self.assertEqual(meta["o_in"], 32 * 128)
        self.assertEqual(meta["rope_dim"], 128)
        self.assertIs(meta["has_qk_norm"], True)
        self.assertIs(meta["has_bias"], False)
        self.assertIs(meta["menger_q30p"], True)
        for dn in ("dn_vheads", "dn_kheads", "dn_kdim", "dn_vdim",
                   "dn_convk", "dn_conv_dim"):
            self.assertEqual(meta[dn], 0, dn)

    def test_head_dim_derived_when_absent(self):
        cfg = copy.deepcopy(CFG)
        del cfg["head_dim"]
        proc, meta = self.run_gen(cfg, MANIFEST)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(meta["head_dim"], 64)  # 2048/32, explicit in meta

    def test_missing_field_fails_loud_writes_nothing(self):
        for key in ("hidden_size", "num_attention_heads", "rope_theta",
                    "num_experts", "moe_intermediate_size"):
            cfg = copy.deepcopy(CFG)
            del cfg[key]
            proc, meta = self.run_gen(cfg, MANIFEST)
            self.assertNotEqual(proc.returncode, 0, key)
            self.assertIn(key, proc.stderr)
            self.assertIsNone(meta, key)

    def test_wrong_geometry_fails(self):
        cases = [
            ({"model_type": "qwen3_5_moe"}, "model_type"),
            ({"num_hidden_layers": 40}, "num_hidden_layers"),
            ({"num_experts": 256}, "num_experts"),
            ({"num_experts_per_tok": 4}, "num_experts_per_tok"),
            ({"moe_intermediate_size": 512}, "moe_intermediate_size"),
            ({"norm_topk_prob": False}, "norm_topk_prob"),
            ({"shared_expert_intermediate_size": 512}, "shared"),
            ({"attention_bias": True}, "attention_bias"),
        ]
        for patch, needle in cases:
            cfg = copy.deepcopy(CFG)
            cfg.update(patch)
            proc, meta = self.run_gen(cfg, MANIFEST)
            self.assertNotEqual(proc.returncode, 0, patch)
            self.assertIn(needle, proc.stderr)
            self.assertIsNone(meta, patch)

    def test_wrong_manifest_fails(self):
        for patch in ({"group": 64}, {"levels": [0, 4, 8]},
                      {"revision": ""}):
            man = copy.deepcopy(MANIFEST)
            man.update(patch)
            proc, meta = self.run_gen(CFG, man)
            self.assertNotEqual(proc.returncode, 0, patch)
            self.assertIsNone(meta, patch)

    def test_incomplete_download_fails_unless_partial(self):
        man = copy.deepcopy(MANIFEST)
        del man["entries"]["L47E127"]
        proc, meta = self.run_gen(CFG, man)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing", proc.stderr)
        self.assertIsNone(meta)
        proc, meta = self.run_gen(CFG, man, extra=("--allow-partial",))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIsNotNone(meta)

    def test_missing_nonexpert_fails_unless_partial(self):
        proc, meta = self.run_gen(CFG, MANIFEST, nonexpert=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIsNone(meta)
        proc, meta = self.run_gen(CFG, MANIFEST, nonexpert=False,
                                  extra=("--allow-partial",))
        self.assertEqual(proc.returncode, 0, proc.stderr)


    def test_type_and_interval_refused(self):
        # type/interval per field: no truncation, eps/theta > 0,
        # hidden > 0 and a multiple of the group, heads/vocab > 0
        cases = [
            ({"hidden_size": 2048.5}, "hidden_size"),
            ({"hidden_size": 2000}, "hidden_size"),   # not % 128
            ({"hidden_size": 0}, "hidden_size"),
            ({"hidden_size": True}, "hidden_size"),
            ({"num_attention_heads": 0}, "num_attention_heads"),
            ({"num_attention_heads": 32.0}, "num_attention_heads"),
            ({"num_key_value_heads": -4}, "num_key_value_heads"),
            ({"vocab_size": 0}, "vocab_size"),
            ({"vocab_size": "151936"}, "vocab_size"),
            ({"rms_norm_eps": 0}, "rms_norm_eps"),
            ({"rms_norm_eps": -1e-6}, "rms_norm_eps"),
            ({"rope_theta": 0}, "rope_theta"),
            ({"rope_theta": -1000000.0}, "rope_theta"),
            ({"head_dim": 128.5}, "head_dim"),
            ({"num_experts": 128.0}, "num_experts"),
        ]
        for patch, needle in cases:
            cfg = copy.deepcopy(CFG)
            cfg.update(patch)
            proc, meta = self.run_gen(cfg, MANIFEST)
            self.assertNotEqual(proc.returncode, 0, patch)
            self.assertIn(needle, proc.stderr, patch)
            self.assertIsNone(meta, patch)
        man = copy.deepcopy(MANIFEST)
        man["group"] = 128.0
        proc, meta = self.run_gen(CFG, man)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("group", proc.stderr)
        self.assertIsNone(meta)

    def test_stale_meta_warned_loudly_on_refusal(self):
        tmp = tempfile.mkdtemp(prefix="q30meta-stale-")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        cfg = copy.deepcopy(CFG)
        cfg["num_experts"] = 256          # refusal
        with open(os.path.join(tmp, "config.json"), "w") as fh:
            json.dump(cfg, fh)
        with open(os.path.join(tmp, "manifest.json"), "w") as fh:
            json.dump(MANIFEST, fh)
        open(os.path.join(tmp, "nonexpert.safetensors"), "wb").close()
        meta_path = os.path.join(tmp, "qwen36_meta.json")
        with open(meta_path, "w") as fh:
            fh.write('{"stale": true}\n')
        proc = subprocess.run([sys.executable, TOOL, tmp],
                              capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("STALE", proc.stderr)
        self.assertIn("qwen36_meta.json", proc.stderr)
        with open(meta_path) as fh:       # left in place, not silently
            self.assertEqual(fh.read(), '{"stale": true}\n')  # updated


if __name__ == "__main__":
    unittest.main(verbosity=2)
