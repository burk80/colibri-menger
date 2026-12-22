#!/usr/bin/env python3
"""Generate qwen36_meta.json for a Menger Q30P Qwen3-30B-A3B directory.

B1.1 of colibri-menger. The qwen36 engine's defaults are Qwen3.6's
(DeltaNet layers i%4!=3, attn_output_gate, zero-centered norms,
partial_rotary 0.25, shared expert 512); a Qwen3-MoE directory that
relied on any of them would silently run the wrong architecture.
This generator therefore writes EVERY field load_meta reads,
explicitly, derived from config.json + manifest.json and cross-checked
against the Qwen3-30B-A3B geometry. Any missing or mismatching field
is a loud error listing all problems, and nothing is written.

Metadata only: no weight conversion, no container. Usage:
    make_qwen30_meta.py <model-dir> [--allow-partial] [--out PATH]
--allow-partial skips the complete-entries / nonexpert presence
checks (pilot directories); geometry checks always apply.
"""
import json
import math
import os
import sys

EXPECTED = {
    "num_hidden_layers": 48,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 768,
}
GROUP = 128
LEVELS = [0, 2, 4, 6, 8]


def _is_int(v):
    return type(v) is int          # bool is not an integer here


def _is_num(v):
    return type(v) in (int, float) and math.isfinite(v)


def build_meta(cfg, manifest, errors):
    """Return the explicit meta dict, appending every problem to errors.

    Types and intervals are checked per field, not just equality: a
    float 2048.5 hidden_size, eps 0 or a negative vocab must fail here
    rather than be written into meta for the engine to truncate.
    """
    def req(d, key, where):
        if key not in d:
            errors.append(f"{where}: missing required field {key!r}")
            return None
        return d[key]

    def req_int(d, key, where, lo=None, hi=None, multiple=None):
        v = req(d, key, where)
        if v is None:
            return None
        if not _is_int(v):
            errors.append(f"{where}: {key}={v!r} is not an integer")
            return None
        if lo is not None and v < lo:
            errors.append(f"{where}: {key}={v}, must be >= {lo}")
        if hi is not None and v > hi:
            errors.append(f"{where}: {key}={v}, must be <= {hi}")
        if multiple and v % multiple:
            errors.append(f"{where}: {key}={v} is not a multiple of "
                          f"{multiple} (the expert group)")
        return v

    def req_pos_float(d, key, where, hi):
        v = req(d, key, where)
        if v is None:
            return None
        if not _is_num(v) or not 0 < v <= hi:
            errors.append(f"{where}: {key}={v!r} must be finite and "
                          f"in (0, {hi}]")
            return None
        return v

    if cfg.get("model_type") != "qwen3_moe":
        errors.append(f"config.json: model_type {cfg.get('model_type')!r} "
                      "!= 'qwen3_moe' (refusing non-Qwen3-MoE geometry)")
    for key, want in EXPECTED.items():
        got = req_int(cfg, key, "config.json")
        if got is not None and got != want:
            errors.append(f"config.json: {key}={got!r}, Qwen3-30B-A3B "
                          f"expects {want}")
    if cfg.get("norm_topk_prob") is not True:
        errors.append(f"config.json: norm_topk_prob="
                      f"{cfg.get('norm_topk_prob')!r}, expected true")
    shared = cfg.get("shared_expert_intermediate_size", 0)
    if shared not in (0, None):
        errors.append(f"config.json: shared_expert_intermediate_size="
                      f"{shared!r}, Qwen3-MoE has no shared expert")
    if cfg.get("attention_bias") not in (False, None):
        errors.append("config.json: attention_bias true is not the "
                      "Qwen3-MoE layout this engine path implements")
    if cfg.get("mlp_only_layers"):
        errors.append("config.json: mlp_only_layers non-empty is not "
                      "Qwen3-30B-A3B (every layer is MoE)")

    hidden = req_int(cfg, "hidden_size", "config.json",
                     lo=GROUP, hi=65536, multiple=GROUP)
    q_heads = req_int(cfg, "num_attention_heads", "config.json",
                      lo=1, hi=4096)
    kv_heads = req_int(cfg, "num_key_value_heads", "config.json",
                       lo=1, hi=4096)
    vocab = req_int(cfg, "vocab_size", "config.json",
                    lo=1, hi=16777216)
    eps = req_pos_float(cfg, "rms_norm_eps", "config.json", 1.0)
    theta = req_pos_float(cfg, "rope_theta", "config.json", 1e9)
    head_dim = cfg.get("head_dim")
    if head_dim is not None and not (_is_int(head_dim)
                                     and 1 <= head_dim <= 4096):
        errors.append(f"config.json: head_dim={head_dim!r} must be an "
                      "integer in 1..4096")
        head_dim = None
    if head_dim is None and hidden and q_heads:
        if hidden % q_heads:
            errors.append(f"config.json: hidden_size {hidden} not "
                          f"divisible by num_attention_heads {q_heads} "
                          "and no explicit head_dim")
        else:
            head_dim = hidden // q_heads
    if q_heads and kv_heads and q_heads % kv_heads:
        errors.append(f"config.json: num_attention_heads {q_heads} not "
                      f"a multiple of num_key_value_heads {kv_heads}")

    group = req_int(manifest, "group", "manifest.json")
    if group is not None and group != GROUP:
        errors.append(f"manifest.json: group={group!r}, expected {GROUP}")
    levels = req(manifest, "levels", "manifest.json")
    if levels is not None and not (isinstance(levels, list)
                                   and all(_is_int(x) for x in levels)
                                   and levels == LEVELS):
        errors.append(f"manifest.json: levels={levels!r}, expected {LEVELS}")
    repo = req(manifest, "repo", "manifest.json")
    revision = req(manifest, "revision", "manifest.json")
    if repo is not None and not (isinstance(repo, str) and repo):
        errors.append("manifest.json: repo must be a non-empty string")
    if revision is not None and not (isinstance(revision, str) and revision):
        errors.append("manifest.json: revision must be a non-empty string")

    if errors:
        return None
    return {
        # marker: engine refuses a Menger directory whose meta lacks it
        "menger_q30p": True,
        "menger_repo": repo,
        "menger_revision": revision,
        "hidden": hidden,
        "n_layers": EXPECTED["num_hidden_layers"],
        "n_active": EXPECTED["num_hidden_layers"],
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "q_head_dim": head_dim,       # no attn_output_gate doubling
        "k_head_dim": head_dim,
        "v_head_dim": head_dim,
        "o_in": q_heads * head_dim,
        "rope_dim": head_dim,         # partial_rotary_factor 1.0
        "expert_gs": GROUP,
        "expert_down_bits": 0,        # no mixed layout: down is Q30P too
        "expert_down_gs": 0,
        "num_experts": EXPECTED["num_experts"],
        "topk": EXPECTED["num_experts_per_tok"],
        "moe_inter": EXPECTED["moe_intermediate_size"],
        "shared_inter": 0,
        "n_group": 1,
        "topk_group": 1,
        "dn_vheads": 0,               # no DeltaNet anywhere
        "dn_kheads": 0,
        "dn_kdim": 0,
        "dn_vdim": 0,
        "dn_convk": 0,
        "dn_conv_dim": 0,
        "partial_rotary_factor": 1.0,
        "rope_theta": theta,
        "rms_eps": eps,
        "attn_output_gate": False,
        "norm_topk_prob": True,
        "zero_centered_norms": False,  # HF Qwen3 norms are full gamma
        "has_bias": False,
        "has_qk_norm": True,
        "layer_types": ["full_attention"] * EXPECTED["num_hidden_layers"],
        "vocab_size": vocab,
    }


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    allow_partial = "--allow-partial" in argv
    out = None
    if "--out" in argv:
        i = argv.index("--out")
        if i + 1 >= len(argv):
            print("make_qwen30_meta: --out needs a path", file=sys.stderr)
            return 2
        out = argv[i + 1]
        args = [a for a in args if a != out]
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    root = args[0]
    out = out or os.path.join(root, "qwen36_meta.json")

    def refuse():
        # A pre-existing meta the engine would happily load must not
        # silently survive a refused regeneration: warn loudly that it
        # is stale (it is left in place; deleting user files is not
        # this tool's call, but nobody should trust it after this).
        if os.path.isfile(out):
            print(f"make_qwen30_meta: WARNING: existing {out} is STALE "
                  "-- this run refused and did not update it; the engine "
                  "would still load the old meta. Delete it or fix the "
                  "input and regenerate before running.",
                  file=sys.stderr)
        return 2

    errors = []
    cfg = manifest = None
    for name in ("config.json", "manifest.json"):
        path = os.path.join(root, name)
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            errors.append(f"{path}: cannot read ({exc})")
            continue
        if name == "config.json":
            cfg = data
        else:
            manifest = data
    if cfg is None or manifest is None:
        for e in errors:
            print(f"make_qwen30_meta: {e}", file=sys.stderr)
        return refuse()

    meta = build_meta(cfg, manifest, errors)

    if not allow_partial:
        if not os.path.isfile(os.path.join(root, "nonexpert.safetensors")):
            errors.append(f"{root}: nonexpert.safetensors missing "
                          "(--allow-partial for a pilot directory)")
        entries = manifest.get("entries")
        want = EXPECTED["num_hidden_layers"] * EXPECTED["num_experts"]
        if not isinstance(entries, dict):
            errors.append("manifest.json: entries missing or not an object")
        else:
            missing = [f"L{l}E{e}"
                       for l in range(EXPECTED["num_hidden_layers"])
                       for e in range(EXPECTED["num_experts"])
                       if f"L{l}E{e}" not in entries]
            if missing:
                errors.append(f"manifest.json: {len(missing)} of {want} "
                              f"expert entries missing (first: {missing[0]}); "
                              "download incomplete or --allow-partial")

    if errors:
        for e in errors:
            print(f"make_qwen30_meta: {e}", file=sys.stderr)
        print("make_qwen30_meta: refusing, nothing written", file=sys.stderr)
        return refuse()

    tmp = out + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, out)
    print(f"[meta] {out}: Qwen3-30B-A3B explicit "
          f"(48 full_attention, 128 experts topk 8, inter 768, "
          f"expert_gs 128, shared 0, gate off, partial_rotary 1.0)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
