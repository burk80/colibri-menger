# colibri-menger

Fork of [JustVugg/colibri](https://github.com/JustVugg/colibri) (Apache-2.0)
adding Menger: nested bitplane expert precision {0,2,4,6,8} chosen by a
governor per expert/token, instead of one fixed format per container.
Any MoE model Colibri runs should be optimizable this way; we do not train
new models, we re-encode existing experts as bitplanes + governor.

Published as the `menger` branch of the burk80/colibri fork
(2026-12-22). The local working copy started as a tarball snapshot of
upstream `main`; rebase onto a real clone before preparing an upstream
patch (step C in the checklist).

## Step A (done 2026-12-22, OLMoE)

- `c/menger_bitplane.h` — nested levels, prefix property
  (8->6->4 == 8->4), q0 = standby zero, byte pricing per level.
- `COLI_MENGER_BITS={0,2,4,6,8}` in `c/olmoe.c` expert load: every expert
  at one fixed level. Default 8 = identity, upstream bit-for-bit.
  Precision changes; bytes read do not yet (layout still one int8 blob).
- `c/tests/test_menger_bitplane.c` — identity, nesting, distinct counts,
  error bounds, byte pricing. Build/run:
  `cc -O2 -Wall -Wextra -o /tmp/t c/tests/test_menger_bitplane.c && /tmp/t`
- Verified: bitplane test green, `make olmoe` builds,
  `tests/test_olmoe_matmul_q` ALL PASS. Tiny-model e2e not run (no torch
  in this environment).

## Step A2 (done 2026-12-22, Q30P reader + preload planner)

- `c/menger_q30p.h` — Q30P package reader: header validation (magic,
  version, group, dims, exact file size, layer/expert), pread of scales +
  prefix planes only per level {0,2,4,6,8}, q0 reads nothing, upgrade
  reads only the delta planes, corrupt/truncated/over-long rejected,
  package names built from integers (no path traversal). Not wired into
  an engine yet; existing behaviour untouched.
- `c/menger_preload.h` — probability-ranked preload planner: q2 warm
  standby, q4/q6 zoom-preload for likely top experts, byte budget and
  deadline budget (bandwidth × window × io_share, never steals from the
  current token), generation-token cancellation, hit/waste/hidden-latency
  stats, PID budget share. Pure logic; PILOT queue wiring is step B3.
- Tests: `c/tests/test_menger_q30p.c`, `c/tests/test_menger_preload.c`
  (synthetic, green incl. ASan/UBSan).

Living todo with done/why/evidence and gates: `CHECKLIST-MENGER.md`.

## Step B1 (done 2026-12-22, Qwen3-MoE forward on Q30P experts)

- B1.1/B1.2: `c/menger_q30_slot.h` + qwen36 wiring — manifest +
  nonexpert detection, explicit meta guard (no DeltaNet defaults),
  fixed level `COLI_MENGER_BITS` {0,2,4,6,8}, tiers/xf/graph off.
- B1.3: `c/menger_q30_identity.h` — cache identity digest binding
  repo/revision/format, manifest, nonexpert, config, meta,
  generation_config, tokenizer, and tokenizer_config /
  chat_template when present (the serve gateway picks its chat
  renderer from those two; the engine itself never reads them, and
  the gateway's read is capped at the identity cap); resident slots
  stamped, lookup misses on another identity. Open verifies EVERY
  package's `package_bytes` + `package_sha256` in parallel
  (available parallelism = min(affinity, cgroup quota, online
  CPUs); `COLI_MENGER_VERIFY_THREADS` may only lower it), the exact
  layers x experts entry set, strict nonexpert header, and refuses
  extra `*.safetensors` shards (incl. a file named exactly
  `.safetensors`), `model.safetensors.index.json` overlays and a
  `gguf.json` beside the manifest (main() refuses it before its
  GGUF branch; `COLI_MENGER=0` remains the explicit force-off).
  Everything parsed before the gate in Menger mode —
  tokenizer/config/meta/generation_config — is byte-capped and
  node/string/depth-budgeted (`json.h`), with tokenizer table/id
  bounds, so a crafted file cannot amplify into RSS ahead of the
  gate; a TOK/argv tokenizer override refuses (unbound). Segment /
  Edge open returns identity and corrupt config/meta refusals as
  errors instead of exiting (weight-load refusals deeper in
  model_init_range remain exit(1)). Verification is at open only:
  the directory must stay immutable while serving (ro mount); a
  same-identity swap after open is the documented TOCTOU boundary.
- Synthetic evidence: `c/tests/test_menger_q30_identity.c`,
  `c/tests/test_menger_q30_engine.py` (26 tests incl. PILOT, serve
  preload, byte-flip/entry-substitution/overlay/gguf.json refusals,
  pre-gate amplification, container logits bit-identical),
  `c/tests/test_menger_q30_segment.c` (resident stamp
  miss/restamp/eviction, corrupt nonexpert/config/meta error
  returns), `c/tests/test_menger_chat_template_cap.py`.
  Real-model start cost is measured in B1.5.

## Step B1.5 + B2.1 (2026-12-22)

- B1.5: real Qwen3-30B-A3B on VM102 — identity verified 6144
  packages / 29.9 GB in 17.6-25.6 s (16 threads), greedy q8 sane,
  teacher-forcing KL q4 0.121 / q6 0.022 vs q8 (128 tokens).
- B2.1: byte-priced expert cache — slot carries `menger_bits` +
  `menger_bytes` (resident prefix), `expert_fetch_bits` upgrades a
  lower resident slot reading only the missing planes (header +
  delta bytes exactly), serves a higher resident as-is with 0 IO,
  zooms to q0 exactly in RAM, full-loads from q0. Existing callers
  keep the fixed `COLI_MENGER_BITS` level via the `expert_fetch`
  wrapper; container behaviour bit-identical. Synthetic proof:
  `c/tests/test_menger_q30_cache.c`. Awaiting the Testaren gate.
- Smallfixes: NOSTREAM final text now goes to stderr with its label
  (was split stdout/stderr, empty in stderr logs); the nonexpert
  identity hash overlaps package verification on one thread of the
  same available-parallelism budget (same SHA, no cache).

## Next

- Step B2.2/B2.3: q0 skip without renorm, byte+count cache caps.
  Note: unpacked int8 slots cost full RAM at any level — level
  saves IO first; packed plane residency (RAM saving) is B2b if
  measurement demands it.
- Step B3: governor hook in moe_ex after router (both routing paths),
  PILOT queue carries prob/level/generation, PID memory+speed setpoints
  fund quality and preload from one budget.
- Step B4: measure tok/s + RSS + bytes/token + KL vs q8, preload hit
  rate / wasted bytes / hidden latency, vs fixed q4/q6.
- Step C: 235B-A22B, same patch. Dense models later by splitting f16
  master the same way.
