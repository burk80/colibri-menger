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

## Next

- Step B1: BF16 nonexpert + config-driven Qwen3-MoE forward on Q30P
  experts at fixed level (expert_gs=128 fits matmul_q_gs; meta file from
  config+manifest, no weight conversion back to a Colibri container).
- Step B2: byte-priced expert cache, per-slot level, q0 skip without
  renorm. Note: unpacked int8 slots cost full RAM at any level — level
  saves IO first; packed plane residency (RAM saving) is B2b if
  measurement demands it.
- Step B3: governor hook in moe_ex after router (both routing paths),
  PILOT queue carries prob/level/generation, PID memory+speed setpoints
  fund quality and preload from one budget.
- Step B4: measure tok/s + RSS + bytes/token + KL vs q8, preload hit
  rate / wasted bytes / hidden latency, vs fixed q4/q6.
- Step C: 235B-A22B, same patch. Dense models later by splitting f16
  master the same way.
