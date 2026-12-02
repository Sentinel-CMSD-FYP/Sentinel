# 0030 Full check on the GPU PC, with a Tier 2 stage
Date: 2026-12-01   Owner: Ahmed
Context: sprint tasks a1 (re-run the checks on the GPU PC) and p9 (Tier 2 stage in `check_all.sh` and CI).

## First run (branch `feat/ml-tier2-eval` at 2c700e2): FAIL
- Stage 2b: 7 tests failed, 528 passed, 5 skipped. Cause: Model A opened `torch.autocast(..., dtype=float16, enabled=False)` on CPU; the container's torch 2.1.0 rejects a float16 CPU autocast even when disabled (`Currently, AutocastCPU only support Bfloat16`). Newer torch, as used by CI and local environments, accepts it, so CI did not show it.
- Stage 8 was a SKIP: no pipeline entry point.

## Changes
- Models A and B open no autocast context unless half precision is on (`density/dmcount.py`, `localization/infer.py`). fp32 and fp16 behaviour are otherwise unchanged.
- Stage 8 now runs `eval/pipeline/tier2_smoke.py`: density, flow, points, tracks and risk on one whole val clip, then checks the risk layer (ticks, fields, value ranges, no flag on an unscored zone, at least one scored zone). Its checks have CPU tests that run in CI.

## Second run, same commit plus these changes: OVERALL PASS
RTX 4000 Ada, driver 595.99.02, container `sentinel-ml-gpu` (torch 2.1.0+cu121), run under `infra/pc/gpu-job.sh` with no other compute process listed before it.

| stage | result |
|---|---|
| GPU + torch, ML lint, ML tests, Model B smoke, tracking smoke, backend, frontend, pipeline with Tier 2 risk | PASS |
| `eval/` tests | SKIP: none exist; the scripts are covered by `ml/tests` |
| per-module stages (flow, density, geometry, risk, features) | SKIP: no separate entry point; covered by `ml/tests`, and all but geometry also run in stage 8 |

Stage 8 output: `clip_006`, 300 frames, 34.1 s in all (points 26.2 s, tracks 2.0 s, flow 1.5 s, density 0.8 s, risk 0.1 s); 144 zones scored at each of the last two ticks (frames 255 and 280); 102 stop-and-go zone-ticks; 0 flags (none was possible, decision 0027 section 9). This is a wiring check, not a speed or accuracy result.

## Not covered
- Model C (infrastructure): not in the risk chain, and `ultralytics` was not listed in the container.
- `apps/web` and the code on `ahmar-tier1-and-tier2`: not on this branch.
- The plan's "GPU run on the demo clips": a val clip was used, so that no test clip is touched for a wiring check.
