# 0033 Merging the two Tier 2 modules into one
Date: 2026-12-02   Owner: Ahmar   Status: DONE, pending Ahmed's and Mahid's confirmation
Context: Ahmed's Tier 2 work (0022, 0023, 0027, 0029 to 0032) reached `main` while we built our own
risk module (0008) for the live site engine. Both used the file names `features/window.py`,
`risk/rule.py` and `ml/configs/risk.yaml`. A merge of `main` into `ahmar-tier1-and-tier2` gave 12
conflicts. This record says what was kept and why.

Decision, one module, Ahmed's as the base:
* Features, window, engine, count rule, persistence, alerts, stop and go, units and the cited
  critical density (5 per m2, K = 3, threshold 1.0): Ahmed's, unchanged except two additions
  below. His version is the better grounded one (metres and seconds, causality rule, a protocol
  with baselines and a bootstrap), and the evaluation code (`eval/risk_metrics.py`) is written
  against it.
* Our `@feature` registry, window buffer and rule are removed (critical density 4 and flag at 0.7
  were placeholders). Decision 0008 is marked superseded.
* Kept from ours, adapted: (1) the live path. The module has no `needs`, so the live scheduler gives
  it its own thread; it waits up to `wait_s` for the slower models' samples, copies the sample
  dicts before reading them (another thread appends to them), and scores with what exists. Offline it
  needs the whole chain as before; live (`build_modules(live=True)`, used by the live streams)
  it needs only density and flow, and points and tracks are optional reads. Without points the
  counts come from A and the layer says `count_rule: a_only`. This is what lets the live site engine (density and flow, under 3 s) run
  risk; `OFFLINE_ONLY` is empty. (2) The scorer slot with its feature order check (p8a), now over
  `FEATURE_NAMES` and configured in `risk_scorer.yaml`. (3) The `history` field for the grey
  "not enough history" display. (4) Our trend projection, as the option `horizon_s` of the rule
  (baseline B2 of 0027). It is 0, off, so the shipped rule is Ahmed's.
* One camera assumption for footage without a camera block: 60 m and 84 degrees (`risk.yaml`).
  The live site engine keeps its own site camera, because its altitude is derived so that one
  120 px zone is one 5 m site cell (80 m across 16 cells; `test_ops.py` asserts 16 x 9). At 60 m and
  84 degrees the footprint would be 108 m and the grid would not map one to one. So DroneCrowd
  gives 0.0563 m per px offline with the assumed camera and 0.0417 m per px in the site engine.
  Both are assumptions; neither is measured.

Evidence: ml suite 585 passed, 4 skipped, ruff clean; backend 144 passed; both frontends green
(see progress.md for the run). New tests: `ml/tests/test_risk_live.py` (density and flow only,
live waiting, gaps, projection, scorer slot, registry).

Not changed: Ahmed's thresholds, window and persistence (chosen on validation, section 7 of 0027);
Mahid's flow layer beyond Ahmed's `speed_var` (already on `main`).
Open issues: the live site engine's risk is labelled `a_only`; its flags are never validated.
