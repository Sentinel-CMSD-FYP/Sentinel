# Tier 2 completion path (no deadline) — DRAFT FOR SIGN-OFF
Date: 2026-12-04. Based on decisions 0022, 0023, 0027, 0033 (simulator draft, branch `wip/sim-draft`), 0034, 0037 to 0039 and the sprint plan.
Nothing here is a measured result. "Done" means a number from a command, beside its target, with its source.

## A. Problems found in decision 0027 — items 1 to 9 are now answered in 0027 section 12 (2026-12-04); sign that section
(original findings kept below for the record)
Signing 0027 as it stands would leave these open. Items 1 to 4 should be fixed first.

1. **Two contradictory completion criteria.** Section 8 says the headline is the noisy simulation test set. The note at the end of 0027 (2026-12-03) says Tier 2 is complete without Part A. Both cannot be the definition of "done". Pick one and delete the other.
2. **The critical density may be reachable only by an impossible crowd.** The simulator draft (0033) has no body-contact force: its densest settings put people 0.15 m apart. 0027 section 2 labels "critical" at 5 people/m2 from this simulator. A model could learn the simulator's overlap, not crowd behaviour. 0027 does not say what happens if only unphysical runs reach 5.
3. **Two different camera geometries.** Section 9 (proxy) assumes 60 m and 45.6 m2 zones. The simulator draft uses 40 m and 20.3 m2 zones (about 101 people at 5/m2). The results would not be comparable and the text does not say so.
4. **"Noise matched to measured Tier 1 errors" is only partly true.** In 0033, B's miss and false-point ranges come from measurements, but B jitter, missed-head duration, A's zone error and D's speed recovery are assumed. The headline wording overstates this.
5. **Targets are engineering choices** (recall 0.80, precision 0.60, lead 5 s, 6 false alarms per hour). 0027 says so. They are acceptable if signed as such, not as literature values.
6. **Event count may be too small.** Section 6 needs at least 30 events each in validation and test. With 40 test runs this is not guaranteed. The rule exists (no target is judged below 30), but then the headline could end up "not judged".
7. **The proxy tests a different rule from the shipped one** (W_p = 3, persistence 1, against the shipped W = 10, K = 3), and the proxy level `c_p` is set so that 5 % of val zone ticks are positive. It measures counting error only. It is labelled a proxy, which is fine, but it can never support a claim about early warning.
8. **Crowd-11 and UMN have no protocol yet** (section 9 says "added after availability"). Signing now covers nothing for them.
9. **Latency target (p95 <= 1.0 s at 4 streams) is untested**, and B+E is at 4.35 FPS, below its 5 FPS target, so the risk layer may be starved.
10. **Sign-off status:** only Ahmar has signed (2 Dec). Ahmed and Mahid have not.

**Verdict:** it is NOT safe to sign as is. Fix 1 to 4, mark 5 to 9 as known limits in the text, then sign. A signature by the team is theirs to give; I cannot record it.

## B. Stages and gates (no dates; a gate is a pass or fail check)

### Stage 0 — Fix the protocol (blocks everything below)
- 0.1 Edit 0027: one completion definition (A1); validity rule for the simulator (A2); one geometry table with both setups labelled (A3); honest noise wording (A4).
- 0.2 Decide: what if fewer than 30 events? (add runs, or report counts only).
- 0.3 Renumber the simulator record (0033 is taken on main by 0033-tier2-merge).
- **Gate 0:** three signatures in section 10, with date. Until then no test file is generated or scored.

### Stage 1 — Parallel tracks (all independent of each other)
| Track | Work | Output |
|---|---|---|
| T1 Simulator | Add a physical-validity check (minimum person spacing, fundamental diagram: speed against density). Finish the 5 families + pillar. Validate each run with `docs/layers/validate.py`. Pilot seeds 9000+ only. | Pilot runs, validity table |
| T2 Noise measurement | Measure B miss duration and jitter from DroneCrowd val; A zone count error by zone; D speed accuracy (the table is still missing). Replace every "assumed" in 0033. | Table of measured noise parameters |
| T3 Proxy (Part B) | Run `eval/risk_proxy.py`: choose `c_p` and the count source on val, score test once. Bootstrap over clips. | Real-footage proxy numbers |
| T4 Tier 1 gaps | Model B 5-epoch weights: score test once at 0.20. Re-measure E count error and B+E speed on the RTX 4000 Ada. Close E-6 (4.35 FPS vs 5). | Tier 1 table v2 |
| T5 Pipeline | Verify the grey "not enough history" state, flag explanations (FR5), the model switch; add a Tier 2 stage to `check_all.sh`; keep CI green. | Passing checks |
| T6 Extra datasets | Settle Crowd-11 (author reply) and UMN (licence). Look for longer real drone footage (UP-COUNT-TRACK, 0021). | Written availability record |

GPU jobs (T4, parts of T3) run one at a time; announce them.

### Stage 2 — Generate data (needs Gate 0, T1, T2)
- 2.1 Run train 120, validation 40, held-out pillar 8 and test 40 runs, each in clean and noisy form. The test runs are generated **once**, with `--allow-test`, and the manifest with file hashes is committed.
- **Gate 2:** at least 30 events in validation and in test; every run valid; seeds never overlap.

### Stage 3 — Baselines and models (validation only)
- 3.1 Baselines B0 to B2 (and B3 if kept), plus the shipped rule unchanged. Tune on validation.
- 3.2 Model G on window statistics. Rule: higher event F1 than the best baseline, recall no lower.
- 3.3 Model F (LSTM) and the F + G ablation. Rule: F beats B2 on density-forecast MAE, and F + G beats G on validation event F1; otherwise write "F does not earn its place".
- 3.4 Choose W, K in {1, 3, 5}, thresholds and the operating point by the section 7 rule.
- **Gate 3:** all choices frozen in a config with a commit hash. No test file opened.

### Stage 4 — Frozen test (once)
- 4.1 Score the simulation test set and the pillar set once. Report beside the 0027 targets, clean next to noisy, sensitivity at 4 and 7 people/m2, with bootstrap intervals.
- 4.2 Run the 30 real clips with the shipped rule and report the scored time beside the alarm count.
- 4.3 Crowd-11 / UMN transfer only if T6 allows, with its protocol added to 0027 first.
- 4.4 Risk delay at 4 streams (median and p95), all layers under 3 s end to end.
- **Gate 4:** every target is marked met or a gap. A missed target is not edited away.

### Stage 5 — Close
- Results table with data, GPU, threshold and source on every number.
- Decision records for every choice, failure and result.
- Claim wording: "validated on simulation and on public data; not validated on real crush events".
- Tick list v3, `ruff`, `pytest`, CI green, PR merged.

## C. Fail-safes
| If this goes wrong | Do this |
|---|---|
| Only unphysical runs reach 5 people/m2 | Add the overlap correction or lower the critical value in 0027 **before training**, with the reason recorded. Never after seeing val results. |
| Fewer than 30 events | Add runs (seeds never reused); if still short, report counts and judge no target |
| G does not beat the baselines | Ship the rule as the product, report G as "not adopted" with the table (the 0037 precedent) |
| F does not earn its place | Report the ablation and ship G alone |
| Model B 5-epoch weights fail on test | Keep the released weights; record the gap |
| Test result misses a target | Write it as a gap. No retuning on test. |
| GPU busy or down | Develop on CPU with tiny fixtures; queue the job |
| Dataset or licence not available | Record it and mark that experiment "not run"; never fill in numbers |
| Layer format drifts | Validate every produced layer with `validate.py` in CI |
| Speed stays under 5 FPS | Fewer concurrent streams, or a lower resolution, and re-measure F1 each time |
| A teammate's branch conflicts | Merge main first; do not touch their modules |

## D. What is done already (from the repo)
Rule-based risk layer and dashboard; alerts with reasons; metrics code and baselines (`eval/risk_metrics.py`); models G and F trained on real clips (not adopted); the model switch; B fine-tune chosen by the rule; the simulator draft (parked).
