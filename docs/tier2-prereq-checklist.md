# Tier 2 prerequisites checklist (Claude's working list)
Started 2026-12-04. Purpose: everything that must exist before the five completion points of decision 0027 section 12.1 can be worked on. A box is ticked only when the thing exists and was checked by a command; the evidence is written beside it. [AHMED] = needs a person or the GPU PC.

## P1 Simulator restored and fixed
- [x] P1.1 Restore the simulator files from branch `wip/sim-draft` into the working tree (no checkout) — `git show wip/sim-draft:<file>`, 7 files + spec; `ml/pyproject.toml` `sim` extra re-added
- [x] P1.2 Move the spec record off the taken number 0033 (new number 0040) — `docs/decisions/0040-simulation-scenario-spec.md`, pilot record is 0041
- [x] P1.3 Switch the simulator to the 60 m / 84 degree geometry of 0027 12.2 — zone area 45.6 m2, tested
- [x] P1.4 Raise the agent cap (700 to 1200); 5.6 to 6.5 people/m2 reached in the pilot
- [x] P1.5 Admissibility measure in the run output (`critical_spacing_m`, `admissible`); also added the hard-core body contact (`engine.separate`) because the pilot showed it was needed
- [x] P1.6 `pytest ml/tests`: 645 passed, 3 skipped; `ruff check` clean in `ml/` and on the three new eval scripts

## P2 Noise model measured, not assumed
- [x] P2.1 Model B (released weights) miss, false, jitter, run lengths on val: `eval/b_noise_measure.py`, 0027 12.4 (done 2026-12-04)
- [x] P2.2 Measured B values are the defaults of `export.Noise` (that is where the noise lives, not the yaml); spec 0040 section 6 updated
- [x] P2.3 `eval/a_d_noise_measure.py zone` written; 4 unit tests on synthetic data pass; NOT run on real layers yet (needs A's layers for val clips)
- [x] P2.4 `eval/a_d_noise_measure.py speed` written (no unit test of the speed branch yet); NOT run on real layers yet
- [x] P2.5 A and D layers made for the 10 val clips on the RTX 4000 Ada (GPU was idle) and measured: A SD 18 to 41 %, bias 0.60 to 1.17; D recovers 0.15 to 0.28 of people speed (0027 12.4). Simulator noise updated to these.
- [x] P2.6 B 5-epoch weights run on val (4 min 40 s, GPU) and measured at 0.20: miss 13.5 %, false 12.2 %, jitter 2.17 px

## P3 Pilot and the critical-density decision (0027 12.3, 12.5)
- [x] P3.1 `eval/sim_pilot_report.py`
- [x] P3.2 Four pilot runs of the simulator, last one in `data/outputs/sim/pilot/` (20 runs, about 12 min on 6 CPU workers)
- [x] P3.3 `docs/decisions/0041-sim-pilot-critical-density.md`: 5 people/m2 kept
- [x] P3.4 In 0041: 0.15 admissible events per run, so about 300 runs per split (rough, from 20 runs; re-estimate on validation)

- [x] P3.5 Yield pilot (8 runs per family, narrower doors): 0.175 events per run, no real gain; design locked, sizes fixed at 52 runs per family (0041)

## P4 Hand-offs
- [x] P4.1 Sign-off of 0027 section 12 filled in on 2026-12-04 (section 10): Ahmed's row by Ahmed; Mahid's and Ahmar's rows record that Ahmed asked them and they agreed, marked 'reported by Ahmed', not written by them
- [x] P4.2 P1 to P3 are all ticked; the five completion points can start once P4.1 is signed

## Log
(each line: date, what, command, real result)
2026-12-04 `eval/b_noise_measure.py` on 10 val clips: miss 15.0 %, false 12.3 %, jitter 2.2 px (reproduces 0032 precision 0.877 / recall 0.850).
2026-12-04 pilot, 4 variants of the simulator, see 0041. Final: 6 of 20 runs reach 5 people/m2, 3 admissible events in 20 runs.
2026-12-04 Not done (needs a person or the GPU PC): P2.5, P2.6, P4.1. Not done by choice: the speed branch of `a_d_noise_measure.py` has no unit test.
2026-12-04 GPU PC (RTX 4000 Ada, idle before and after; no other job seen in nvidia-smi): B e5 infer on val 4m40s; A and D layers 10 clips; results in 0027 12.4.

# Main Tier 2 (the five points of 0027 section 12.1)
## 1 Part A: simulation, baselines, Model G, frozen test
- [ ] 1.1 Generate validation runs (52 per family, running since 2026-12-04, 24 CPU workers)
- [ ] 1.2 Generate train runs (52 per family)
- [ ] 1.3 At least 30 admissible events in validation (else add runs with new seeds)
- [x] 1.4 `eval/sim_risk_eval.py` (B0, B1, B2, shipped rule, bootstrap, admissible vs all); 1 unit test; mechanics checked on the pilot only (not a result)
- [ ] 1.5 Baselines scored on validation, operating points chosen
- [ ] 1.6 Model G trained on train, tuned on validation
- [ ] 1.7 G against the best baseline on validation (rule of 0027 section 8)
- [ ] 1.8 Freeze (config + weights + commit); generate the test set once (`--allow-test`); score once
## 2 Part B proxy
- [x] 2.1 Already done by Ahmar, decision 0034: val F1 0.866 (B only, epoch 5), test scored once F1 0.801 (CI 0.737 to 0.850). Read, not re-run.
## 3 Model F
- [ ] 3.1 F trained, compared with G (F + G against G, density-forecast MAE against B2)
## 4 Pipeline and risk layer
- [ ] 4.1 Run `infra/pc/check_all.sh` (has a Tier 2 stage); window and grey-state tests
- [ ] 4.2 Trained G inside the pipeline (the model switch of 0039 exists)
- [ ] 4.3 Risk delay at 4 streams (needs B+E at 5 FPS, E-6)
## 5 Results table
- [ ] 5.1 One table, every number beside its target with its source; gaps stated
