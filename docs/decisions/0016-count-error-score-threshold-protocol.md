# 0016 Tracker score threshold per clip: protocol (fixed before any experiment runs)
Date: 2026-11-30   Owner: Ahmed
Context: the clip failure analysis (`eval/clip_failure_analysis.py`, commit 725f005) found that the worst test clips lose most of B's correct heads at the tracker's fixed `score_thr` 0.35. On clips 108, 17 and 18, B's recall at its own 0.20 threshold is 0.59, 0.21 and 0.23, but only 0.05, 0.04 and 0.07 of the GT points survive 0.35 (median score of correct heads 0.24 to 0.27, against 0.56 on the best clip). Across the 30 test clips, the share of GT points the tracker keeps correlates with the filtered count error at -0.93 (Spearman, 30 clips; a link, not proof of cause). Source: DroneCrowd test, every 25th frame, 10 px.

## Facts and caveats that go with every number below
1. **The cause was found by looking at the test clips.** Test has been scored twice (38.7 %, then 37.9 %) and examined once more for this diagnosis. A third scoring is therefore not blind and must be labelled "third look at test".
2. **Val cannot show this problem.** B trained on the val clips, so its scores there are high (clip median score 0.36 to 0.69; at 0.35, 0.50 to 0.89 of GT points are kept). Val can only check that a candidate does no harm where scores are already high. It cannot prove the candidate helps on unseen footage.
3. Everything else stays frozen at `ml/configs/tracker_selected.yaml` (`min_hits` 3, `max_age` 25, gate and Kalman values, border rule). No CMC, no altitude scaling in this experiment.
4. B's points are not regenerated; both candidates only change which of B's saved points (saved down to 0.05) the tracker accepts.
5. Test is scored once, for the chosen candidate only.

## Candidates (two, plus the reference)
- **Reference:** global `score_thr` 0.35 (current frozen setting). Val and test numbers exist already.
- **A, lower global threshold:** global `score_thr` 0.25. One number, no per-clip logic.
- **C, per-clip relative threshold:** for each clip, `thr = clamp(r x m, 0.20, 0.35)`, where `m` is the median score of B's points with score >= 0.20 over the clip's first 100 frames (the whole clip if shorter). The floor 0.20 is B's own operating threshold; the cap 0.35 is the current setting, so C is never stricter than the reference. `r` is **calibrated once on val**: `r = 0.35 / mean over the 10 val clips of m`. No other free parameters, no grid. In live use the first 100 frames would use the running median; this experiment uses the same first-100-frame value for the whole clip, which is a small offline simplification and is stated in the result.

## Selection rule (val only, fixed now)
1. A candidate passes the **do-no-harm guard** if on val its mean count error with the 45-frame filter is at most **1.0 point above the reference** (the reference's own val number is recomputed in the same run) **and** its mean GT-people coverage is at least **0.88** (the floor already used in step 3 of decision 0009).
2. Among passing candidates choose the lower filtered count error on val. If the two are within 1.0 point, **choose C**, because it targets the diagnosed cause (clip-dependent scores).
3. If neither passes, the reference stays and the result is reported as "no improvement found".
4. Then the chosen candidate is scored **once** on test with the same script and labels as run 2.

## What gets reported (whatever the outcome)
- Val: reference, A, C side by side (count error filtered and unfiltered, ids per person, coverage), plus the value of `r` and the per-clip `m` and `thr` for C.
- Test (chosen candidate only): filtered and unfiltered count error, per-clip table, IDF1 and HOTA from TrackEval as in run 2, and the same label "third look at test, not blind".
- Against the targets: 25 % and 35 % (pending sign-off). If the number does not reach 35 %, say so as a gap.
- A worse result than 37.9 % is reported in the same way and logged here.

## Limits stated in advance
- The count error counts unique IDs. Raising recall also adds fragments (about 2 ID switches per person already), so the unfiltered error may rise while the filtered error falls. Both are shown.
- This changes only the tracker's input threshold. It does not improve B itself; the larger fix (better detections on unseen footage) is still Tier 2 work.
- No claim is made about unseen real footage. Both the cause and the test number come from DroneCrowd.

Evidence: `data/outputs/clip_failure/clip_failure_test.csv` and `clip_failure_val.csv`; commit 725f005.
Alternatives & why not: a threshold chosen per clip on test (that is tuning on test); retraining B (needs the GPU and a Kaggle budget fixed first); redefining the count metric (not allowed to change after the fact).
Open issues: the supervisor has not answered 25 % versus 35 %.

## Val result (run 2026-11-30, `eval/score_thr_candidates.py`, `ml/configs/score_thr_candidates.yaml`)
Source: DroneCrowd val, 10 clips, 3000 frames, frozen tracker (`tracker_selected.yaml`), B's points saved down to 0.05. B trained on these clips, so val is optimistic and cannot show the gain on unseen footage.
| candidate | count error, every ID | count error, >= 45 frames | ids per person | GT-people coverage | spurious ids | extra ids |
|---|---|---|---|---|---|---|
| reference (global 0.35) | 54.7 % | 11.2 % | 1.55 | 0.904 | 391 | 829 |
| A (global 0.25) | 89.9 % | 12.3 % | 1.90 | 0.940 | 787 | 1083 |
| **C (per clip)** | 66.9 % | **6.8 %** | 1.67 | 0.924 | 536 | 937 |

- C: `r` = 0.7237 (calibrated on these 10 clips). Per-clip thresholds 0.252 (clip 84) to 0.350 (clips 52, 59, 71, 73). Six of 10 clips fall below 0.35.
- Guard: A is 1.1 points above the reference (limit 1.0), so A fails. C is 4.4 points below it and keeps coverage 0.924 (floor 0.88), so C passes.
- **Selected by the pre-declared rule: C.**
- What the table does not say: the unfiltered error is worse for C (66.9 % against 54.7 %) because more accepted heads also means more broken tracks. The target uses the filtered measure, but fragmentation is real and is reported.
- The reference's filtered val error here (11.2 %) differs from decision 0008's 10.1 % because this run also uses the later frozen `max_age` 25.
- Next, per this protocol: score C once on test, labelled "third look at test, not blind".
