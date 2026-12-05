# 0042 Models G and F on CroHD: result of protocol 0041

Date: 2026.12.04   Owner: Abdul Mahid   Status: final for protocol 0041; the rule stays the default scorer
Code: `eval/risk_crohd.py` (CPU, about 10 s). Inputs: the four CroHD train scenes as clips under
`data/crohd/clips` (`ingest_clip`, ground scale measured from 589 to 3,699 people per scene,
`run_models --modules density,flow`, GPU about 3 minutes). Results: `data/outputs/risk_crohd/result_crit{5,4,7}.json`
(not in git). Model A is `finetune_e4` with the QNRF per zone maximum (decision 0040, reverted).

## 1. What the data holds (annotated heads, density over at least 9 m2, mean over each 1 s tick)

| scene | ticks | peak density, heads (A's estimate) | events at 5 per m2 | events at 4 per m2 |
|---|---|---|---|---|
| HT21-01 | 17 | 0.85 (1.00) | 0 | 0 |
| HT21-02 | 133 | 3.24 (2.95) | 0 | 0 |
| HT21-03 | 40 | 4.98 (3.99) | 0 | 9 |
| HT21-04 | 40 | 6.68 (6.33) | 14 | 33 |

At the headline level of 5 per m2 only one scene has events. When it is the test scene, the
training scenes hold no positive example, so G and F cannot be trained (0 positives); when another
scene is tested, there is no event to find. At 7 per m2 (sensitivity) there is no event at all.
Model A tracks the true peaks closely here (6.33 against 6.68 on HT21-04).

## 2. Event metrics: not valid

The validation part of each fold (the last 30 percent of a training scene) is 5 to 40 ticks long.
An event counts only after 10 ticks of warning, so validation held no countable event in almost
every fold, and every tuned threshold fell to the lowest value of the grid (0.05). The event F1,
recall and precision of the tuned scorers are therefore not a fair comparison and are not reported
as a result (they are in the JSON). The shipped rule (threshold 1.0, 3 ticks, no tuning) has event
F1 0.286 on HT21-04 at 5 per m2 (recall 0.33, precision 0.25, 3 events after the first 10 ticks).

## 3. Zone tick average precision (needs no threshold; protocol section 7)

| critical level, test scene | rows (positives) | positives G was trained on | rule | rule with projection | G | F |
|---|---|---|---|---|---|---|
| 5 per m2, HT21-04 | 3,908 (44) | 0 | **0.234** | 0.023 | 0.011 | 0.011 |
| 4 per m2, HT21-03 | 3,973 (90) | 13 | **0.057** | 0.040 | 0.045 | 0.023 |
| 4 per m2, HT21-04 | 3,495 (32) | 88 | **0.057** | 0.014 | 0.023 | 0.024 |

With the true head counts as input (oracle, measurement only): rule 0.298, 0.117, 0.150; G 0.011,
0.108, 0.048; F 0.011, 0.106, 0.053.

## 4. Decision and reading

* **G and F are not adopted; the rule stays the default.** The adoption rule of 0041 (better mean
  event F1, 3 of 4 scene wins, recall not lower) cannot be met: only one or two scenes have events.
  On the threshold free measure the rule ranks future critical zones best in every tested case,
  with model inputs and with true inputs.
* Why: CroHD gives at most 101 positive training rows (scenes 01 to 03 never reach 5 per m2), far
  too few for a trained scorer to beat a density threshold. The oracle shows the limit is the
  training data, not Model A: G and F stay below the rule even with perfect counts.
* What the oracle also shows: Model A's counting error costs the rule about a fifth to a half of its
  ranking quality (0.234 against 0.298; 0.057 against 0.117 and 0.150).
* Together with 0037 (four real clips) and 0038 (DroneCrowd), this is the third test of G and F on
  counted or near counted truth, and the third where they do not beat the rule. The finding for the
  report: with the data that exists (no public dense video with many build ups to the critical
  level), a cited density threshold is the stronger early warning; G and F are built, run live
  (decision 0039) and are measured, not claimed.
* What would change it: many scenes with sustained build ups to 4 to 5 per m2 (simulation, or long
  labelled event footage), several minutes each, so validation can hold events.
* Deviations from 0041, stated: DroneCrowd adds no rows (12 tick clips are shorter than the 10 tick
  horizon); the bootstrap over time blocks was not run because the event metrics are not valid.
