# 0037. Models G and F on the four real videos: not adopted, the rule stays

Date: 2026-12-03   Owner: Ahmar   Status: accepted (result of Phase B of the plan of 2026.12.03)
Context: G is a trained risk scorer per zone, F forecasts whether a zone becomes critical soon.
Protocol of 0027 section 9 and the rule of 0010 (tune on validation only, score test once). Code:
`eval/risk_dataset.py` (features per tick from the stored layers of real01 to real04, measured
ground scale) and `eval/risk_g_f.py`. Saved result: `data/outputs/risk_g/result.json` (not in git).

## 1. Label and splits (a PROXY, not a counted truth)

* Label: a zone that is below 5 people per m2 now becomes critical when the pipeline's own zone
  density (counts by the Tier 1 rule, measured ground scale) is at least 5 on 2 of the next 5 ticks
  (1 tick is about 1 s). H is 5 and not 10 because the clips are short: real01 75 ticks, real02 30,
  real03 11, real04 52. Rows already critical are left out (not early warning, as 0027).
* The density that makes the label comes from the same pipeline that makes the features, so the
  label is a model estimate, and an error of the counts is a label error. Only real04 has onsets
  in volume (real02 has few, real01 and real03 none at 5 per m2).
* Splits by time block inside each clip with a gap of 5 ticks: train to 50 percent, validation 50
  to 70 percent, test from 70 percent. Rows: train 5983 (162 positives), validation 1943 (12
  positives), test 3865 (23 positives). All positives of train and test are in real04.

## 2. Models

* G: XGBoost on the zone's tick features density, density trend and density gradient (the three
  that are valid without flow; the flow features are invalid on 6 percent of real02 and 47 percent
  of real04 ticks and a scorer must not score a zone with a missing input). Depth 2, 100 trees,
  chosen on validation average precision.
* F: XGBoost on the density of the last 5 ticks, trend, gradient, the largest density among the 8
  neighbour zones and the frame mean density. Depth 3, 100 trees.
* Baselines: the rule (density over 5, no early warning) and the rule with projection (density plus
  trend times the horizon), both as scores from 0 to 1. Every scorer gets its own threshold, fixed
  on validation F1.

## 3. Result (precision, recall, F1 at the validation threshold, 95 percent bootstrap over ticks)

Validation (12 positives):

| scorer | precision | recall | F1 | average precision |
|---|---|---|---|---|
| rule | 0.174 | 0.333 | 0.229 | 0.064 |
| rule with projection | 0.071 | 0.250 | 0.111 | 0.034 |
| G | 0.182 | 0.333 | 0.235 | 0.169 |
| F | 0.118 | 0.333 | 0.174 | 0.072 |

Test, scored once with the frozen thresholds (23 positives):

| scorer | precision | recall | F1 | 95 percent interval | average precision |
|---|---|---|---|---|---|
| rule | 0.246 | 0.652 | **0.357** | 0.222 to 0.462 | 0.302 |
| rule with projection | 0.058 | 1.000 | 0.110 | 0.059 to 0.154 | 0.102 |
| G | 0.211 | 0.652 | 0.319 | 0.196 to 0.418 | 0.195 |
| F | 0.177 | 0.739 | 0.286 | 0.182 to 0.375 | 0.160 |

Leave one clip out (G trained on the three other clips, average precision on the held out clip):
real02 G 0.030 against rule 0.036; real03 G 0.483 against rule 0.371 (7 positives); real04 G 0.062
against rule 0.347.

## 4. Decision

* **G and F are not adopted.** The rule of 0010 asks for a margin on validation and no loss on
  test. G is level with the rule on validation F1 (0.235 against 0.229, with 12 positives, the
  intervals cover 0 to 0.46) and loses on test (F1 0.319 against 0.357, average precision 0.195
  against 0.302) and on real04 when that clip is held out. F loses on both. The projection baseline
  is worse than the plain rule at this horizon. The shipped scorer stays `kind: rule`
  (`ml/configs/risk_scorer.yaml`), so the site, the live engine and the alerts are unchanged.
* Why they lose, in the data: 23 positives in test and 12 in validation, all from one clip; four
  clips of 11 to 75 s; a label made by the system being scored. A model that learns on 162 onsets
  of one street (real04) does not carry to another camera. This is a limit of the data, not a
  proof that a trained scorer cannot help.
* What would change it: labelled footage with real crowd build ups (Ahmar's head points or the
  simulation of Part A), several scenes with onsets, and a counted label instead of a pipeline
  estimate. The scripts run unchanged on new clips (`eval/risk_dataset.py`, `eval/risk_g_f.py`).
* Latency of G if it were used: 144 zones per tick, about 20 ms measured on CPU (XGBoost, 100 trees, depth 2, mostly
  the DMatrix set up), inside the 50 ms budget. Training both models takes seconds on CPU; the GPU was not needed
  for data this small, and the site backend stayed stopped meanwhile (rule 6).
* The plumbing stays in place (`ModelScorer`, `XGBModel`, `load_scorer`) with `xgboost` and
  `scikit-learn` installed in the venv for the `ml[risk]` extra.
