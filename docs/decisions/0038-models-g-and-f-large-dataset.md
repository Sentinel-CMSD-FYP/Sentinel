# 0038. Models G and F on a large dataset: built, tested, selectable, rule stays the default

Date: 2026-12-03   Owner: Ahmar   Status: accepted. Follows 0037, which tried the four real clips alone.
Code: `eval/risk_proxy.py extract --split train` (A on DroneCrowd train), `eval/risk_flow_extract.py`
(model D flow on the tick frames of every DroneCrowd clip), `eval/risk_g_f_v3.py` (dataset, training,
validation, test), `ml/src/sentinel_ml/risk/scorer.py` (`ModelScorer`, `ForecastScorer`).
Saved: `data/outputs/risk_g/result_v3.json` (not in git); weights and feature order in `ml/models/risk/`.

## 1. Data

* DroneCrowd (annotated heads, so the label is a counted truth, not a model estimate): train 71
  clips (69 271 zone ticks, 1 028 onsets), validation 10 clips (9 606, 135), test 29 clips
  (29 009, 326). Clips from `trainlist.txt` minus the 10 validation clips; test is the official test
  list. Features come from the feature engine with A counts only (what the live engine has) and
  model D flow with the product settings.
* The four real clips, time blocks with a gap of H ticks (train to 50 percent, validation 50 to
  70, test from 70): train 7 319 (177), validation 2 614 (31), test 4 857 (57). Their label is the
  pipeline's own density at 5 people per m2 (a proxy); in 0037 all positives were in real04.
* Label: a zone below the level now whose density is at or above the level on at least 1 of the
  next 3 ticks (about 3 s). The level is 0.15 per m2 on DroneCrowd (the proxy level of 0034, the
  real critical value 5 is never reached there) and 5 per m2 on real footage. The three density
  features are divided by the level, so the model sees a fraction of the critical value and is
  given the rule's `critical_density` at run time. Rows already at the level are left out.
* Why 3 ticks: DroneCrowd clips have 12 ticks. The horizon of 10 ticks of 0027 cannot be scored.

## 2. Models

* G (`xgb`): XGBoost on density, density trend, density gradient and the flow features (speed
  mean, speed variance, convergence, counter flow). Flow may be missing in a zone (fast drone): it is
  passed as NaN, which XGBoost handles, and does not unscore the zone. Depth 2, 300 trees.
* F (`xgb_forecast`): the density of the last 3 ticks, trend, gradient, the flow features, the
  largest density among the 3 x 3 neighbours and the frame mean density. Depth 2, 100 trees. It
  reads the density history of the feature window (`RiskModule` passes it).
* Hyperparameters chosen on DroneCrowd validation average precision only. Each scorer has its own
  alert threshold, fixed on DroneCrowd validation F1. Test was scored once. Baselines: the rule
  (density over the level) and the rule with projection (trend times the horizon).

## 3. Result (precision, recall, F1 at the validation threshold; 95 percent bootstrap over clips and ticks)

DroneCrowd validation (counted truth, 135 onsets):

| scorer | precision | recall | F1 | interval | AP |
|---|---|---|---|---|---|
| rule | 0.262 | 0.526 | 0.350 | 0.278 to 0.423 | 0.245 |
| rule with projection | 0.192 | 0.304 | 0.236 | 0.166 to 0.302 | 0.131 |
| G | 0.333 | 0.430 | 0.375 | 0.299 to 0.456 | 0.299 |
| F | 0.373 | 0.415 | 0.393 | 0.318 to 0.475 | 0.282 |

DroneCrowd test, once (326 onsets):

| scorer | precision | recall | F1 | interval | AP |
|---|---|---|---|---|---|
| rule | 0.200 | 0.518 | 0.289 | 0.259 to 0.323 | 0.191 |
| rule with projection | 0.179 | 0.331 | 0.233 | 0.193 to 0.274 | 0.122 |
| G | 0.213 | 0.387 | 0.275 | 0.236 to 0.319 | 0.172 |
| F | 0.248 | 0.402 | 0.306 | 0.267 to 0.351 | 0.199 |

Real clips, last block, once (57 onsets, proxy label, thresholds carried from DroneCrowd):

| scorer | precision | recall | F1 | interval | AP |
|---|---|---|---|---|---|
| rule | 0.087 | 0.982 | 0.160 | 0.116 to 0.208 | 0.389 |
| G | 0.234 | 0.789 | 0.361 | 0.277 to 0.448 | 0.278 |
| F | 0.227 | 0.772 | 0.351 | 0.252 to 0.441 | 0.252 |

Leave one real clip out (G trained on DroneCrowd and the other three clips, average precision):
real02 G 0.084 against rule 0.068; real04 G 0.136 against rule 0.486. A regression target (future peak
density) gave no better result (G test F1 0.302, F 0.300) and is not used.

## 4. Decision

* The larger dataset moved G and F from clearly worse (0037) to level with the rule or slightly
  ahead: F has the best F1 on DroneCrowd validation (+0.043) and test (+0.017) and on the real
  block, G wins F1 on validation and the real block and loses 0.014 on DroneCrowd test. Every
  interval overlaps the rule's. Average precision on real footage and on held out real04 is still
  lower than the rule's. Rule 0010 (a margin on validation, no loss on test) is therefore **not
  met for G, and met for F only by a margin inside the noise**. The shipped default stays the rule.
* G and F are completely built and can be chosen without code changes:
  `SENTINEL_RISK_SCORER=g` or `f` (default `rule`) before the site backend starts, or
  `ml/configs/risk_scorer.yaml` for the pipeline. Weights are small and live in `ml/models/risk/`
  with their md5 in `model_meta.json`. The model score is the probability that the zone becomes
  critical within about 3 s; its alert threshold is the scorer's own (`threshold`, 0.66 for G and
  0.70 for F), not the rule's 1.0. Attribution (`why_*`) is the XGBoost contribution share of the
  score (G) or an even spread (F).
* Checked: the scorers give the training probabilities exactly (max difference 0.0 on 1 008 rows of a
  DroneCrowd test clip through the engine); `eval/risk_replay.py` runs all four real clips with G
  and F without error (about 1 s per clip); on real04 G and F flag 51 and 50 zones against 39 for
  the rule, real01 flags none, real03 none (11 ticks). Cost: G about 20 ms per tick for 144 zones
  on CPU, inside the 50 ms budget. The GPU was used only for A on the train clips.
* What would make a model the default: labelled crowd build ups on more scenes (the real clips
  hold one street with onsets), several seconds of horizon (clips of 12 ticks cannot test 10), and a
  win outside the noise on counted truth. The scripts run unchanged on new clips.
