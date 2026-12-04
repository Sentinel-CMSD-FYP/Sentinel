# 0041 Models G and F on dense video with counted heads (CroHD): protocol

Date: 2026.12.04   Owner: Abdul Mahid   Status: fixed before any model is run on CroHD; not changed after results
Context: G (trained risk scorer) and F (forecaster) are core Tier 2 work. 0037 (four real clips, a
label made by the pipeline itself) and 0038 (DroneCrowd, counted heads but low density and 12 tick
clips) could not test early warning on dense crowds. CroHD has video, dense crowds and counted heads.

## 1. Data

* CroHD (MOTChallenge HT21), the four train sequences with public labels: HT21-01 (429 frames),
  02 (3315), 03 (1000), 04 (997); 25 fps, 1920 x 1080, every head boxed in every frame with an id.
  Licence CC BY-NC-SA 3.0 (non commercial, attribute the authors). Stored in `data/crohd/`
  (gitignored), never committed or redistributed. The five test sequences have no public labels and
  are not used.
* DroneCrowd train clips as in 0038, added to every training set.
* Looked at before this protocol: only a rough density check of the annotations (head width taken as
  0.18 m, no model run). No model output on CroHD exists.

## 2. Inputs (what the live product would have)

* Each sequence becomes a clip (`ingest_clip`, 25 fps). Model A (`finetune_e4` with the QNRF per zone
  maximum, `density_layer.yaml`), model D (flow, product settings) and the ground scale measured from
  people (`scale_estimate`, decision 0035 section 11), as for any imported clip without camera facts.
* Ticks as in the product: frames 5, 30, 55, ... (1 Hz). Points and tracks are not used (the live
  engine runs A and D only).

## 3. Density over at least 9 m2

* For each 9 x 16 zone, the area used is the smallest square neighbourhood centred on it (1 x 1,
  3 x 3, 5 x 5 or 7 x 7 zones, cut at the frame border) whose ground area is at least 9 m2, from the
  measured scale. Density = people in that area / its ground area.
* The same rule is used for the label (annotated heads) and for the density features (A's zone
  counts), so both measure the same area.
* Label density at tick t: the mean over the 25 frames up to t of the annotated heads in the area.

## 4. Label (protocol 0027 sections 2 and 3, with CroHD heads as the truth)

* Critical: label density at least 5 people/m2. Event: at least 3 critical ticks in a row; runs
  separated by fewer than 3 non critical ticks are one event.
* Zone tick positive when an event starts in that zone in (t, t + 10] ticks. Ticks inside an event
  are left out (not early warning); the last 10 ticks of a sequence are left out (unknown label).
* Sensitivity, reported and never used for a choice: critical 4 and 7 people/m2.

## 5. Scorers

* Baselines: the rule (A density / 5), the rule with projection (density plus trend times the
  horizon), and the shipped rule unchanged.
* G and F: the feature lists and model settings of 0038 (XGBoost; G depth 2, 300 trees; F depth 2,
  100 trees), not tuned again. Retrained in every fold.

## 6. Leave one scene out

* Four folds. In each, one CroHD scene is the test scene; training uses DroneCrowd train and the
  first 70 percent of each other CroHD scene; validation is the last 30 percent of each other scene
  (with a gap of 10 ticks).
* On validation only: each scorer's alert threshold and its persistence K in {1, 3}, by event F1.
* The test scene is scored once per fold with the frozen threshold and K.

## 7. Metrics and reporting

* Event recall, alert precision, event F1, median lead time (protocol 0027 section 4); zone tick
  precision, recall, F1 and average precision (as 0038, for comparison).
* Per scene and the mean over the four; 95 percent bootstrap over scenes and 10 s time blocks.
* G or F becomes the default scorer only if its mean event F1 over the four test scenes is higher
  than the best baseline's, it wins in at least 3 of the 4 scenes, and its recall is not lower.
  Otherwise the rule stays and the result is reported as it is.

## 8. Limits stated in advance

* CroHD is elevated CCTV, not drone footage; four scenes only.
* The scale is measured from people (about 20 to 40 percent error in area, 0035); label and features
  use the same scale, so the comparison between scorers is fair even if absolute densities are off.
* No real crush is in the data. A flag means a crowded zone by the cited level, decision support only.
