# 0025 Model C precision, recall and F1 per class

Date: 2026.12.01   Owner: Ahmar

## What was measured

`eval/infrastructure_yolo26/class_f1.py` on the 30 val images of `infra_split.json`, weights
`model_c_best.pt`, at the operating point of the pipeline (confidence 0.25, class wise NMS 0.5),
mask IoU 0.5, each object matched once. Nothing was tuned. RTX 4000 Ada. Labels: Kaggle dataset
`ahmar004/sentinel-infra-labels` version 4.

| class | objects | precision | recall | F1 |
|---|---|---|---|---|
| obstruction | 392 | 0.844 | 0.689 | 0.758 |
| wall | 183 | 0.574 | 0.404 | 0.474 |
| barrier | 12 | none | 0.000 | 0.000 |
| gate_exit | 2 | none | 0.000 | 0.000 |
| all | 589 | 0.766 | 0.584 | 0.663 |

The 7 val images of labelling batch 1, the only batch a person reviewed:

| class | objects | precision | recall | F1 |
|---|---|---|---|---|
| obstruction | 97 | 0.841 | 0.598 | 0.699 |
| wall | 41 | 0.833 | 0.488 | 0.615 |
| barrier | 9 | none | 0.000 | 0.000 |
| gate_exit | 2 | none | 0.000 | 0.000 |
| all | 149 | 0.839 | 0.523 | 0.645 |

"none" precision: the model predicts nothing of that class at this confidence.

## Limits

* Val also chose the best epoch, so the figures are optimistic. There is no untouched test set.
* The other 23 val images are drafts of an earlier YOLO26 model submitted without review, so they
  favour what such a model finds. Seven reviewed images are too few for a firm number.
* Known misses in the labels (market stall rows, stadium stands) are listed in `progress.md`.

## What it means

Barrier and exit proposals from Model C cannot be relied on: the site setup must mark them by hand.
Raising them needs more labelled barriers and gates from a person (about 58 barrier and 10 gate
labels exist in all 150 images).
