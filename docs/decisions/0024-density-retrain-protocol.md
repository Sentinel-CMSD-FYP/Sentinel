# 0024 Model A retraining with scale and low light augmentation: protocol

Date: 2026.12.01   Owner: Ahmar   Status: fixed before any run; not changed after results

## Context

DroneCrowd test, `finetune_e4`, mean absolute relative count error per frame (decision 0007):
sparse 25.1% and moderate 28.0% against provisional figures of 15%; day only 10.2% and 24.6%.
The causes read from the test results: night clips 69, 70, 74 undercount, and the low altitude
clips 17 and 18 (large heads) overcount by about 70%.

Decision 0007 said no retraining from test findings. On 2026.12.01 Ahmar chose to retrain anyway,
with that declared. So:

* the idea for this work comes from test results, and any new test number is **not blind**;
* it would be the third time Model A is scored on test (zero shot, `finetune_e4`, this one);
* night is out of scope (decision 0019) and no claim is made about it.

## What changes

Training augmentation only. Data, split, losses, crop 512, batch 10, Adam 1e-5 and seed 0 stay as
in `density_train.yaml`. Every candidate starts from `finetune_e4`, trains on the 72 train clips
(stride 5) for at most 6 epochs, and every epoch checkpoint is kept.

| candidate | augmentation | config |
|---|---|---|
| C0 | none: `finetune_e4` as it is (the baseline, not retrained) | |
| C1 | random scale, log uniform factor 0.7 to 2.0 | `density_aug_scale.yaml` |
| C2 | low light with probability 0.3: gamma 1.5 to 3.0, gain 0.4 to 1.0, noise sigma 0 to 6 | `density_aug_light.yaml` |
| C3 | both | `density_aug_both.yaml` |

No other candidate is added after results are seen.

## How the choice is made (val only)

Val is 10 held out train clips (stride 10, 300 frames). It holds no night clip and no clip like
17 or 18, so besides the plain frames two fixed changes of the same frames are scored:

* plain: the frame as it is;
* zoom: the central 1/1.6 of width and height, resized to the full frame, GT = heads inside it;
* dark: pixel = (pixel ^ 2.2) times 0.6 on a 0 to 1 scale, GT unchanged.

Bins and error as in decision 0005. For a model, S = the mean over the three views of
(sparse error + moderate error) / 2.

1. Guard: on the plain view none of sparse, moderate or dense may be more than 2.0 points worse
   than C0.
2. Among all epoch checkpoints of C1 to C3 that pass the guard, the one with the lowest S wins.
3. It must beat C0's S by at least 1.0 point. Otherwise C0 stays and test is not scored.

## Test

The winner, if any, is scored on test once with `count_error.py` (all clips primary, day only
secondary, per bin, with MAE and bias), next to the `finetune_e4` numbers. Nothing is tuned or
retrained afterwards. It replaces `finetune_e4` in the pipeline only if on test, all clips, sparse
plus moderate error is lower and dense is not more than 2.0 points worse; either way both results
are reported.

## Limits known in advance

* Zoom and dark are imitations. A gain on them need not carry over to real low altitude or night.
* Many checkpoints are compared on a small val set, so the winner's val gain is optimistic.
* A count has no precision or recall, so none is reported for Model A.
