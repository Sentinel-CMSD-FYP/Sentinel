# 0040 Model A fine tuned on JHU-CROWD++ mixed with DroneCrowd (`jhu_e5`): tried, then reverted to `finetune_e4`

Date: 2026.12.04   Owner: Abdul Mahid   Status: reverted the same day (see the last section)

## Why

The four real videos are dense, high angle scenes, unlike DroneCrowd (drone clips at low density).
Counts on them could not be scored: no truth exists, and hand labelling a crop means several
hundred heads. JHU-CROWD++ (4,372 dense, unconstrained images, 1.51 million head points, public
labels for train, val and test) gives real ground truth on dense crowds. Licence: academic and non
commercial use, no redistribution of images or derived data, so the data stays in `data/jhu_crowd`
(gitignored) and only the weights file is shared inside the team.

## Protocol (fixed before the run)

* Start from the previous Model A (`finetune_e4`, md5 725694ba). Train on JHU train (2,272 images) plus
  half of the DroneCrowd train subset (2,160 frames), 6 epochs, the settings of `density_train.yaml`.
  Images are resized so the short side is at least 512 and the long side at most 2048.
* Select the epoch on JHU val MAE, only among epochs whose DroneCrowd val mean relative error is at
  most 2.0 points above the start model (13.82 percent, limit 15.82).
* Score JHU test (1,600 images) and DroneCrowd test (30 clips, 9,000 frames) once, on the frozen
  checkpoint. Scripts: `eval/density_dmcount/finetune_jhu.py`, `score_jhu.py`.

## Validation

| epoch | JHU val MAE | JHU val rel | DroneCrowd val rel | guard |
|---|---|---|---|---|
| start | 167.1 | 49.2% | 13.8% | |
| 1 | 68.9 | 36.8% | 26.3% | fail |
| 2 | 63.9 | 24.7% | 14.5% | ok |
| 3 | 64.6 | 35.2% | 14.9% | ok |
| 4 | 63.3 | 28.0% | 12.6% | ok |
| 5 | 63.3 | 24.4% | 14.0% | ok, selected |
| 6 | 76.1 | 42.1% | 15.9% | fail |

Epoch to epoch swings are large, so epoch 5 over 4 is a small lead.

## Test, scored once

JHU-CROWD++ test, 1,600 images (MAE, mean relative error, bias):

| bucket (people per image) | images | before | after |
|---|---|---|---|
| all | 1600 | 195.1, 62.1%, -58.0% | 77.4, 47.5%, -16.0% |
| sparse under 100 | 734 | 22.1, 79.7%, -33.4% | 11.3, 82.4%, +8.1% |
| moderate 100 to 200 | 316 | 56.8, 38.8%, -34.6% | 25.9, 17.8%, +2.9% |
| dense 200 to 1000 | 438 | 214.1, 48.5%, -49.2% | 71.7, 16.3%, -8.6% |
| very dense over 1000 | 112 | 1645.1, 65.7%, -71.7% | 678.5, 25.2%, -27.9% |

Sparse relative error does not fall because small counts inflate percentages; its MAE halves.

DroneCrowd test, 30 clips (mean error, MAE), against decision 0007:

| bucket | before | after |
|---|---|---|
| sparse | 25.1%, 17.3 | 23.7%, 16.4 |
| moderate | 28.0%, 39.9 | 24.1%, 34.6 |
| dense | 8.0%, 18.6 | 9.3%, 22.0 |
| day only sparse | 10.2% | 10.0% |
| day only moderate | 24.6% | 20.5% |

Dense on DroneCrowd is 1.3 points worse, inside the 2 point guard and far under the 25 percent target.

## Real footage check (no truth, density layer from `run_models`, mean people per sampled frame)

real01 2521 to 2921 (+16%), real02 1442 to 1549 (+7%), real03 1082 to 1083, real04 796 to 821 (+3%).
The counts move little and nothing collapses; real accuracy on these videos is still unmeasured.

## Consequences

* `ml/configs/density_dmcount.yaml` now points to `data/weights/dmcount/jhu_e5.pth` (md5 ab94a536...).
  The old path stays in a comment for rollback. Tests updated (config name, md5 prefix).
* Weights are not in git: copy `jhu_e5.pth` from the lab PC next to `finetune_e4.pth`.
* The density layers of real01 to real04 under `data/samples` were rerun with the new weights.
* Still open: night clips, the sparse relative error, and accuracy on the four real videos.

## Real footage crop check and revert (2026.12.04, later the same day)

Status: **reverted**. The check above ("real accuracy still unmeasured") was wrong: the 32 real
footage crops already have rough counts (`eval/labels/real_footage/counts_claude.json`, decision
0035 section 7), and the product's density layer takes the per zone maximum of Model A and the
public QNRF model at half size (decision 0035 section 8). `eval/density_wide.py` (new option
`--base-weights`) scored both base models on the development crops (real01, real02) and the
DroneCrowd val guard, the same way the layer computes it:

| base model | combination | dev crops MAE (bias, mean relative error) | DroneCrowd val MAE (relative) |
|---|---|---|---|
| finetune_e4 | alone | 214.1 (-178.0, 47.2%) | 15.4 (13.8%) |
| finetune_e4 | max with QNRF x0.5 (shipped before) | **76.3** (-24.6, 22.9%) | **15.4** (14.5%) |
| jhu_e5 | alone | 143.8 (+28.7, 31.2%) | 19.9 (14.0%) |
| jhu_e5 | max with QNRF x0.5 | 140.4 (+68.9, 28.9%) | 19.7 (14.5%) |

`jhu_e5` alone is better than `finetune_e4` alone on the crops, but the shipped combination with
`finetune_e4` is far better (MAE 76.3 against 140.4; `jhu_e5` overcounts real01) and its DroneCrowd
val MAE is lower. So `ml/configs/density_dmcount.yaml` points to `finetune_e4.pth` again, tests and
`check_all.sh` are restored, and the layers of real01 to real04 are rebuilt with it. The held out
clips were not scored with `jhu_e5` (no frozen config of it was chosen). The JHU-CROWD++ test
numbers above stay as a record of `jhu_e5`; they are not the product's numbers.
Lesson: a change to Model A is judged on the real footage crops and the combination the layer uses,
not on a public benchmark alone.
