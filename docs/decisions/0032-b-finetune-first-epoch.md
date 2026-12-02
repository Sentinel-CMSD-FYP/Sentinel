# 0032 Model B fine-tune: first epoch
Date: 2026-12-01   Owner: Ahmed
Context: sprint task a7, under the rule of decision 0010 (written before the run).

## Run
`sentinel_ml.localization.finetune --config ml/configs/finetune_b.yaml --epochs 1`, RTX 4000 Ada, GPU container, under `infra/pc/gpu-job.sh`: 5,400 frames from the 72 train clips, 675 steps, batch 8, **580 s**, peak 17,928 MB of GPU memory, mean train loss 3.27. A 20-step smoke run came first. Outputs (not in git): `data/outputs/b_retrain/`.

## Check after one epoch (every 5th val frame, 600 frames)
`eval/b_scale_val.py --every 5`. DroneCrowd val, 10 clips, point F1 at 10 px, each run at its best threshold from 0.10 to 0.40.

| picture | weights | threshold | precision | recall | F1 |
|---|---|---|---|---|---|
| shrunk to 60 % | released | 0.18 | 0.783 | 0.631 | 0.6987 |
| shrunk to 60 % | fine-tuned, 1 epoch | 0.20 | 0.794 | 0.699 | **0.7434** |
| normal | released | 0.20 | 0.856 | 0.871 | 0.8638 |
| normal | fine-tuned, 1 epoch | 0.20 | 0.870 | 0.869 | 0.8695 |

The released normal-val F1 (0.8638) agrees with the full-val figure of decision 0004 (0.8635, another GPU), a check that the script scores correctly.

## Decision
The small-scale F1 is higher than the released weights' (+0.045), so by the rule of 0010 the retrain **continues**. This is not the adoption decision, which uses all 3,000 val frames.

## Caveats
- Val is part of what the released weights were trained on (decision 0004); the shrunk frames are made by resizing, not filmed from higher up.
- One seed, one epoch. Test has not been touched. No claim about night or dark areas.
Open issues: the full-val comparison; more epochs within the 8 GPU-hour cap (about 10 minutes per epoch); Model E re-measured on val if the weights are adopted.

## Full validation (all 3,000 val frames): the success rule of 0010 is met
Same script, `--every 1`, run 2026-12-01.

| picture | weights | threshold | precision | recall | F1 |
|---|---|---|---|---|---|
| shrunk to 60 % | released | 0.18 | 0.782 | 0.631 | 0.6983 |
| shrunk to 60 % | fine-tuned | 0.20 | 0.794 | 0.699 | 0.7434 |
| normal | released | 0.22 | 0.877 | 0.850 | 0.8636 |
| normal | fine-tuned | 0.20 | 0.871 | 0.869 | 0.8698 |

- Shrunk-picture F1: **+0.045** (rule: at least +0.03). Normal F1: **+0.006** (rule: no more than 0.01 lower).
- **By the rule, the one-epoch weights qualify for adoption.** Nothing has been switched: the pipeline still loads the released checkpoint, and test has **not** been scored.
- Weights: `/srv/sentinel/checkpoints/b_finetune_e1.ckpt` on the GPU PC (330,554,741 bytes, md5 `176a223edf0273e1b611fea11580e450`); not in git.
- GPU time used so far: about 0.6 of the 8 hours.

Open, for a person to decide: train more epochs first (about 10 minutes each) or take these weights; then score test **once** with threshold 0.20, and re-measure Model E's count error and speed on val before reusing its settings.
