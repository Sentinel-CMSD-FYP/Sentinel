# 0010 Model B retrain: scoping note
Date: 2026-12-01   Owner: Ahmed
**Written before any training run.** Number 0010 was reserved for this note in decision 0009.
Context: sprint task a7. Tracking and counting are limited by B's detections (decision 0009: oracle IDF1 0.454). B finds few people on some clips (decisions 0011, 0013). The released weights were never trained by us.

## What is tried
Fine-tune the released DOT + Pixel Distill checkpoint (`dot_pd_dronecrowd_51.00.ckpt`, repo commit a6d3664) on the team's **72 train clips** (every 4th frame, as the repo does: 5,400 frames), with the repo's augmentation **plus scale augmentation**: with probability 0.5 the picture is shrunk to 50 to 100 % and padded, so heads get smaller (as from higher up). The repo's own random crop only enlarges them. Learning rate 3e-5 (a tenth of the repo's), one cosine decay over the run, seed 42. Script: `sentinel_ml.localization.finetune`.

## Budget (cap)
At most **8 GPU hours** on the RTX 4000 Ada in total, training and evaluation together, in announced jobs under `infra/pc/gpu-job.sh`. First a single timed epoch. Nothing beyond it without the check below.

## How it is judged (validation only)
Both the released and the new weights, same code, each with its best score threshold chosen on the same data (0.10 to 0.40 in steps of 0.02), point F1 at 10 px:
1. **Normal val:** the 10 val clips as they are.
2. **Small-scale val:** the same frames shrunk to 60 % and padded, ground truth moved with them.

**Success (adopt):** small-scale val F1 at least **0.03 higher** than the released weights, and normal val F1 at most **0.01 lower**.
**Continue after the first epoch:** only if its small-scale val F1 is higher than the released weights'. Otherwise stop and record it.
If adopted, test is scored **once** at the end with the val-chosen threshold, and Model E is re-measured on val before any of its settings are reused.

## Known weaknesses of this judgement (stated before running)
- The released weights were trained on the official train clips, **which include our 10 val clips** (decision 0004). Their normal-val F1 is optimistic, so the "at most 0.01 lower" condition is harder to meet than on unseen data. The new weights start from those weights, so they have indirectly seen val too.
- Small-scale val is made by resizing; it is not footage from a higher altitude.
- It says nothing about night or dark areas.

## Amendment, made before any validation number of this run existed (2026-12-01)
The check **after the first epoch** (continue or stop) uses every 5th val frame (600 frames), to fit the shared GPU's time; neighbouring frames of 25 fps video are near duplicates. The adoption decision still uses all 3,000 val frames.

Alternatives & why not: training from scratch (far beyond the cap); judging on test clips where B is known to fail (tuning on test).
Open issues: whether the team accepts these limits; clean validation would need B trained without the val clips.

## Second run: more epochs (written before it started, 2026-12-01)
One run of **5 epochs** from the released weights, same config and seed (the learning-rate decay spans the 5 epochs, so it does not resume the 1-epoch run). Expected about 50 minutes of training and 20 to 30 of validation; about 0.6 of the 8 GPU hours were used before it.
Both fine-tuned weights are compared with the released ones on all 3,000 val frames. **Chosen:** among those with normal-val F1 at most 0.01 below the released weights and small-scale F1 at least 0.03 above them, the one with the higher small-scale F1; within 0.005 of each other, the 1-epoch weights (less training). Test is scored only after this choice, once.
