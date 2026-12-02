# 0034 Tier 2 proxy result, Model B epoch 5 and the A against B check
Date: 2026-12-02   Owner: Ahmar (with the protocol of 0027 section 9 and the rule of 0010)
Context: the proxy evaluation of 0027 section 9 and the B fine tune of 0032 had no result yet. This
record holds them. Every number below comes from `eval/risk_proxy.py`, `eval/b_scale_val.py` and
`eval/ab_disagreement.py`, the saved files are in `data/outputs/risk_proxy/` and
`data/outputs/b_epoch5/` (not in git). Test was scored once, with the frozen config.

## 1. Model B epoch 5 against the released weights (val only, all 3000 frames, point F1 at 10 px)

| picture | weights | threshold | precision | recall | F1 |
|---|---|---|---|---|---|
| normal | released | 0.22 | 0.877 | 0.850 | 0.8636 |
| normal | epoch 1 | 0.20 | 0.871 | 0.869 | 0.8698 |
| normal | epoch 5 | 0.20 | 0.878 | 0.865 | **0.8715** |
| shrunk to 60 % | released | 0.18 | 0.782 | 0.631 | 0.6983 |
| shrunk to 60 % | epoch 1 | 0.20 | 0.794 | 0.699 | 0.7435 |
| shrunk to 60 % | epoch 5 | 0.20 | 0.812 | 0.724 | **0.7652** |

The released and epoch 1 rows equal decision 0032 to four digits, which checks the script. Rule of
0010: shrunk F1 at least +0.03 (epoch 5: **+0.067**), normal F1 not more than 0.01 lower (epoch 5:
**+0.008**). Epoch 5 qualifies and is better than epoch 1 on both pictures. Weights:
`/srv/sentinel/checkpoints/b_finetune_e5.ckpt`, not in git. **The pipeline default stays the
released checkpoint** (`ml/configs/infer_b.yaml`): the weights are not in the repository, so a clean
clone would break. Switching is a deployment step: put the file on the machine and set
`checkpoint` for the run. Caveat as in 0032: val is part of what the released weights were trained
on, one seed, test points F1 not scored here.

## 2. The proxy evaluation (0027 section 9), a PROXY

Definition as in 0027 section 9: zone 9 x 16 of a 1920 x 1080 frame, 45.6 m2 per zone at the assumed
camera (60 m, 84 degrees, labelled assumed), window 3 ticks, persistence 1, 9 of the 12 ticks of a
clip scored (coverage 0.75), 95 % bootstrap over clips (1000 resamples, seed 0).

**Proxy level c_p = 0.15 people per m2** (about 7 people in a zone), the 95th percentile of the
annotated val zone ticks, rounded to 0.05. At the real critical value of 5 per m2 there is **no
positive zone** in val or test and the pipeline predicts none, so no real critical figure exists.

Val (10 clips, 12 960 scored zone ticks, 596 positive), zone tick F1 with precision and recall:

| count source | B weights | precision | recall | F1 | 95 % CI |
|---|---|---|---|---|---|
| A only | none | 0.844 | 0.715 | 0.774 | 0.716 to 0.809 |
| B only | released | 0.841 | 0.862 | 0.852 | 0.779 to 0.895 |
| B only | epoch 1 | 0.838 | 0.866 | 0.851 | 0.784 to 0.888 |
| B only | epoch 5 | 0.861 | 0.871 | **0.866** | 0.814 to 0.902 |
| A or B rule (0023) | released | 0.828 | 0.815 | 0.822 | 0.775 to 0.861 |
| A or B rule (0023) | epoch 1 | 0.825 | 0.817 | 0.821 | 0.778 to 0.858 |
| A or B rule (0023) | epoch 5 | 0.848 | 0.826 | 0.837 | 0.802 to 0.876 |

Sensitivity (best config, val): c_p x 0.5 = 0.10 (1018 positives) F1 0.890; c_p x 1.5 = 0.20 (274
positives) F1 0.797. Frozen on val (`frozen.json`): level 0.15, **B only counts, epoch 5 weights**
(the fine tuned B is adopted because its val F1 is higher than the released one, as 0027 requires).

**Test, scored once with that config (30 clips, 38 880 scored zone ticks, 1583 positive):
precision 0.856, recall 0.754, F1 0.801, 95 % CI 0.737 to 0.850.** It is lower than val (0.866); the drop is in
recall (0.871 on val, 0.754 on test), precision is similar (0.861 and 0.856). The cause was not
analysed.

What the proxy says and does not say: with counts from B, a density flag at 0.15 per m2 matches the
annotated flag with F1 0.80 on unseen clips. It says nothing about early warning, lead time or real
crushes, and nothing about the shipped critical value of 5 per m2, which these clips never reach.

**Consequence for the site.** The live engine counts with A alone (`a_only`, 0033) because B costs
another model per stream. On the proxy A alone is clearly worse (val F1 0.774 against 0.852 to
0.866). The offline rule (A above 200 people, else B) is in between (0.822 to 0.837) because A
overcounts the zones of the dense frames. Putting B into the live chain is the largest accuracy gain
on offer; whether the GPU time allows it with 4 streams is not measured yet.

## 3. The check "A sees people where B sees almost none" (decision 0022)

`eval/ab_disagreement.py` on val (released B, the epoch 5 rows are the same in kind), where A reports
at least a_min people in a zone and B at most a share of that:

| A at least | B at most | zone ticks | annotated, mean | A, mean | B, mean | error A | error B |
|---|---|---|---|---|---|---|---|
| 3 | 0.10 of A | 34 | 0.4 | 4.4 | 0.0 | 3.96 | 0.41 |
| 3 | 0.25 of A | 49 | 0.7 | 4.5 | 0.3 | 3.75 | 0.51 |
| 5 | 0.25 of A | 14 | 0.7 | 5.5 | 0.4 | 4.80 | 0.57 |
| 8 | 0.50 of A | 13 | 6.7 | 12.4 | 5.5 | 5.71 | 1.38 |

(error = mean absolute error against the annotated heads in that zone.) Over all zone ticks the
mean absolute error is 0.430 for A and 0.228 for B (0.210 for epoch 5). **Where the two disagree the
annotation sides with B every time: A reports people that are not there.** The check as written in
0022 (distrust B and take A) would therefore make the counts worse. **Decision: the check is not
implemented and `b_reliable` is not added.** Open: the opposite check (distrust A where B sees few)
would help on this data but has no source and is a model change, so it is left alone. In 103 of
the 120 val ticks the frame total of A is at most 200, so B's counts are used already.
Limit: DroneCrowd only, day and night, one camera height. A scene where B fails (night, small
people) may show the reverse, which this data cannot tell.

## 4. Not done
* No simulation data (part A of 0027), no lead time, no false alarm rate: 12 tick clips cannot flag
  with the shipped rule (0023). Ahmed and Mahid have not signed section 10 of 0027.
* Test points F1 of epoch 5 is not scored.
* The 0027 section 9 mention of UMN and Crowd 11 is untouched (0028).
