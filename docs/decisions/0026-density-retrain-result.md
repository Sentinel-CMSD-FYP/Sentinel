# 0026 Model A retraining result: `finetune_e4` stays

Date: 2026.12.01   Owner: Ahmar   Status: final for protocol 0024

## Result

All three candidates of decision 0024 trained for 6 epochs on this PC. **No checkpoint passed the
guard** (no plain val bin more than 2.0 points worse than `finetune_e4`), so there is no winner.
`finetune_e4` stays in the pipeline and **test was not scored**. The test figures of decision 0007
remain the current ones.

## Val figures

Mean absolute relative count error in percent, 300 frames. S as defined in 0024, lower is better.

| model | plain sparse | plain moderate | plain dense | zoom sparse | zoom moderate | zoom dense | dark sparse | dark moderate | dark dense | S |
|---|---|---|---|---|---|---|---|---|---|---|
| `finetune_e4` | 24.9 | 9.7 | 7.7 | 18.0 | 8.3 | 4.0 | 67.9 | 56.6 | 62.0 | 30.91 |
| best scale (epoch 2) | 29.5 | 8.3 | 6.9 | 18.2 | 6.1 | 4.0 | 58.6 | 51.9 | 59.1 | 28.78 |
| best light (epoch 6) | 17.7 | 9.3 | 11.1 | 17.3 | 11.5 | 5.3 | 25.1 | 20.8 | 22.1 | 16.93 |
| best both (epoch 4) | 29.1 | 10.0 | 6.8 | 21.6 | 18.8 | 7.6 | 36.3 | 25.6 | 26.4 | 23.57 |

"Best" is the lowest S of that candidate. The full table is written by `stress_val.py` to
`runs/density_aug/selection` (not tracked).

## Reading

* The closest checkpoint is light epoch 6: S falls by 14.0 and plain sparse and moderate improve,
  but plain dense goes from 7.7 to 11.1, which is 1.4 points past the guard. The rule was fixed
  before the runs, so it is rejected.
* `finetune_e4` is weak on the darkened frames (57 to 68 percent error). Low light augmentation
  lowers this a great deal on the imitation. Whether that carries over to real night is not known.
* Scale augmentation gave little: S 28.78 at best, and a worse plain sparse bin.
* Plain errors swing widely between neighbouring epochs (light sparse 17.0 to 36.9), so one
  checkpoint's small val lead says little. Any later attempt should first make training steadier,
  for example with a lower learning rate or averaged weights, under a new protocol fixed before
  its runs.
* A count has no precision or recall, so none is reported.
