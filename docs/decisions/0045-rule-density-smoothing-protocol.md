# 0045 Smoothing Model A's zone density over a few seconds before the rule: protocol

Date: 2026.12.04   Owner: Abdul Mahid   Status: protocol fixed before any smoothed result was seen; result added below the same day, adopted
Context: 0042 showed that Model A's counting error costs the shipped rule a fifth to a half of its
ranking quality on CroHD (average precision 0.234 with A against 0.298 with the true heads). Part of
that error is noise from one sample to the next. A trailing mean over the last few ticks removes
some noise at the cost of a short delay. Ahmar's guide of 2026.12.04 rules out simulation, so this
is measured on real counted video only.

## 1. Change under test

* `RuleConfig.smooth_ticks` (default 1, today's behaviour): the rule's density input becomes the
  mean of the zone's valid density values over the latest `smooth_ticks` ticks (trailing, so it
  works live). Validity is today's. Only the rule changes; G and F keep their inputs.
* Candidates: 1, 2, 3 and 5 ticks (1 tick = 1 s).

## 2. Data and truth

* CroHD HT21-01 to 04, clips and layers of 0041 (Model A `finetune_e4` with the QNRF maximum, ground
  scale measured from people), run through the product's own `FeatureEngine` with `risk.yaml`.
* Truth per zone and tick: the annotated heads averaged over the 25 frames up to the tick, turned
  into a density by the same `zones.density` call as A's counts (same areas, same pooling).
* Compared on the same zone ticks for every candidate: valid zones from the fifth tick on.

## 3. Choice on validation (HT21-01, 02, 03), then one test (HT21-04)

* Primary: mean absolute density error on zone ticks whose true density is at least 2 per m2 (the
  range that matters for risk). The lowest wins; a candidate within 2 percent of a smaller one loses
  to the smaller one (less delay).
* Guard on validation: the rule's zone tick average precision at 4 per m2 (HT21-03 has events
  there) may not drop by more than 10 percent against 1 tick.
* Reported for every candidate, never used for the choice: error on all zone ticks, bias, average
  precision at 5 and 4 per m2, events, recall, precision, F1 and lead time of the shipped rule
  (threshold 1.0, 3 ticks).
* HT21-04 is scored once with the chosen value and with 1 tick.

## 4. Adoption

`risk_score.yaml` gets the chosen value only if, on HT21-04, the dense zone error is lower than with
1 tick and the rule's average precision at 5 per m2 is not lower. Otherwise 1 stays and the result
is recorded.

## 5. Limits

* Four elevated CCTV scenes, not drone footage; few danger events (HT21-04 only at 5 per m2).
* The truth is itself a 1 s mean; smoothing helps only the noise part of A's error, not its bias.

## 6. Result (added after the run, protocol unchanged)

Script `eval/density_smoothing.py` (CPU, under a minute). Result file
`data/outputs/density_smoothing/result.json` (not in git).

Validation, HT21-01 to 03 (4,677 dense zone ticks):

| ticks | dense zone error (per m2) | error, all zones | rule average precision at 4 per m2 |
|---|---|---|---|
| 1 (today) | 0.434 | 0.255 | 0.078 |
| 2 | **0.417** | 0.235 | 0.077 (guard met) |
| 3 | 0.427 | 0.242 | 0.073 |
| 5 | 0.462 | 0.270 | 0.070 |

Chosen: 2 ticks. Test, HT21-04, scored once (3,386 dense zone ticks):

| measure | 1 tick | 2 ticks |
|---|---|---|
| dense zone error (per m2) | 0.522 | **0.461** (12 percent lower) |
| rule average precision, 5 per m2 | 0.210 | **0.227** |
| rule average precision, 4 per m2 | 0.222 | **0.239** |
| shipped rule at 5 per m2: recall, precision, event F1 | 0.50, 0.62, 0.552 | **0.58**, 0.62, **0.599** |
| shipped rule at 5 per m2: median lead time | 7 s | 4 s |
| shipped rule at 4 per m2: recall, precision, event F1 | 0.27, 0.25, 0.261 | **0.42**, 0.25, **0.315** |

Adopted: `risk_score.yaml` `smooth_ticks: 2`. Cost: no compute to speak of; the density the rule
sees lags by half a second on average. One more event of 12 is found at 5 per m2 with the same
alert precision; the median lead time falls from 7 to 4 s because the events newly found are caught
later. Longer windows lag too much (5 ticks is worse than none). Note the numbers here are in the
product's own zones (pooling below 9 m2), so they differ from 0042, which used larger areas.
