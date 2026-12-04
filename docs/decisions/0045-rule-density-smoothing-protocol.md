# 0045 Smoothing Model A's zone density over a few seconds before the rule: protocol

Date: 2026.12.04   Owner: Abdul Mahid   Status: fixed before any smoothed result is seen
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
