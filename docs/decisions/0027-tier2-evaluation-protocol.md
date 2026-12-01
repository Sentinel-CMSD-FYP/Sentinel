# 0027 Tier 2 evaluation protocol and targets
Date: 2026-12-01   Owner: Ahmed
**Status: PROPOSED. Written before any risk model was trained or scored. It becomes final when all
three sign section 10. Nothing in this record is a measured result.**
Context: sprint task a4. The proposal (section 1.9) requires Tier 2 targets to be fixed before the
models are trained. The label (sections 2 and 3) is shared with the simulation scenario spec (m2),
which is not written yet; m2 must use these definitions or change them here first.
Numbering: 0024 to 0026 are used on `ahmar-tier1-and-tier2`, so this record is 0027.

## 1. What is predicted
One **zone-tick**: a zone of the 9 x 16 grid at one risk tick (decision 0022, 1 per 25 frames).
The question is early warning: *will this zone become critical soon?* A score at tick `t` may use
only data that exists at `t`.

## 2. Ground truth (simulation only)
- Truth comes from the **true simulator state** (agent positions), never from model outputs or from
  the noisy layers.
- True density of a zone = agents inside the zone / zone ground area (m2).
- A zone is **critical** at a tick when its true density is at least `critical_density` = **5
  people/m2** (decision 0023; Helbing and Mukerji 2012, arXiv 1206.5856).
- An **event** starts at the first tick of a run of at least `sustain` = **3 ticks** in which the
  zone stays critical. Two runs in the same zone separated by fewer than 3 non-critical ticks are
  one event.
- Zone-tick label: positive when an event starts in that zone at a tick in `(t, t + H]`, with
  horizon `H` = **10 ticks** (10 s at 25 fps).
- Zone-ticks inside an event are **not early warning**. They are left out of the zone-tick metrics
  and reported separately as "critical zones flagged".
- Zone-ticks fewer than `H` ticks before the end of a run have unknown labels and are left out.
- Sensitivity, reported next to the headline and never used to choose a model: the same metrics
  with critical density 4 and 7 people/m2.

## 3. Alerts, hits and false alarms
- An **alert** is a run of consecutive flagged ticks in one zone (the flag already includes the
  persistence rule).
- An event is **detected** when its zone is flagged at some tick in `[onset - H, onset)`.
- **Lead time** = onset minus the first flagged tick in that range, in seconds.
- An alert is **true** when an event starts in its zone within `H` ticks after the alert begins,
  or any tick of the alert lies in `[onset - H, onset)`.
- An alert that begins while its zone is already critical is **late**: neither true nor false,
  counted separately.
- Every other alert is **false**.
- Matching is per zone. An alert in a neighbouring zone does not count. A second table may report
  a 1-zone tolerance; the headline stays strict.
- An event whose zone was never scored in the warning range counts as **missed** (an unscored zone
  is never counted as safe or as correct), and is also counted in "events without coverage".

- Clarified while writing `eval/risk_metrics.py` (2026-12-01, before any risk result): an alert
  that begins fewer than `H` ticks before the end of a run, with no event found, is **unresolved**
  (neither true nor false, counted separately). Runs of at least `sustain` critical ticks merge
  into one event when fewer than 3 non-critical ticks lie between them.

## 4. Metrics
| metric | definition |
|---|---|
| Event recall | detected events / all events with at least `H` ticks of run before onset |
| Alert precision | true alerts / (true + false alerts) |
| Event F1 | harmonic mean of the two above |
| Median lead time | over detected events, seconds |
| False alarms per stream hour | false alerts / hours of scored video |
| Coverage | scored zone-ticks / all zone-ticks; events without coverage |
| AUPRC (zone-tick) | average precision of `risk` against the zone-tick label, scored non-critical zone-ticks only |
| Density forecast MAE | people/m2, predicted against true zone density at `t + H`, for anything that forecasts (Model F, linear extrapolation) |

Undefined ratios (no events, no alerts) are reported as "n/a", never as 0 or 1.
Uncertainty: 95 % intervals by bootstrap over **simulation runs** (not zone-ticks, which are not
independent), 1000 resamples, seed 0.

## 5. Baselines (each tuned on validation in the same way as the models)
| id | risk score |
|---|---|
| B0 | never alerts |
| B1 density | `min(1, density / critical)` at `t` |
| B2 extrapolation | `min(1, max(0, density + trend * H) / critical)` |
| B3 density and convergence | B1 plus a weighted convergence term; weight and scale chosen on validation |

The rule shipped today (decision 0023: B1, threshold 1.0, 3 ticks) is also reported unchanged.

## 6. Splits
- Split by **scenario family and seed**, never by time inside a run. All noisy copies of a run stay
  in the same split as the clean run.
- Target shares: 60 % train, 20 % validation, 20 % test, of runs, in every scenario family.
- One extra **held-out layout** (a geometry never used in train or validation) is scored with the
  test set and reported separately.
- The test manifest (run ids, generator commit, file hashes) is committed when the runs are made.
  Test is scored **once**, with frozen features, weights, threshold and persistence.
- Headline numbers use the **noisy** layers (noise matched to measured Tier 1 errors). Clean-layer
  numbers are shown beside them.
- Each validation and test split needs at least 30 events, otherwise recall is reported with its
  counts and no target is judged.

## 7. Choosing the operating point (validation only)
For each method: among thresholds and persistence `K` in {1, 3, 5} whose false-alarm rate meets the
target, take the highest event recall; break ties by precision, then by longer median lead time. If
none meets the target, take the highest event F1 and record the target as missed. The window `W` in
{5, 10, 20} is chosen the same way.

## 8. Targets (proposed; headline: noisy simulation test set)
| metric | target |
|---|---|
| Event recall | >= 0.80 |
| Alert precision | >= 0.60 |
| Median lead time | >= 5 s |
| False alarms per stream hour | <= 6 |
| Model G against baselines | higher event F1 than the best baseline on validation, with recall no lower |
| Model F + G against G alone | higher validation event F1; otherwise reported as "F does not earn its place" with the ablation table |
| Density forecast MAE (F) | lower than B2's on validation |

These numbers are engineering choices, not values from literature: recall is set above precision
because a missed warning costs more than a false one, and half the horizon is asked as lead time so
that a coordinator has some seconds to look. A missed target is written down as a gap. Targets are
not changed after validation numbers exist.

## 9. Real footage (no ground-truth risk labels)
**DroneCrowd test clips (30), false-alarm check.** No crowd-risk labels exist, so only alerts are
counted. Each is listed with its zone and watched; none is called false without looking.
**Known limit, found before running:** a clip has 300 frames, so 12 ticks (frames 5, 30, ... 280).
The density trend needs 2 ticks, so the first full window ends at tick `W + 1`. Checked on a
synthetic, fully critical 300-frame clip (`RiskModule`, 2026-12-01):

| `W` | `K` | scored ticks | flagged ticks |
|---|---|---|---|
| 10 | 1 | 2 | 2 |
| 10 | 3 (shipped, 0023) | 2 | **0: a flag is impossible** |
| 5 | 1 | 7 | 7 |
| 5 | 3 | 7 | 5 |

So with the shipped settings "no alarms on the 30 clips" would be true by construction and must not
be reported as a result. The check is run with the settings chosen on validation, only if they can
flag on 300 frames; the scored time is reported beside the count. With any settings it covers a few
seconds per clip and is very weak. Longer real footage is needed for a real false-alarm rate.

**UMN and Crowd-11.** Ground-level cameras, so density, metre units and drone zones do not carry
over. Only flow features in pixel units apply, with their own scorer and clip-level labels; results
are reported as a separate domain-transfer experiment and never mixed with the simulation targets.
Its protocol is added here after availability and licence are confirmed (a5), before any scoring.

## 10. Sign-off
| name | agrees (date) | changes wanted |
|---|---|---|
| Ahmed | | |
| Mahid | | |
| Ahmar | | |

Alternatives & why not: zone-tick F1 as the headline (long events dominate it and it rewards late
warnings); counting current-density detections as hits (that restates the label); splitting by
time (neighbouring ticks of one run leak between splits).
Open issues: critical density in simulation may need a different value if the scenarios never or
always reach 5 /m2 (decide in m2, before training, and edit here); a flag means "decision support",
and no result here is evidence about real crushes.
