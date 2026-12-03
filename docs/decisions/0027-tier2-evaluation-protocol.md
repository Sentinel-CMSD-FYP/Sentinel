# 0027 Tier 2 evaluation protocol and targets
Date: 2026-12-01   Owner: Ahmed
**Status: REVISED 2026-12-04 (section 12), PROPOSED for the three signatures. Written before any risk model was trained or scored. It becomes final when all
three sign section 10. Nothing in this record is a measured result.**
Context: sprint task a4. The proposal (section 1.9) requires Tier 2 targets to be fixed before the
models are trained. The label (sections 2 and 3) is shared with the simulation scenario spec (m2),
which is not written yet; m2 must use these definitions or change them here first.
Numbering: 0024 to 0026 are used on `ahmar-tier1-and-tier2`, so this record is 0027.
Result of section 9 (proxy, val and test): decision 0034.

## Revision of 2026-12-02 (Ahmar), proposed for the three signatures
Made before any risk result, after checking the protocol against what exists. The definitions of
sections 1 to 4 and 7 are unchanged. What changed and why:
1. **Section 9 is now a runnable proxy evaluation.** Measured on the annotations only (assumed
   camera 60 m, 84 degrees, 9 x 16 zones of 45.6 m2, ticks 5, 30, ..., 280): the densest zone of
   DroneCrowd reaches **0.57 people/m2 on val and 0.77 on test**, against a critical value of 5.
   No real clip has a critical zone, and a 300 frame clip has only 12 ticks, so early warning
   (horizon 10 ticks) cannot be scored on it. The old section 9 only counted alarms, which is
   empty by construction. The new one measures how counting errors spoil a threshold flag.
2. **A latency target for risk** (section 8). The first version had none; the site engine drops
   a sample older than 2 s, so a risk layer that waits for slow models is worse than none.
3. **What is optional is marked** (sections 3, 5, 6, 8) so that nothing is built that the result
   does not need: baseline B3, the held out layout, the 1 zone tolerance table and the F plus G
   ablation are done only if time is left, and only before test is scored.
4. **Section 11: feasibility and order.** Part A (simulation) cannot run until the scenario spec
   m2 exists and `simulation/` holds runs. The shipped product is the cited rule; no trained
   model G or F is claimed unless Part A produced it.
Targets (section 8) keep their numbers: they are fixed before results, and are not changed after
validation numbers exist.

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
- Matching is per zone. An alert in a neighbouring zone does not count. OPTIONAL: a second table may report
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
| B3 density and convergence (OPTIONAL) | B1 plus a weighted convergence term; weight and scale chosen on validation |

The rule shipped today (decision 0023: B1, threshold 1.0, 3 ticks) is also reported unchanged.

## 6. Splits
- Split by **scenario family and seed**, never by time inside a run. All noisy copies of a run stay
  in the same split as the clean run.
- Target shares: 60 % train, 20 % validation, 20 % test, of runs, in every scenario family.
- OPTIONAL: one extra **held-out layout** (a geometry never used in train or validation) is scored with the
  test set and reported separately.
- The test manifest (run ids, generator commit, file hashes) is committed when the runs are made.
  Test is scored **once**, with frozen features, weights, threshold and persistence.
- Headline numbers use the **noisy** layers (noise matched to measured Tier 1 errors). Clean-layer
  numbers are shown beside them.
- Each validation and test split needs at least 30 events, otherwise recall is reported with its
  counts and no target is judged.

## 7. Choosing the operating point (validation only)
Persistence costs warning time: a flag after `K` ticks arrives `K - 1` seconds later, and the
tick offset adds 0.2 s. Lead time is therefore reported for K = 1, 3 and 5 side by side, and K
is kept at 3 only if it removes enough false alarms to be worth the 2 s.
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
| Risk delay, live | median and p95 of the seconds from a tick's last input sample to the risk sample, at 4 streams: p95 at most 1.0 s (`wait_s` is 1 s). With risk running, every layer stays under 3 s end to end (decision 0019) |
Model G and F rows are required (section 12.1). If a model fails its row, the result is reported as a gap
and the rule stays the product; the baselines B0 to B2 are the comparison.

These numbers are engineering choices, not values from literature: recall is set above precision
because a missed warning costs more than a false one, and half the horizon is asked as lead time so
that a coordinator has some seconds to look. A missed target is written down as a gap. Targets are
not changed after validation numbers exist.

## 9. Real footage: the proxy evaluation on DroneCrowd (runs now)
No crowd risk labels exist, and annotated density never gets near 5 per m2 (section Revision, 1),
so the question asked here is a narrower one: **how much do the pipeline's counting errors spoil
a density threshold flag?** It is a **proxy**, called one in every report. It says nothing about
early warning, lead time, real crushes or the quality of a risk model.

Definition (frozen on val, scored once on test):
* **Truth** per zone and tick: the annotated heads in the zone divided by the zone area (assumed
  camera, labelled "assumed"). Positive when at least the proxy level `c_p`.
* **Proxy level `c_p`**: the density that 5 % of annotated val zone ticks reach, rounded to 0.05
  people/m2, fixed from val annotations only and then never changed. The real critical value
  (5 per m2) is also reported, as "no positive zone exists". Sensitivity: 0.5 and 1.5 times `c_p`.
* **Prediction**: the pipeline's own count in the zone (A where its frame total is above 200,
  else B's points, the rule of decision 0023) divided by the same area, positive at `c_p`. Only
  scored zones count. The window is shortened to **W_p = 3 ticks** (a 10 tick window leaves no
  scored tick in 12) and persistence to 1, so nine ticks per clip are scored.
* **Metrics**: zone tick precision, recall and F1, scored zone ticks and coverage, 95 % bootstrap
  over clips (1000 resamples, seed 0). Val has 10 clips, test 30.
* **Input ablation** (this is what makes the proxy useful): the same score with A's counts only,
  B's counts only (released weights, and the fine tuned weights of 0032), and the A or B rule.
  The count source is chosen on val by F1. The fine tuned B is adopted only if its val F1 is
  higher than the released one, and its test score is then read once, at the frozen `c_p`.

Alarms on real footage: the 30 test clips are also run with the shipped rule (critical 5, K = 3,
W = 10). With 12 ticks a flag is impossible by construction (a 10 tick window with K = 3 leaves
no tick that can flag), so "no alarms" is **not** reported as a result; the scored time is
reported beside the count. Longer real footage is needed for a real false alarm rate.

**UMN and Crowd-11.** Ground level cameras, so density, metre units and drone zones do not carry
over. Only flow features in pixel units apply, with their own scorer and clip level labels;
results are reported as a separate domain transfer experiment and never mixed with the
simulation targets. Its protocol is added here after availability and licence are confirmed
(a5), before any scoring.

## 10. Sign-off
| name | agrees (date) | changes wanted |
|---|---|---|
| Ahmed | I agree to this record including section 12, 4th December, 2026 | No changes wanted |
| Mahid | Agrees to this record including section 12, 4th December, 2026.  | None reported |
| Ahmar | I agreed on 2nd December, 2026 (sections 1 to 11). Agrees to section 12, 4th December, 2026.  | None reported |

Alternatives & why not: zone-tick F1 as the headline (long events dominate it and it rewards late
warnings); counting current-density detections as hits (that restates the label); splitting by
time (neighbouring ticks of one run leak between splits).
Open issues: critical density in simulation may need a different value if the scenarios never or
always reach 5 /m2 (decide in m2, before training, and edit here); a flag means "decision support",
and no result here is evidence about real crushes.

## 11. Feasibility and order of work (added 2026-12-02)
* **Part B, the proxy (section 9)**: needs only DroneCrowd annotations, the saved layers and the
  pipeline. It is the only risk figure that can exist by the deadline. Order: write the harness on
  top of the shipped count rule, choose `c_p` and the count source on val, score test once.
* **Part A, simulation (sections 2 to 8): REQUIRED for Tier 2 (section 12).** Order in section 12.
* **Not built unless time is left, and only before test**: B3, the held out layout, the 1 zone
  tolerance table, F plus G. Trained models G and F are not a deadline item: the product is the
  cited rule, and the report says "decision support, not validated" (section 10 open issues).
* **Latency**: measured live with the site engine at 3 and 4 streams, risk on, as in section 8.

## 12. Revision of 2026-12-04: what "Tier 2 complete" means, and what was fixed
Made before any risk model was trained or scored. It replaces the note of 2026-12-03 ("complete without
Part A") and the "optional" marks on Part A. Sections 1 to 9 stand unless this section says otherwise.

**12.1 Completion criteria. Tier 2 is complete when all of these hold:**
1. **Part A done:** simulation runs exist, baselines B0 to B2 and the shipped rule are scored on the
   noisy validation set, Model G is trained, and the **frozen test is scored once**, with every
   section 8 target marked met or a gap.
2. **Part B done:** the proxy evaluation of section 9 is scored (val, then test once).
3. **Model F** is trained and compared with G (section 8); if F does not earn its place that is
   the reported result, and it counts as done.
4. The risk layer runs in the pipeline and dashboard with the grey "not enough history" state and
   the triggering features on every flag; the risk-delay row of section 8 is measured at 4 streams.
5. Every result sits in one table beside its target with its source; missed targets are gaps.
A target that is missed does **not** block completion. A result that was not measured does.

**12.2 Camera geometry: one for everything, 60 m and 84 degrees** (zone 6.75 x 6.75 m = 45.6 m2).
Why: the shipped pipeline, `risk.yaml`, the sample layers and the proxy already use it, it is the
midpoint of the 40 to 80 m range, and a different simulation geometry would make the simulated and real
results incomparable. The simulator (draft 0033, parked on branch `wip/sim-draft`, to be renumbered)
therefore uses a virtual camera at 60 m (ground 108 x 60.75 m, pixel 5.6 cm) and raises its cap
from 700 agents to what the pilot needs (5 people/m2 is about 228 people in one zone). Altitude
sensitivity: the proxy and the shipped rule are also scored with 40 m and 80 m (density changes
with the square of altitude); a simulation at another altitude is not run.

**12.3 The critical regime must be checked before training.**
- The draft simulator has no body-contact force: its densest runs put people about 0.15 m apart.
- Pilot (seeds 9000 and up, never reused) decides, once, before train or test runs exist:
  how many runs of each family reach 5 people/m2, and the median nearest-neighbour distance in
  critical zones. The decision and numbers go in a decision record.
- If a family reaches 5/m2 only with median spacing below 0.30 m (an **assumed** engineering bound;
  real crowds at 5/m2 are about 0.45 m apart), that family is reported separately as "inadmissible
  density" and the headline uses the admissible runs. If fewer than 30 events remain in either split
  the targets are not judged (rule of section 6) and the counts are reported.
- If the pilot shows that 5/m2 is unreachable in admissible runs, the label may be changed once to 4
  people/m2 (the lower end of the cited 4 to 5 range) **before any train run is generated**, with the
  reason recorded. After validation numbers exist it never changes.
- A model is never selected on the inadmissible runs.
- **Pilot result (decision 0041):** a body contact (0.30 m) was added to the simulator and 5 people/m2 is kept; the fallback to 4 was not needed. Events per run were 0.15 in the pilot, so about 300 runs per split are needed for 30 events (re-estimated on validation before the test size is fixed).

**12.4 The noise of the simulated layers is measured, not assumed, wherever the data allows.**
Measured 2026-12-04 for Model B (released weights, threshold 0.22, 10 DroneCrowd val clips, 10 px,
`eval/b_noise_measure.py`, output `data/outputs/b_noise/val_thr0.22.json`, not in git). The same run
reproduces the pooled precision 0.877 and recall 0.850 of decision 0032, which checks the script.

| quantity | measured (val) | used for |
|---|---|---|
| missed share of heads | 0.150 pooled; 0.060 to 0.193 per clip | B misses, drawn per run from this range |
| false share of output points | 0.123 pooled; 0.082 to 0.180 per clip | B false points |
| position jitter | 2.2 px SD (all matched points) | B jitter |
| miss run per person | median 2, mean 6.0, 90th percentile 13 frames; 61 % of missed person-frames lie in runs over 10 frames | how long a missed head stays missed (heavy tail, not a constant) |
| false point run | median 2, mean 4.8, 90th percentile 10 frames | false points persist a few frames |

Caveats for the B rows: val clips are part of what the released weights were trained on, so these errors are probably lower than on unseen footage (decision 0032); the per-clip range uses 10 clips. Test is not touched.

Model B with the **5-epoch weights** (threshold 0.20, same clips and script, 2026-12-04, GPU PC): missed 0.135 pooled (0.063 to 0.181 per clip), false 0.122 (0.069 to 0.184), jitter 2.17 px, miss run mean 5.4 / median 2 / 90th percentile 12 frames. The simulator keeps the released-weights values (the shipped model today); the e5 values are inside the same ranges.

Model A and Model D, measured on the same 10 val clips (layers made by `eval/make_layer_samples.py` on the GPU PC, D by `sentinel_ml.flow.export` with its defaults, compared with the annotations by `eval/a_d_noise_measure.py`; outputs in `data/outputs/ad_noise/`, not in git; settings fixed before the run: zones with at least 5 heads, flow gap 5 frames, cells with at least 3 people):

| quantity | measured (val) | used for |
|---|---|---|
| A, count in a zone with at least 5 annotated heads (1369 zones) | prediction / annotation: mean 0.877, SD 0.332 pooled; per clip bias 0.60 to 1.17, SD 0.18 to 0.41; mean absolute error 0.43 people per zone over all 17,280 zones | A bias and SD, drawn per run |
| D, mean cell speed over annotated people speed (1829 cells) | median 0.214 (quartiles 0.158 to 0.298); per clip median 0.155 to 0.278; SD of the residual after scaling 0.164 px/frame = 0.23 m/s at 60 m | D scale and noise |

What these say: Model A is noisier per zone than the first draft assumed (SD 18 to 41 % against 10 to 25 %). Model D recovers about **one fifth** of the people's speed, not 0.6 to 1.0, because it averages over every pixel of a cell and most of a cell is still ground. That is a real limit of D for the flow features: a model trained on the old assumption would have seen far too strong a flow signal. Caveats: val is part of the training data of the released weights (A included); zones with fewer than 5 heads were not measured; the annotated speed is that of annotated heads, with their own noise.

**12.5 Event count.** Each of validation and test needs at least 30 admissible events. The pilot gives
events per run; the number of test runs is set from it with a margin of 1.5 and written down **before**
test is generated. If the count still falls short, the run is extended with new seeds (never re-using
one); the manifest is committed only when the count is met.

**12.6 What the proxy (section 9) can and cannot say.** It measures how counting errors spoil a density
threshold (W_p = 3 ticks, persistence 1). It says nothing about early warning, and is never quoted as
risk accuracy. The shipped rule (W = 10, K = 3) is run on the 30 clips and the scored time is
reported beside the alarm count.

**12.7 Crowd-11 and UMN** are a separate transfer experiment (flow features only, own labels). They
count toward completion only if the data is legally and practically obtainable; otherwise the record
says "not run, reason", and nothing is estimated. Their protocol is written into this record before
any scoring.

**12.8 Risk delay.** The row of section 8 is measured at 4 streams after B+E meets 5 FPS per stream
(E-6). If B+E stays under 5 FPS, the number is reported at the stream count where it holds, and
the gap is stated.

**12.9 Optional only if time is left and before test:** B3, the 1-zone tolerance table. The held-out
pillar layout is required (cheap, and it is the only generalisation check).

**12.10 Order of work.** (1) sign this section; (2) pilot and the 12.3 decision; (3) measure 12.4 (a)
to (c); (4) generate train and validation; (5) baselines, G, F on validation, operating point
(section 7); (6) freeze; (7) generate the test set once and score it once; (8) proxy on test once;
(9) risk delay; (10) results table. Steps (3), the proxy on validation and the pipeline checks have
no dependency on each other and can run in parallel.
