# 0041 Simulator pilot and the critical-density decision
Date: 2026-12-04   Owner: Ahmed
Context: decision 0027 section 12.3 asks for a pilot, before any train or test run, on whether 5 people/m2 can be reached by a crowd that is physically possible, and on how many events a run gives. Pilot seeds 9000 to 9003 in each of the five families (20 runs, never used for results), 60 m camera, noisy version, `python -m sentinel_ml.sim --split pilot`, summary by `eval/sim_pilot_report.py`. Every number below is from those runs; four runs per family is a feasibility check, not an estimate.

## What was tried, in order (outputs kept in `data/outputs/sim/`, not in git)
| step | simulator | densest zone, all runs | runs reaching 5 /m2 | admissible events |
|---|---|---|---|---|
| 1 | draft as it was, 60 m, no body contact (`pilot_60m_nocontact`) | 1.9 to 9.3 | 12 of 20 | 0: median spacing in critical zones 0.15 to 0.24 m, below the bound |
| 2 | hard-core contact added (no two people closer than 0.30 m), sparse starts (`pilot_60m_contact_sparse`) | 0.9 to 3.0 | 0 of 20 | 0 |
| 3 | contact + crowds that start packed at 2.5 to 6 /m2 (`pilot_60m_contact_packed_rho2.5-6`) | 0.9 to 6.5 | 6 of 20 | 1 (my reading, not checked: a packed start is critical at the first ticks, and events starting in the first 10 ticks cannot be warned, so they are not counted) |
| 4 | contact + packed starts at 2.0 to 4.0 /m2 (**the pilot of record**, `data/outputs/sim/pilot/`) | see report | 6 of 20 | 3 in 20 runs (0.15 per run) |

Step 1 is the finding that matters: without a contact force the simulator reaches 5 /m2 only by putting people 0.15 to 0.24 m apart, which no body allows. The label would have rewarded a model for learning that overlap. Step 2 shows the other side: with contact and sparse starts a crowd never packs into one 45.6 m2 zone.

## Decision
- **Critical density stays 5 people/m2.** It is reached with people at least about 0.30 m apart (steps 3 and 4). The fallback to 4 people/m2 of 0027 12.3 is **not used**: in step 4 there were 5 events at 4 against 3 at 5 in the same 20 runs (admissibility not computed at 4), too small a gain to change the label, and 5 is the cited value.
- **The simulator now has a hard-core contact** (`sim/engine.py::separate`, 0.30 m, 12 passes per step) and crowds that start pressed together (`scenarios._packed`, 2.0 to 4.0 people/m2, 200 to 700 people). Both are simplifications, written in 0040. 0.30 m and the admissibility bound 0.27 m (90 % of it, since the solver leaves a median of about 0.296 m) are **assumed** engineering values.
- **Families that give no events** (counter_flow and panic: 0 of 8 runs reached 5 /m2) stay in the data as calm and near-critical negatives, which the false-alarm numbers need. They are reported per family and never counted as evidence of early warning.
- **Events per run: 0.15 (3 in 20 runs).** For 30 admissible events with a margin of 1.5 that is **300 runs** in each of validation and test, by the arithmetic of section 12.5. This is a rough number from four runs per family; it is re-estimated on the validation runs before the test size is fixed, and the event count rule of 0027 (no target judged below 30 events) stays.
- **Cost:** the 20 pilot runs took about 12 minutes on 6 CPU workers; 300 runs is about 3 hours of CPU per split.

## Open
- Yield is low. Options if the validation runs show the same: more compressed families (bottleneck, funnel, merging only), narrower doors, longer runs. Changing a family after validation numbers exist is not allowed, so any such change is made now, before train and validation are generated, and recorded here.
- The contact is a position projection, not a force; crowds under it do not show pressure waves. Nothing here says anything about real crushes.
- The same pilot, at 4 runs per family, cannot show whether the three families differ in yield.

## Yield pilot and the locked design (2026-12-04, before train and validation were generated)
Question left open above: can the yield be raised? One more variant, **narrower doors** (bottleneck 1.2 to 3.0 m, merging passage 2 to 4 m, funnel bridge 1.5 to 3.0 m; they were 1.2 to 5, 2 to 6 and 2 to 5), pilot of **8 runs per family** (seeds 9000 to 9007, 40 runs, `data/outputs/sim/pilot/`, report `pilot_report.json`):

| family | runs reaching 5 /m2 | admissible events at 5 | events at 4 |
|---|---|---|---|
| bottleneck | 4 of 8 | 0 | 2 |
| counter_flow | 0 | 0 | 0 |
| merging | 2 | 2 | 2 |
| funnel | 4 | 5 | 6 |
| panic | 2 | 0 | 0 |

**0.175 admissible events per run (7 in 40)**, against 0.15 (3 in 20) before: no real gain, so tuning stops here and the design is **locked** (any later change would be after data exists). Notes: events come from funnel and merging; the bottleneck and panic runs reach 5 /m2 but not for three ticks in a row; counter flow never gets there. The held-out pillar layout is the bottleneck with a wall, so it will probably give almost no events: it is reported with its counts and no target is judged on it.
Sizes fixed from this: **52 runs per family** in train, validation and test (about 260 runs each; 30 events x 1.5 margin / 0.175 = 258) and **12 pillar runs** in test. At 0.175 events per run the expected count in validation is about 45, so the 30-event rule can still fail by chance; if it does, runs are added with new seeds before test is generated.
