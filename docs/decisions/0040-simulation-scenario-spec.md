# 0040 Simulation scenario spec and simulator
Date: 2026-12-01, revised 2026-12-04   Owner: Ahmed
**Status: DRAFT until 0027 section 12 is signed. Renumbered from 0033 (that number is taken on main). The label and targets are those of decision 0027; geometry, noise and the critical-regime check follow its section 12.**
Context: sprint tasks m2 (scenario spec) and m4 (simulator and layer exporter). No labelled crowd-crush footage exists, so the risk models are trained and tested on simulated crowds.

## 1. Simulator
- **PySocialForce 1.1.2** (MIT, https://github.com/yuxiang-gao/PySocialForce), as named in the proposal. Code: `ml/src/sentinel_ml/sim/`, config `ml/configs/simulation.yaml`, install `pip install -e "ml[sim]"`.
- One simulation step per video frame (0.04 s, 25 fps), 90 s per run.
- The library moves a fixed set of people; appearing and leaving is done by editing its state arrays between steps. This is tied to version 1.1.2.
- Free walking speed drawn from a normal distribution, mean 1.34 m/s, SD 0.26 (Weidmann's values as used in the social force literature; not checked against the original here), clipped to 0.6 to 2.0. At most 700 people at once. Groups are switched off.

## 2. What was probed before fixing the numbers
A room with a door (500 or 400 people), 4.5 m square zones; scratch script, not tracked.

| setting | densest zone reached (people/m2) | median distance to the nearest person (m) |
|---|---|---|
| library defaults, 1.0 m door, 60 s | 3.6 | 0.40 to 0.46 |
| drive x2.5 | 4.4 | about 0.29 |
| repulsion 2.0 (default 5.1) | 5.5 | about 0.28 |
| drive x3, repulsion 2.0 | 7.9 | about 0.15 |
| 400 people, 1.2 m door, 40 s: step 0.04 / 0.1 / 0.2 s | 4.99 / 4.59 / 3.70 at 40 s | about 0.28 |

**Limit that must travel with every result:** the model has **no body contact force**. With agents of radius 0.35 m, dense crowds overlap; at the densest settings people stand 0.15 m apart, which is impossible. Densities above the critical value are reached only by allowing this. Nothing here reproduces crowd pressure, shock waves or falls.

## 3. Geometry (revised 2026-12-04, 0027 section 12.2)
A virtual camera looks straight down from **60 m** with an 84 degree field of view on 1920 x 1080: the ground is 108.0 x 60.75 m, a pixel 5.6 cm, a risk zone (9 x 16) **6.75 x 6.75 m = 45.6 m2**, so 5 people/m2 is about 228 people in a zone. This is the geometry of the shipped pipeline, so simulated and real results use the same zones. The first draft used 40 m (zone 20.3 m2); its pilot is kept in `data/outputs/sim/pilot_40m_old/` and is not used. The agent cap is 1200. The scenario layouts keep their sizes in metres (they fill the left two thirds of the ground; people leave to the right).

## 4. Scenario families
Every number given as a range is drawn per run from (family, seed).

| family | layout | varies |
|---|---|---|
| bottleneck | a hall with one door | door 1.2 to 5 m; 100 to 300 people at start; 0 to 6 more per second |
| counter_flow | a corridor walked from both ends | width 6 to 14 m; 40 to 140 per side; 0.5 to 4 per second per side |
| merging | two streams meet before a passage | passage 2 to 6 m; 50 to 150 per stream; 0 to 3 per second each |
| funnel | walls narrowing to a 16 m bridge | bridge 2 to 5 m; 100 to 300 people; 0 to 6 per second |
| panic | the bottleneck, then everyone wants to go faster | at 20 to 50 s, by 1.5 to 2.2 times |
| pillar (**held out, test only**) | the bottleneck with a short wall before the door | wall 1.2 to 3 m |

All runs also draw the repulsion factor from 2.0 to 5.1 and the drive factor from 1.0 to 3.0.

## 5. Output of a run
One clip folder per version in `data/outputs/sim/<split>/` (not in git): `clip.json` (camera marked `stated`), `layers/density.json`, `flow.json`, `points.json`, `tracks.json` in the Tier 1 formats, and `truth.json`: true people/m2 per zone at every risk tick (frames 5, 30, ...). Labels are computed from `truth.json` by `eval/risk_metrics.py` with the definitions of decision 0027 (critical 5 /m2, 3 ticks, 10 tick horizon).

## 6. Clean and noisy versions
Clean: exact counts, exact positions, exact movement. Tracks in both versions are the **real Model E tracker** (`tracker_e2_candidate.yaml`) run on the points, so id errors come from the tracker itself.

| error (noisy version) | per-run range | basis |
|---|---|---|
| B misses | 6.0 to 19.3 % | **measured**: per-clip range, DroneCrowd val, released weights, thr 0.22, 10 px (0027 12.4) |
| B false points (share of output) | 8.2 to 18.0 % | **measured**, same run |
| a missed head stays missed | mean 6 frames (geometric) | **measured** mean; real runs have median 2 and a long tail, so this is a simplification |
| B position jitter | 2.2 px SD | **measured**, pooled |
| A zone count error, SD / bias | 18 to 41 % / 0.60 to 1.17 | **measured** (0027 12.4): per-clip range, 10 val clips, zones with at least 5 heads |
| D speed recovered / noise | 0.15 to 0.28 / 0.23 m/s | **measured** (0027 12.4): per-clip median range of D / annotated people speed; residual SD after scaling |

The first draft assumed A at 10 to 25 % and D at 0.6 to 1.0: the measurement showed A is noisier and D recovers about a fifth. Measured values come from val, which is part of what the released weights were trained on, so errors on unseen footage are probably larger.

Further simplifications: flow is the true mean movement of the people in a cell (the real D averages over pixels, including still ground); every cell is valid; no camera motion; B runs on every frame.

## 7. Splits (proposed)
Seeds never overlap: train 24, validation 8, test 8 runs per family (the five families; 120 / 40 / 40 runs), plus 8 pillar runs in test. Pilot seeds (9000+) are only for checking scenarios. Clean and noisy copies stay together. **Test runs are generated once**, after the team agrees (`--allow-test`), and the manifest with file hashes is committed. Each of validation and test needs at least 30 events (decision 0027).

## 7a. Pilot (20 runs, seeds 9000 to 9003, 4 per family; not used for any result)
| family | runs with an event at 5 /m2 | events at 4 / 5 / 7 /m2 | densest zone reached over the runs (people/m2) |
|---|---|---|---|
| bottleneck | 4 of 4 | 4 / 4 / 4 | 7.5 to 13.7 |
| counter_flow | 3 of 4 | 8 / 6 / 2 | 4.3 to 9.0 |
| funnel | 3 of 4 | 5 / 5 / 4 | 3.2 to 10.9 |
| merging | 4 of 4 | 8 / 5 / 4 | 9.0 to 11.9 |
| panic | 4 of 4 | 7 / 4 / 4 | 9.7 to 14.5 |

- **24 events at 5 /m2 in 20 runs**, so 40 validation runs are likely to pass the 30-event minimum. Only 2 of 20 runs have none, so calm negative runs are scarce.
- **Densities up to 14.5 /m2 are not physical.** They come from the missing contact force (section 2). The team should decide before the data is made: weaker crowds (lower drive, stronger repulsion, smaller inflow) or a contact force.
- 2 of the 20 runs reach the 700-people cap.
- Features on these runs: 89 % of zone-ticks can be scored. In zones with at least 2 people/m2, the density feature differs from truth by 0.04 to 0.05 /m2 (clean) and 0.5 to 1.0 /m2 with a bias of about -0.2 to -0.3 (noisy).
- **`stop_go` is almost never available on noisy data** (0 to 0.1 % of zone-ticks; 6 to 15 % clean): the noisy tracks fail its coverage rule (decision 0029). As it stands, a model trained on noisy runs cannot learn from it.


- Accept the overlap limit, or add a body contact force (a change to the library's model, to be cited and validated).
- Accept one altitude, or fund longer runs for 60 to 80 m.
- The assumed noise values.

Alternatives and why not: JuPedSim and Vadere handle contact better but are not what the proposal names (not evaluated here); a 0.2 s step (drifted from the finer steps); lower critical density to avoid overlap (changes the protocol's label).
Open issues: no validation of simulated crowds against real footage; densities and speeds at high density not compared with a fundamental diagram.

## 8. Revision of 2026-12-04 (pilot, decision 0041)
- **Body contact added:** no two people closer than 0.30 m (`engine.separate`). Without it the library's agents overlap and 5 people/m2 is reached only at 0.15 to 0.24 m spacing.
- **Crowds start pressed together:** bottleneck, funnel and merging place 200 to 700 people (merging 100 to 350 per stream) at 2.0 to 4.0 people/m2 against the door; the other numbers of section 4 are unchanged. Counter flow and panic are as before.
- **Agent cap 1200**, camera 60 m (section 3), noise as in section 6.
- Run summaries now carry `critical_zone_ticks`, `critical_spacing_m` and `admissible` (median spacing at least 0.27 m in critical zones).
