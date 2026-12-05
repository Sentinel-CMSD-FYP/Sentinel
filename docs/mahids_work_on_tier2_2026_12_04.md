# Mahid's work on Tier 2, 2026.12.04

Everything tried on 2026.12.04 to get verifiable results for Tier 2 (Models G and F, with the
Model A counts they depend on), in order, whether it worked or not. Author: Abdul Mahid. Branch
`ahmar-tier1-and-tier2` only; nothing merged to `main` (to be merged once Tier 2 is good enough).

## Summary

| step | what | outcome |
|---|---|---|
| 1 | Model A fine tuned on JHU-CROWD++ (`jhu_e5`, decision 0040) | better on JHU, worse on our real footage; reverted to `finetune_e4` |
| 2 | Search for data that suits G and F (video, dense, every head counted) | CroHD found and downloaded |
| 3 | G and F on CroHD, leave one scene out (decisions 0041, 0042) | rule wins; too few danger events; event metrics not valid |
| 4 | Juelich crowd experiment archive (positions and videos) | not the hoped for source: 1 of 136 runs reaches danger |
| 5 | G and F trained on 240 simulated crowds, tested on real (decisions 0043, 0044) | G and F rank danger 2 to 2.5 times better than the rule on the real Juelich build up, but alerts at the frozen threshold fail; rule still wins on alerts and on CroHD |

| 6 | Ahmar's guide received (no simulation, labelling first); the rule's density smoothed over 2 s (decision 0045) | adopted: on the CroHD test scene event F1 0.552 to 0.599, density error 12 percent lower |

State at the end of the day: the shipped rule (density over 5 people per m2 for 3 s) stays the
default risk scorer. G and F are built, run live on the site (decision 0039) and have now been
measured four times against counted or simulated truth.

## 1. Model A on JHU-CROWD++ (worked on JHU, failed on our footage, reverted)

* Why: the four real videos are dense, high angle scenes unlike DroneCrowd; JHU-CROWD++ has dense
  images with every head labelled.
* Done: fine tuned `finetune_e4` on JHU train plus half of DroneCrowd train, 6 epochs on the lab
  GPU; epoch 5 chosen on validation with a DroneCrowd guard (decision 0040, commit 03eb52b).
* Result: JHU test MAE 195 to 77; DroneCrowd test sparse and moderate better, dense within the guard.
* Then scored the way the product uses it (with the QNRF per zone maximum) on the real footage dev
  crops: MAE 140.4 against 76.3 for `finetune_e4`. Reverted (commit 9549554): config, tests, lock
  script, `model_scores.md`, tick list rows 1 to 3 and decision 0040 all say so. Layers of real01 to
  real04 rebuilt with `finetune_e4`. `data/weights/dmcount/jhu_e5.pth` stays on the PC, unused.
* Lesson: JHU is still images, so it could never feed G and F, which need video. The data should
  have been checked against the G and F goal first; recorded as a working rule.
* Earlier the same day (commits b71fdbe, 5f4140a): the label tool got a `score` subcommand (Model B
  F1 and count error against saved real footage labels) and a region box for dense crops.

## 2. Data for G and F

* Need: video (risk builds over time), dense crowds (danger is 5 people per m2), and every head
  counted (truth that does not come from our own models).
* Night clips: left out of scope for now (decision of Mahid).
* Found: CroHD (MOTChallenge HT21), 4 public labelled scenes, 25 fps, every head boxed with an id.
  Downloaded 4.3 GB to `data/crohd` (CC BY-NC-SA 3.0, non commercial, never committed).
* Not downloaded on purpose: UP-COUNT-TRACK and further datasets (decision of Mahid).

## 3. G and F on CroHD (ran correctly; G and F lost; event metrics not valid)

* Protocol fixed before running (decision 0041, commit 2c4b74d): density over at least 9 m2, label
  from the true heads, Model A and flow as inputs, ground scale measured from people, leave one
  scene out, threshold chosen on validation, each test scene scored once, plus an oracle run with
  true counts as input.
* GPU (about 3 minutes): the 4 scenes ingested as clips, scale measured from 589 to 3,699 people
  per scene, Model A and flow layers made. Script `eval/risk_crohd.py` (CPU, 10 s).
* Result (decision 0042, commit bea052b):
  * peak true density per scene 0.85, 3.24, 4.98 and 6.68 per m2; only HT21-04 reaches 5 per m2;
  * validation pieces were shorter than the 10 s warning window, so thresholds could not be tuned
    and the event metrics are not valid (a flaw in the protocol design, stated in 0042);
  * ranking quality (average precision) at 5 per m2 on HT21-04: rule 0.234, G 0.011, F 0.011 (G
    and F never saw a danger example in training); at 4 per m2 the rule 0.057 in both tested
    scenes, G 0.045 and 0.023, F 0.023 and 0.024;
  * with true counts the rule rises to 0.298 and G and F stay below it: the limit is the training
    data, not Model A. Model A's counting error costs the rule a fifth to a half of its ranking
    quality.
* For reference, the earlier tests: DroneCrowd (0038) event F1 G 0.275, F 0.306, rule 0.289 (low
  density); four real videos (0037, 0038) G 0.361, F 0.351, rule 0.160, but that label came from
  our own pipeline and is not proof.

## 4. Juelich pedestrian dynamics archive (checked; mostly calm crowds)

* The archive (`ped.fz-juelich.de/da`) has real crowd experiments filmed from above, with every
  person's position in metres, free for research with credit. Videos exist for most experiments.
* Downloaded the position files (`data/juelich`, not in git): crowd queue 2018 (24 runs), entrance
  2013 (3 runs), bottleneck with social groups 2014 and 2015, bottleneck individuals 2020: 136 runs.
* Measured (people per m2 over 3 m by 3 m cells, 1 s mean): only `entrance_1` (2013, 273 people,
  118 s) reaches danger, peak 6.9 per m2 with 3 events; all other runs peak at 0.3 to 4.7.
  Experiments keep volunteers out of truly dangerous crowding.
* Not finished: the video downloads (the server gave a few KB/s; stopped, not needed for the plan
  that followed) and the 2021 interruption and 2009 stadium mouth hole files (incomplete).

## 5. Train on simulation, test on real (ran correctly; mixed result)

* Tool: JuPedSim 1.4.2 (open source, from the same Juelich lab), installed in the workspace venv.
* Protocol fixed before results (decision 0043): 240 simulated rooms with doors and arriving waves
  of people, 160 for training, 40 for validation, 40 held out; 3 m cells; Model A emulated by noise
  of its measured size; flow from positions; threshold chosen on simulated validation with the 0027
  rule (at most 6 false alarms per hour); real tests on Juelich `entrance_1`, CroHD HT21-04 and the
  calm runs. Scripts `eval/sim_crowd.py` (3 minutes on 24 CPU cores) and `eval/risk_sim.py` (25 s).
* Result (decision 0044):
  * enough danger examples for the first time: 117 training events, 1,042 positive rows;
  * ranking quality at 5 per m2: simulated test G 0.455, F 0.297, rule 0.114; real Juelich build up
    G 0.325, F 0.372, rule 0.147 (true counts: G 0.389, F 0.445, rule 0.164); at 4 per m2 on Juelich
    G 0.613, F 0.512, rule 0.209. This is the first time G and F beat the rule on real crowd data,
    though it is one run with 3 events;
  * alerts: the strict threshold from simulation does not transfer; G and F almost never alert on
    real data (recall 3 percent, event F1 0.06 against 0.28 for the shipped rule);
  * CroHD: G and F lose (0.05 to 0.07 against 0.23), because its image zones and pixel based flow
    differ from the 3 m cells they were trained on.
  * Verdict by the bar fixed in 0043: not adopted; the rule stays.

## 6. What this means and what could come next

* For the report: G and F are built, live and honestly measured. The shortage of real danger
  examples is the reason they lose to a density threshold; simulation fixes the shortage and then G
  and F learn a better ranking, which carries over to the one real build up available.
* Next, each to be fixed in a protocol before running:
  1. simulate in the product's own geometry (a simulated camera giving the 9 x 16 image zones), so
     the trained models fit CroHD and the drone videos;
  2. choose the alert threshold by event F1 on simulated validation, or calibrate it on real runs
     kept apart from the test;
  3. find more real build ups to test on.

## 7. Ahmar's guide, and smoothing the rule's density (adopted)

* After step 5, Ahmar's guide for the next person arrived (via Mahid). It says the simulated dataset
  (0027 Part A) is out of scope, the main job is labelling the 32 real footage crops, and G and F
  are kept only if they beat the rule on validation and then on test. Steps 4 and 5 were done
  before the guide arrived; they stay recorded, and no more simulation work is done. Whether to keep
  or revert them, and whether to move to Mahid's own clone and account, is still open.
* Of the quick wins without simulation, Mahid chose only one: smooth Model A's zone density over a
  few seconds before the rule. Protocol fixed first (decision 0045, commit f7d7c33); code
  `RuleConfig.smooth_ticks` and `smooth_density` with tests (commit edc2453).
* Result: on CroHD validation (scenes 01 to 03) 2 ticks gave the lowest density error (0.417 against
  0.434 per m2; 3 and 5 ticks worse). On the test scene HT21-04, scored once: density error 0.522 to
  0.461 per m2, rule average precision 0.210 to 0.227 at 5 per m2, shipped rule event F1 0.552 to
  0.599 (recall 0.50 to 0.58, precision unchanged 0.62); at 4 per m2 F1 0.261 to 0.315. Cost: the
  median lead time at 5 per m2 falls from 7 to 4 s. Adopted: `risk_score.yaml` `smooth_ticks: 2`.

## 8. Where things are

* Decisions: `docs/decisions/0040` to `0044`. Scores: `model_scores.md`, `docs/tier1_ticklist.md`.
* Scripts: `eval/density_smoothing.py`, `eval/risk_crohd.py`, `eval/sim_crowd.py`, `eval/risk_sim.py`, `eval/density_wide.py`
  (`--base-weights`).
* On the lab PC only (not in git): `data/crohd`, `data/juelich`, `data/sim/jupedsim`,
  `data/outputs/risk_crohd`, `data/outputs/risk_sim`, `data/outputs/density_smoothing`, `data/weights/dmcount/jhu_e5.pth`.
* Tests: ml suite 626 passed, 4 skipped; backend 169 passed. Web tests not run (no web code changed; `npx` is not on this shell's PATH).
