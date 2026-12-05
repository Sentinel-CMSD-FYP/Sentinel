# 0044 Models G and F trained on simulated build ups: result of protocol 0043

Date: 2026.12.04   Owner: Abdul Mahid   Status: final for protocol 0043; the rule stays the default scorer
Code: `eval/sim_crowd.py` (240 JuPedSim scenarios, 3 minutes on 24 CPU cores, `data/sim/jupedsim`,
not in git) and `eval/risk_sim.py` (25 s). Results: `data/outputs/risk_sim/result_crit{5,4}.json`.
Needs `jupedsim` (1.4.2) in the venv.

## 1. Data obtained

* Simulation: 160 training scenarios (117 events, 572,729 zone ticks, 1,042 positive at 5 per m2; 1,775 at 4),
  40 validation scenarios (22 events), 40 held out simulated test scenarios (28 events).
* Real: Juelich `entrance_1` (3 events at 5 per m2), CroHD HT21-04 (3 events after the first
  10 s at 5 per m2 in the 0041 geometry), and 135 calm Juelich runs (all other downloaded runs; 0043 said about 115 before the last files came in) plus CroHD HT21-01 to 03.

## 2. Ranking quality (zone tick average precision, higher is better; needs no threshold)

| test set, 5 per m2 | rule | rule with projection | G | F |
|---|---|---|---|---|
| simulated test, model like inputs | 0.114 | 0.051 | **0.455** | 0.297 |
| simulated test, true counts | 0.360 | 0.188 | **0.448** | 0.333 |
| Juelich entrance 1, model like inputs (10 noise draws) | 0.147 | 0.154 | 0.325 | **0.372** |
| Juelich entrance 1, true counts | 0.164 | 0.377 | 0.389 | **0.445** |
| CroHD HT21-04, real Model A | **0.234** | 0.023 | 0.053 | 0.073 |
| CroHD HT21-04, true counts | **0.298** | 0.040 | 0.045 | 0.052 |

At 4 per m2 the same pattern: Juelich entrance 1, G 0.613 and F 0.512 against the rule 0.209;
CroHD HT21-04, the rule 0.056 against G 0.019 and F 0.028.

## 3. Alerts at the frozen operating points (chosen on simulated validation)

| real events pooled (Juelich 10 draws and CroHD HT21-04), 5 per m2 | recall | precision | event F1 | false alarms per hour on calm runs |
|---|---|---|---|---|
| shipped rule (1.0, 3 ticks) | 0.37 | 0.23 | **0.283** | 0.0 |
| rule, tuned (0.575, 3 ticks) | 0.97 | 0.04 | 0.080 | 19.4 |
| G (0.975, 1 tick) | 0.03 | 0.23 | 0.058 | 0.0 |
| F (0.875, 3 ticks) | 0.03 | 0.17 | 0.056 | 0.0 |

## 4. Decision and reading

* **Not adopted by the 0043 bar; the rule stays the default.** On the pooled real events, G and F
  have a far lower event F1 and recall than the shipped rule.
* **What is new and positive:** with enough danger examples (simulation), G and F learn something
  the rule does not have. They rank zones about to turn critical 2 to 4 times better than the rule
  on held out simulation, and the gain carries over to the one real build up in the Juelich
  experiments (0.33 to 0.37 against 0.15), with noisy and with true counts. This is the first test
  in which G and F beat the rule on real crowd data, though it rests on a single run with 3 events.
* **Why the alerts fail:** the threshold chosen on simulated validation (at most 6 false alarms per
  hour, rule of 0027) is very strict (0.975 for G). On real data the scores are lower, so G and F
  almost never alert (recall 3 percent). The ranking transfers; the calibration does not.
* **Why CroHD fails:** its zones differ from the training zones (9 x 16 image zones of about
  0.75 m2 with overlapping neighbourhoods against 3 m cells), and its flow comes from pixel tracks
  through a measured scale. G and F trained on 3 m cells do not transfer to that geometry.
* What would make G and F usable, for a later protocol fixed in advance: train on simulated zones
  in the product's own geometry (image zones from a simulated camera), calibrate the threshold on a
  small set of real runs rather than on simulation, and more real build ups for the test.
