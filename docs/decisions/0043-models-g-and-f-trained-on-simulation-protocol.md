# 0043 Models G and F trained on simulated build ups, tested on real crowds: protocol

Date: 2026.12.04   Owner: Abdul Mahid   Status: fixed before any G or F result on this data; not changed after results
Context: 0042 showed the limit of G and F is the number of danger examples, not Model A. A scan of
about 115 Juelich experiment runs (positions of every person, `data/juelich`, CC BY with credit)
found only one run that reaches 5 people per m2 (2013 entrance, semicircle: peak 6.9, 3 events);
all others peak at 0.3 to 4.7. Real counted build ups to danger are rare. So: train on simulation,
test on real.

## 1. Data

* Training and validation: crowds simulated with JuPedSim 1.4.2 (Juelich, open source), collision
  free speed model. 240 scenarios: a room of 9 to 18 m by 9 to 18 m (multiples of 3 m), one or two
  doors 0.6 to 2.4 m wide, people arriving at the far wall in one to three waves at 0.5 to 5 per
  second, agent radius 0.15 to 0.20 m, desired speed about 1.3 m/s; up to 300 s each. Scenarios
  0 to 159 train, 160 to 199 validation, 200 to 239 a held out simulated test.
* Real test, events: Juelich 2013 entrance semicircle (`entrance_1`, 273 people, 118 s) and CroHD
  HT21-04 (counted heads, 0041 geometry).
* Real test, calm runs (false alarms only): the other 114 Juelich runs and CroHD HT21-01 to 03.

## 2. Zones, truth and inputs

* Simulation and Juelich: fixed 3 m x 3 m cells (9 m2) over the walkable area; positions at 5 Hz;
  true density at tick t = mean people per m2 over the samples in (t - 1 s, t].
* CroHD: the 0041 geometry (9 x 16 zones, neighbourhood of at least 9 m2, measured scale).
* Inputs of the scorers, two variants:
  * model like: the true count times a per run bias (log normal, sd 0.15) times a per cell noise
    (log normal, sd 0.20, correlation 0.8 from one second to the next), the size of Model A's
    measured error (11 percent on the real clips, 8 to 28 percent on DroneCrowd); on CroHD the real
    Model A counts are used instead;
  * oracle: the true counts (measurement only).
* Flow features from the positions (Juelich and simulation) or the head tracks (CroHD, pixels to
  metres with the measured scale): speed mean and variance per cell, convergence (minus the
  divergence of the mean velocity), counter flow (share of people moving against the cell's mean
  direction). No noise is added to flow.

## 3. Label, scorers, choice

* Protocol 0027 (`risk_metrics.py`): critical 5 per m2, events of at least 3 ticks, merge gap 3,
  horizon 10 ticks. Sensitivity at 4 per m2, reported and never used for a choice.
* Scorers: the shipped rule (threshold 1.0, 3 ticks), the rule and the rule with projection with a
  tuned threshold, G and F (features and settings of 0041 and 0038, XGBoost depth 2; G 300 trees,
  F 100 trees), trained on the 160 training scenarios (model like inputs).
* Threshold and persistence K in {1, 3}: chosen on the 40 validation scenarios only, by
  `choose_operating_point` of 0027 (highest recall within 6 false alarms per hour, else highest F1).
  Frozen, then each test set is scored once.

## 4. Metrics and adoption

* Per test set: event recall, alert precision, event F1, median lead time, false alarms per hour,
  zone tick average precision. Juelich with model like inputs: pooled over 10 noise draws.
* G or F becomes the recommended scorer only if, on the real event sets pooled (Juelich entrance 1
  and CroHD HT21-04, model like or real Model A inputs), its event F1 is higher than the best
  baseline's, its recall is not lower, and its false alarms per hour on the calm runs are not more
  than twice the best baseline's. Otherwise the rule stays and the result is reported as it is.

## 5. Limits stated in advance

* Simulated people are not real people; the simulated test shows what G and F can learn, the real
  tests show whether it transfers. Real events are few (3 in Juelich, 14 in CroHD at 5 per m2).
* Juelich cameras are overhead in a hall, CroHD is elevated CCTV; neither is drone footage. Model A
  is emulated by noise on Juelich, real on CroHD.
