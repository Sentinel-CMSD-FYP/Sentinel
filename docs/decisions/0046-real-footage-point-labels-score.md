# 0046 Real footage point labels: Model A and Model B scored against hand labelled crops

Date: 2026.12.06   Owner: Abdul Mahid   Status: result, development clips only
Context: decision 0035 had only rough counts for the 32 real footage crops (counted by Claude by eye, one annotator, `counts_claude.json`). On 2026.12.06 two team members (Mahid and Ahmar) labelled head points by hand on 13 of the crops with `eval/real_footage_labels.py`, so the models can be scored against real points for the first time.

## What was labelled
* 13 crops of 960 x 540 from the development clips: real01 (5 crops: f100, f325, f575, f800, f1025) and real02 (8 crops: f25, f125, f225, f325, f400, f500, f600, f675). 5,803 head points in total. Files: `eval/labels/real_footage/real0*_f*.json` (coordinates only, no images).
* Not labelled: real03 and real04 (held out, still without point labels), and 6 of the 8 real01 crops (every real01 crop holds 550 to 1,000 heads).
* The crops were cut from the original videos at the frame and box recorded in `crops.json`; they are byte identical to the crops the team labelled.

## How it was scored
* `python eval/real_footage_labels.py score --device cuda`, after `ingest_clip` and `run_models --modules density` for real01 and real02 (the density layer is the product's: `finetune_e4` plus the public QNRF weights at half size as a per zone maximum, decision 0035 section 8).
* Model A: the layer's count inside each crop box, against the labelled heads. Model B: the released checkpoint at its score threshold 0.2, point F1 at a 10 pixel radius with one to one matching, at the best of four input scales.
* Hardware: Kaggle Tesla T4 (the RTX 4000 Ada is no longer available). Weights checked by md5: A 725694ba, B released fcf6762a, QNRF 160a6bf5. This run measures accuracy only; no latency figure comes from it, and the latency rows of the tick list stay as measured on the 4000 Ada on 2026.12.03.
* Raw result: `eval/labels/real_footage/score_b.json`.

## Result
Model A, count against labelled heads:

| set | crops | labelled heads | A count | error | mean absolute error per crop |
|---|---|---|---|---|---|
| all 13 | 13 | 5,803 | 6,016 | 3.7% over | 46.6 |
| real01 | 5 | 3,695 | 4,006 | 8.4% over | 82.7 |
| real02 | 8 | 2,108 | 2,010 | 4.7% under | 24.0 |

The total hides larger errors in single crops. Mean absolute relative error per crop is 13.0% with the near empty crop real02_f675 left out (median 6.4%), and 19.7% with it. Largest errors: real01_f575 32% over (829 against 626), real01_f1025 15% over, real02_f125 62% under (41 against 108), real02_f675 0 against 6 people.

Model B, released checkpoint, point F1 at 10 pixels:

| set | labelled heads | points found | precision | recall | F1 |
|---|---|---|---|---|---|
| all 13 | 5,803 | 175 | 0.897 | 0.027 | 0.053 |
| real01 | 3,695 | 146 | 0.918 | 0.036 | 0.070 |
| real02 | 2,108 | 29 | 0.793 | 0.011 | 0.022 |

B is right when it marks a head (precision about 0.9) but finds about 3 percent of the people. Count error 97%.

## Reading
* A is the usable model on this footage, as 0035 found with rough counts. Against real points its total count is within 4 percent and a typical crop within about 6 to 13 percent, with a few bad crops (a sparse corner of real02 and one dense real01 crop).
* B fails on real dense footage, as 0035 sections 6 and 7 found: it misses nearly everyone at any input scale. The system already uses A for dense zones, so the product does not depend on B here; the points and tracks layers on real footage should not be trusted.
* Why B fails (what is documented, and what is only a likely cause): B was trained on DroneCrowd, high altitude clips where a person is a few pixels wide and a frame holds about 130 people (median). The real crops show large, oblique, overlapping people, 150 to 1,000 per crop. Decision 0035 section 6 tested shrinking the input to a person size on the crops and it did not help, so the failure is the look of the scene and not only the size. That a detector tuned to tiny heads on a plain top down view does not transfer to large oblique people is the likely cause; it was not separately tested.
* Caveats: these are the development clips, on which the A configuration was frozen, so the A figures are optimistic. Dense crops with 500 to 1,000 clicked heads carry their own labelling error. Two annotators labelled different crops, with no repeat check. Real03 and real04 have no point labels, so the held out figures of 0035 (counts judged by eye) are unchanged.

## Decision
* No fine tune of A or B on these labels. A is already within a few percent in total, and 13 crops from two clips are too few to fine tune and validate on, with the held out clips unlabelled. B would need a much larger labelled set of real footage.
* The rule stays as the risk scorer (0045). Model A's real footage counts are now backed by hand labels on the development clips.
* Open: label real03 and real04 points for a held out score once; label the other six real01 crops; a B fine tune if a larger labelled set exists.
