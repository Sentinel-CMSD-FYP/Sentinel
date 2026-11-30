# Report corrections (replacement sentences)

Report: `docs/F26_083_i230828_p230686_i230644.pdf` (not edited). Plain wording: "Tier 1 delivered, with the gaps listed in Table B.1".
Updated 30 Nov 2026 for decisions 0014 (speed with fp16), 0015 (latency), 0017 (per-clip tracker threshold), 0019 (supervisor approval) and 0020 (frame rates).
Speed figures are from `docs/decisions/0012-e5-speed.md`, `0014-e6-speed-protocol.md` and `0018-live-per-clip-threshold.md` (RTX 4000 Ada, DroneCrowd test clips 11, 15, 16, 17, 250 frames per stream, GPU otherwise idle). Counts: DroneCrowd test, 30 clips, 5,092 people.

**Target status (decision 0019, reported by Ahmed 2026-11-30):** the supervisor approved the tracking count-error target of **25 %** and approved night and dusk as out of scope. Whether the Phase 0 sheet itself is signed is not confirmed; do not write "signed" in the report until it is.

**Read before using the tracking number:** 16.8 % is the third look at the test split and it is not blind (the cause was found on test clips; the rule and its constant were chosen on validation). About 1 ID switch per person remains, so the count error does not show stable identities. State both in the report.

## Table B.1 (Appendix B)

| Row | Old | New |
|---|---|---|
| 3 (B) | Measured `F1 0.689 (P 0.718, R 0.662)`, Status `Reported` | Measured `F1 0.689 (P 0.718, R 0.662), threshold 0.2 chosen on validation, released weights`. Status `Met (reported; no F1 target)` |
| 4 (E) | Measured `37.9% filtered; IDF1 0.388, HOTA 0.300`, Status `Reported` | Measured `16.8% filtered (day only 16.0%; 104.5% unfiltered); IDF1 0.465, HOTA 0.361; per-clip score threshold, third look at test, not blind`. Status `Met against the approved 25% target; ID switches remain (about 1 per person)` |
| 6 (B+E speed) | Measured `4.9-5.3 on a Kaggle T4`, Status `At target` | Measured `RTX 4000 Ada, lowest stream: 1 stream 10.2 FPS (13.0 with fp16); 3 streams 4.5 (5.7 with fp16); 4 streams 3.3 (4.3 with fp16). Earlier Kaggle T4: 4.9-5.3`. Status `Met for 1 stream; met for 3 streams only with the optional fp16 mode; Gap for 4 streams` |
| 10 (latency, streams) | Measured `First single-stream check 1.4 s`, Status `Full test at Tier 2 start` | Measured `Replayed clip on one PC, RTX 4000 Ada, points and tracks, median: 1.15 s (1 stream), 1.38-1.40 s (3), 1.52-1.54 s (4); worst 2.07 s; target 3 s`. Status `Met on a replay; drone video link and network not included` |
| 2 (A) | Status `Refined in Tier 2` | Status `Gap (25.1% and 28.0% against 15%)` |

## Abstract (speed claim and "complete")
- Old: "Tier 1, perception, is complete: five models ... run in one pipeline"
- New: "Tier 1, perception, is delivered, with the gaps listed in Table B.1: five models ... run in one pipeline"
- Old: "and B with E runs at about 5 frames per second on one GPU."
- New: "and B with E runs at 10.2 frames per second for one stream on an RTX 4000 Ada (13.0 with half precision), and at 4.5 and 3.3 frames per second per stream with three and four streams at once (5.7 and 4.3 with half precision)."

## Executive Summary
- Old: "Tier 1 delivered. All five perception models are built, evaluated and integrated: ..."
- New: "Tier 1 delivered, with the gaps listed in Table B.1. All five perception models are built, evaluated and integrated: ..."
- Old: "tracking IDF1 0.388 and HOTA 0.300; ... B with E runs at about 5 frames per second on a Kaggle T4."
- New: "tracking IDF1 0.465 and HOTA 0.361, with a count error of 16.8% against the approved 25% target (on DroneCrowd; identity switches remain, about one per person); ... B with E runs at 10.2 frames per second for one stream on an RTX 4000 Ada and below 5 per stream with four streams. Density count error in sparse and moderate frames (25.1%, 28.0%) is above its 15% target. Night and dusk are out of scope."
- Old: "Next. Tier 2 starts with the full latency and multi-stream tests..."
- New: "Next. Tier 2 starts with the speed fix for four streams, a test of tracking on footage the models have not seen, and identity stability, ..."

## Section 3.7, Table 3.3
- Old: row "Head points and tracking | Done | B F1 0.689; E IDF1 0.388, HOTA 0.300"
- New: row "Head points and tracking | Done | B F1 0.689; E count error 16.8% against 25% (met), IDF1 0.465, HOTA 0.361; identity switches remain"
- Add a row: "B+E speed | Partly | 10.2 FPS for 1 stream; 4.5 (3 streams) and 3.3 (4 streams) per stream; half precision 5.7 and 4.3; target 5 FPS"
- Old (other rows): "Done" for density and "Done" for the proof of concept. New: density "Done; sparse and moderate bands are a gap (25.1%, 28.0% against 15%)".

## Section 7.5.7 (speed) and 8.1
- Old: "B with E runs at 4.9 to 5.3 frames per second per clip, at the 5 frames per second target"
- New: "On an RTX 4000 Ada, B with E runs at 10.2 frames per second for one stream (p95 10.1), meeting the 5 FPS target. With three streams the slowest stream runs at 4.5 FPS and with four at 3.3 FPS, below the target. An optional half-precision mode for Model B (F1 on validation 0.8629 against 0.8635) raises these to 13.0, 5.7 and 4.3 FPS; with it three streams meet the target and four do not. The Kaggle T4 figure of 4.9 to 5.3 FPS was measured earlier on a different GPU."
- Add: "The end-to-end latency from a frame being read to the points and tracks being available was measured on a replayed DroneCrowd clip on one PC: median 1.15 s with one stream and 1.5 s with four (worst 2.07 s), inside the 3 s target. It does not include a drone video link or network."
- Section 8.1, old: "Tier 1 is complete." New: "Tier 1 is delivered, with the gaps listed in Table B.1."

## Section 7.5.5 (tracking, optional but recommended)
- Add after the count-error table: "With the per-clip score threshold the count error (tracks seen for at least 45 frames) is 16.8% over the 30 test clips (median 11.6%; 16.0% on the 27 daytime clips), against the approved target of 25%; before it the figure was 37.9%. This is the third time the test split was scored and the result is not blind: the cause (Model B gives low scores on clips unlike its training data, so a fixed threshold of 0.35 discarded most correct heads) was found by looking at test clips, while the rule and its constant were fixed on validation. Counting every track instead gives 104.5% (about two tracks per person), so the filter matters."
- Add: "On validation, feeding the tracker every 3rd, 6th or 10th frame (8.3, 4.2 and 2.5 frames per second of video) raises the filtered count error from 6.6% to 7.9%, 11.3% and 13.5% (validation is optimistic; the result is not shown on test)."
- ID stability sentence: keep "stable by eye where B detects the people", and add "TrackEval counts 510 to 579 ID switches on clips 22 to 24 (about 2 per person; each person receives about 2 tracks), about 38% of them exchanges of an id between two people and about a quarter flips back to an earlier id (ground-truth heads are only about 7 px apart, closer than the 20 px scoring box), so identities are stable only at overview scale. Over all test clips with the per-clip threshold there are 5,120 ID switches (IoU 0.5, tracks of at least 45 frames), about one per person." Source: decisions 0013 (IM-4) and 0017.

## Conclusion (Chapter 10)
- Old: "Iteration 1 completed Tier 1."
- New: "Iteration 1 delivered Tier 1, with the gaps listed in Table B.1."
- Old: "a point tracker (IDF1 0.388, close to the best possible association on these detections, and visibly stable over 10 s)"
- New: "a point tracker (IDF1 0.465 and a count error of 16.8% against a 25% target, visibly stable over 10 s where Model B finds the people, with identity switches still present)". Note: the old phrase "close to the best possible association on these detections" came from a perfect-identity check done on the old threshold; it has not been repeated for the new one, so it is removed.
- Old: "With Tier 1 complete, FYP-2 covers ..." (Chapter 9 intro). New: "With Tier 1 delivered, FYP-2 first closes the gaps in Table B.1 (four-stream speed, sparse and moderate density, identity stability), checks tracking on footage the models have not seen, then covers ..."

## Not changed
- Validation F1 0.864 appears in the report (Section 7.5.4 threshold table). Keep it only with the sentence that the released weights saw the validation clips; the cited result is 0.689.
- Night and dusk are out of scope (decision 0019). The report may say so, and should not claim results on night footage. The three night clips stay in the test split and are included in the all-clip number.
