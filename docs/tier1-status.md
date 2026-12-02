# Tier 1 status (honest table)

Date: 2026-11-23, latency row updated 2026-11-26. Status is one of **Met / Gap / Not measured**. Every row has a number and a source.
Sources: report = `docs/F26_083_i230828_p230686_i230644.pdf` (Table 1.4, 7.5, B.1); log = `docs/project-log.md`;
dec = `docs/decisions/`. Where a value is not in those files it says "not found, ask Ahmed".
All DroneCrowd rows are the official test split (30 clips, 9,000 frames) unless stated.

| # | Target (Table 1.4) | Measured | Status | Source |
|---|---|---|---|---|
| 1 | A: density count error, dense (>200) <= 25% | 8.0% (fine-tuned DM-Count) | **Met** | report 7.5.6, B.1 row 1 (owner Ahmar) |
| 2 | A: sparse (<100) and moderate (100-200) <= 15% | 25.1% and 28.0% (all clips); day-only sparse 10.2% | **Gap** (owner: Ahmar) | report 7.5.6, B.1 row 2 |
| 3 | B: points within 10 px, report P / R / F1 (no numeric F1 target exists) | F1 **0.689** (P 0.718, R 0.662), thr 0.2 chosen on val, released DOT+PD weights | **Met** (reported; nothing to pass or fail) | dec/0004; log summary |
| 3a | B on validation | F1 0.864 | **Seen by released weights; do not cite as a result** | report 7.5.4 note; dec/0004 |
| 4 | E: tracking count error <= 25% with 45-frame filter (supervisor approved, reported by Ahmed 2026-11-30; signature not confirmed) | **16.8% filtered** (day only 16.0%), 104.5% unfiltered, with the per-clip score threshold C (decision 0017; DroneCrowd test, 30 clips, 5,092 people; **third look at test, not blind**; before C: 37.9%, run 2). IDF1 0.465, HOTA 0.361, 5,120 ID switches | **Met on DroneCrowd, with limits** (not blind; about 1 ID switch per person; offline filter; speed with C not measured) | decisions 0016, 0017 |
| 5 | E: IDF1 reported | IDF1 **0.465**, HOTA **0.361** (TrackEval, IoU 0.5, mean over 30 clips, tracks of at least 45 frames, per-clip score threshold, decision 0017; third look at test, not blind). Before it: 0.388 / 0.300 (run 2), 0.384 / 0.298 (run 1) | **Met** (reported; no numeric target) | log; report Table 7.5 |
| 6 | E: ID stability, trajectories visibly stable over 10 s | Stable by eye on clips 16, 22, 23, 24, 101 where B finds the people; 17, 18, 108 fail because B misses people. TrackEval counts 510, 579, 558 ID switches on clips 22 to 24 (1.8 to 2.2 per person; about 2 tracks per person). IM-4 reproduced the counts and found the 0.5 IoU threshold is not the cause | **Met by eye only; not supported by TrackEval in dense clips** (Ahmed decides the final label) | dec/0011, dec/0013 |
| 7 | B+E speed >= 5 FPS per stream, 1 stream | 10.20 FPS avg, 10.12 p95 | **Met** | dec/0012: RTX 4000 Ada, test clips, 250 frames, fp32, alone |
| 8 | B+E speed >= 5 FPS per stream, 3 and 4 concurrent streams | fp32: 3 streams lowest 4.43 avg (p95 3.59), 4 streams 3.32 (p95 2.74). With the optional fp16 mode for B: 3 streams 5.65 (p95 4.90), 4 streams 4.35 (p95 3.84). The live per-stream tracker threshold costs 0 to 4% more (decision 0018) | **Gap** (fp32; 3 streams meet 5 only with fp16 and p95 stays under 5; 4 streams miss in both; measured on RTX 4000 Ada, alone; not run with teammates' jobs; the team pipeline default is still fp32) | dec/0012, 0014, 0018 |
| 9 | End-to-end latency <= 3 s | Capture to drawn, replayed clip on one PC, headless browser: 1 stream points median 1.15 s, worst 1.67 s; 3 streams 1.38 to 1.40 s, worst 1.79 s; 4 streams 1.52 to 1.54 s, worst 2.07 s (3 runs each). 10 minute 1-stream run: no drift, but process memory grows about 31 MB per minute | **Met (replay, 1 to 4 streams)**; drone video link not included | dec/0015 |
| 10 | C: infrastructure segmentation | mask mAP50 0.778 obstructions, 0.492 walls (30 held-out images) | No numeric target found, ask Ahmed. Not scored | report 7.5.6 (owner Ahmar) |
| 11 | D: flow against head motion | recovers up to 0.88 of annotated head speed | No numeric target found, ask Ahmed. Not scored | report B.1 row 8 (owner Mahid) |
| 12 | Geometry: object of known size | 4.5 m car within 2 to 3% | No numeric target found, ask Ahmed. Not scored | report B.1 row 9 (owner Mahid) |

## Notes
- **Speed history:** the report's "4.9 to 5.3 FPS" was measured on a Kaggle T4, not on the target GPU. It is a note only; rows 7 and 8 use the RTX 4000 Ada run. Model B alone was 4.78 FPS on the T4.
- **Tracking target (approved, signature not confirmed):** the target is **25%**. Ahmed reported on 2026-11-30 that the supervisor approved it, and approved night and dusk as out of scope. Whether the Phase 0 sheet itself is signed is not confirmed. (Set 2026-11-30: it is the draft sheet's original value and the result of decision 0017 meets it; 35% was a fallback chosen after the first test result). `CLAUDE.md` used to say 25% (now reads "35% (25% stretch), pending sign-off"); the report says 35% with 25% as stretch; the Phase 0 sheet is unsigned. The note for the supervisor is `docs/supervisor-note-tracking-target.md`; the answer is still open.
- **Why E misses:** the oracle on test shows perfect association adds only 0.066 IDF1 (0.388 to 0.454), so the limit is Model B's detections (dec and log, 18 Oct). That check used the old fixed threshold; it was not repeated after the per-clip threshold (decision 0017), so do not quote it for the new numbers.
- **Rows 10 to 12:** the report's own labels ("Delivered", "Met") have no numeric target behind them in Table 1.4, so they are not given Met or Gap here.
- Latency (row 9) is a replay on one PC; it leaves out the drone video link. With 4 streams B and E process only about 1 frame in 9 to 10; tracking accuracy at that rate is not measured.
- Multi-drone, own-footage and real-world validation: none done.
