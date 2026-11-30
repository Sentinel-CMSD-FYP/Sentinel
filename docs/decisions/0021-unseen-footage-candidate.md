# 0021 Footage the models have not seen: UP-COUNT-TRACK (candidate)
Date: 2026-11-30   Owner: Ahmed
Context: every tracking and localisation number so far comes from DroneCrowd, and the tracking result of 0017 is a third look at the test split. We need footage B and E have never seen. Criteria (CLAUDE.md): daytime, 40 to 80 m altitude, 720p to 1080p.
Decision: use UP-COUNT-TRACK (Ptak and Kraft) as the unseen-footage check, using only sequences that meet the altitude criterion, after the lighting is checked by eye. **Nothing has been run on it yet.**

## Facts read from the dataset (source: Zenodo record 13829572, version v1, 31 test sequences; small files downloaded 2026-11-30, md5 checked against the Zenodo page; data under `data/upcount_track/`, gitignored)
- **License:** CC BY-NC 4.0 (non-commercial; fine for the FYP, attribute the authors).
- **Unseen by our B:** our checkpoint was trained on DroneCrowd only (decision 0003), so these videos are new to it.
- **Altitude:** `test_gps.zip` gives one row per second: time, latitude, longitude and a fourth value of 29 to 101 per sequence, nearly constant within a sequence. I read it as altitude in metres, but the dataset pages do not say it is metres or whether it is above the ground. Treat it as unconfirmed.
- **Resolution: 4K, not 1080p.** Label coordinates reach x about 3830 and y about 2150 in 27 of 31 sequences (the rest are cropped narrower), so frames are about 3840 x 2160. The pages do not state the resolution; this is inferred from the labels. This does not meet the 720p to 1080p criterion as stored. B's network input is 1920 x 1088, so a 4K frame would be scaled by 0.5 and points scaled back; a head box of 20 x 20 px at 4K is about 10 x 10 px at 1080p. Frame rate: not stated (seqinfo has only the length).
- **Lighting:** not stated on the pages; unknown until the videos are looked at. Dusk and night are out of scope (decision 0019).
- **Labels:** MOT-style (frame, id, x, y, w, h; boxes are 20 x 20 px) and DroneCrowd-style point labels, with track IDs.
- **Size:** `test_videos.zip` is 21.2 GB (md5 cf342515931f5a6afd8c3ea18fbe6cd2); the small files are 26 MB. This PC has 351 GB free.

## Sequences inside 40 to 80 m (GPS value), with the crowd size from the labels
| seq | altitude (m) | frames | people (ids) | mean people per frame |
|---|---|---|---|---|
| 0001 | 61 | 1801 | 614 | 109 |
| 0016 | 76 | 461 | 1182 | 979 (very dense) |
| 0014 | 68 | 1741 | 115 | 36 |
| 0112 | 80 | 1161 | 164 | 64 |
| 0184 | 70 | 2541 | 228 | 37 |
| 0125 | 61 | 761 | 76 | 31 |
| 0099 | 80 | 1341 | 70 | 23 |
| 0154 | 80 | 861 | 48 | 19 |
| 0059 | 49 | 821 | 51 | 15 |
| 0046, 0048, 0050, 0062 | 48 to 50 | 461 to 1021 | 17 to 44 | 7 to 18 |
| 0007, 0146, 0159 | 60 to 78 | 841 to 2281 | 34 to 53 | 7 to 11 |
Suggested first set (medium to dense, 40 to 80 m): 0001, 0014, 0112, 0125, 0184, and 0016 as a stress case. Final choice only after looking at the first frame of each for lighting.

## Plan (nothing below has been done)
1. Ahmed downloads `test_videos.zip` (21.2 GB) and lists its contents.
2. Extract only the chosen sequences; look at one frame of each for daylight.
3. Make a 1920 x 1080 copy of each chosen video, or run B at its 1920 x 1088 input and scale points to the original frame, and say which was used.
4. Run B and E (`make pipeline`, or `make b-infer` and `make track`), score with the MOT-style labels using the same scripts and the frozen settings. Test settings are not tuned on this footage.
5. Report as "UP-COUNT-TRACK, N sequences, unseen by B, frozen settings" next to the DroneCrowd numbers.

Evidence: `data/upcount_track/` (labels and GPS), Zenodo record, the md5 sums above.
Alternatives & why not: DroneCrowd val or test (seen); VisDrone-CC (stills, no tracks); recording our own footage (best, but needs a drone and altitude and permission).
Open issues: resolution is 4K; the fourth GPS value is unconfirmed as altitude; lighting unknown; 21.2 GB download.
