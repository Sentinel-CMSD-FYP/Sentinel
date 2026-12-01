# 0028 UMN and Crowd-11: availability, licence, and what was fetched
Date: 2026-12-01   Owner: Ahmed
Context: sprint task a5 (confirm availability and licence, fetch to the shared data folder).

## UMN: fetched
- `Crowd-Activity-All.avi` from https://mha.cs.umn.edu/Movies/Crowd-Activity-All.avi to `/srv/sentinel/datasets/umn/`.
- Checked: 24,821,310 bytes (equals the server's Content-Length); OpenCV decodes 7,739 frames, 320 x 240, 30 fps (`data/manifests/umn.json`).
- Licence: the project page (https://mha.cs.umn.edu/proj_events.shtml) text that was read, its first 3,500 characters, and its links showed no licence or terms; none is stated on the UCF page that mirrors the dataset description either (https://www.crcv.ucf.edu/projects/Abnormal_Crowd/). **No stated licence is not a grant.** Used for academic evaluation only, not redistributed, cited. The supervisor should be told.
- Secondary sources describe 11 sequences in 3 scenes, each normal first and a panic at the end. The sequence boundaries have not been checked here.
- Seen in 6 sample frames: a ground-level or elevated oblique view, tens of people at most, and the red text "Abnormal Crowd Activity" burned into at least one frame at the top left.

## Consequences for the evaluation
- The burned-in text must be masked in **every** frame before flow is computed (it appears exactly when the label is positive, so it would leak the answer). The mask rectangle is to be measured on the video, applied to all frames and written into the config.
- The text is also the only ground truth inside the file. Frame labels must be read from it (or from a hand-made list checked by a person) and stored in a tracked file before any scoring.
- Not drone footage and not dense: it tests whether flow features react to panic, nothing about density or crowd crush.

## Crowd-11: not obtained
- The Kaggle page https://www.kaggle.com/datasets/angeliqueloesch/crowd-11 (metadata read through Kaggle's public API) holds about 855 KB: instructions, video lists and processing scripts, **not the videos**. Licence field: "Other (specified in description)".
- Its instructions say the dataset is composed from existing datasets (UMN, AGORASET, PETS, Hockey Fight, Movies, CUHK, WWW, WorldExpo'10, Violent-Flows) and web videos from YouTube, Getty Images and Pond5, that each source's licence must be accepted separately, and that no download script is provided for the web videos.
- Getty Images and Pond5 are commercial stock libraries; YouTube videos may have gone. A complete, licensed copy is therefore not something a script can fetch.

## Decision
- UMN is available for the flow-only experiment (a9).
- Crowd-11 stays **in scope** but is blocked on people: (1) ask the paper's authors (Dupont, Tobias, Luvison, CVPR workshops 2017) for the clips or permission; (2) otherwise request each source dataset under its own terms and record which of the listed videos can be obtained. Nothing was scraped. Until then the plan's stated fallback applies: simulation (and UMN) only.
- Proposal text that promises Crowd-11 results should not be relied on until (1) or (2) succeeds.
Alternatives & why not: downloading web videos from the lists (licences not accepted, stock footage not paid for).
Open issues: send the request to the authors (needs a person); supervisor to accept UMN without a stated licence.
