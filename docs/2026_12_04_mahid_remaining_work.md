# Mahid: remaining work, 2026.12.04

Owner: Abdul Mahid (GitHub mah1dkund1). Work happens in `repo/` on the lab PC (RTX 4000 Ada, 20 GB), branch `ahmar-tier1-and-tier2`, commits authored as Abdul Mahid. Target: Tier 2 and all GPU dependent work finished tonight (2026.12.04).

State at the start: Tier 1 about 80 percent, Tier 2 about 70 percent. Scores are in `model_scores.md`. GPU free, site backend stopped.

## 0. First step (needs a person)

1. Start the label tool on the lab PC: `python eval/real_footage_labels.py serve` (port 8765). The 32 crops and the model B prefill already exist.
2. Reach it from the laptop through a tunnel with a password (ngrok with basic auth, never an open tunnel).
3. Label all 32 crops: delete wrong dots, add every visible head, including small ones at the back. Save each crop.
4. Commit only the files in `eval/labels/real_footage/`. Never commit crops or videos.

Labelling is the only step that waits on a person. Everything in section 1 can run on the GPU meanwhile.

## 1. GPU work to run while labelling (through `infra/pc/gpu-job.sh --wait`, site backend stays stopped)

1. Models G and F: retrain with longer DroneCrowd clips and the real clips by time block (`eval/risk_dataset.py`, `eval/risk_g_f_v3.py`). Keep a model only if it beats the rule on validation, then score test once. Record in a new decision file in `docs/decisions/`.
2. Latency: end to end p95 is 1048 ms against a goal of 1000 ms with 4 streams. Find the remaining 48 ms (density model speed, tick alignment).
3. Speed: B and E run below 5 FPS with 4 streams. Measure with `benchmark_be.py` after any change.
4. Model C: barrier and gate_exit score F1 0. Needs more labelled images; collect candidates from the four real videos.

## 2. After the labels are saved (GPU)

1. Score A, B and risk against the real points. Tune on real01 and real02 only. Score real03 and real04 once on a frozen config.
2. Fine tune A and B on the real labels if validation allows. Report F1 or count error and the time cost with every change.
3. Retrain G and F with the real labels. Compare with the rule.
4. Tier 2 risk flags: report precision, recall and F1 once labels exist (tick list row 28).

## 3. Tier 2 completion checklist

* Rule scorer stays default unless G or F wins on validation and test.
* Selector on the Live map and Alerts tab checked in Chrome with G and F (not yet checked on the deployed site).
* Signatures on the Tier 2 protocol (`docs/decisions/0027` section 10).
* Simulated dataset (0027 Part A) is out of scope. Do not build it.

## 4. Rules for every change

* Tune on validation only. Score test once per frozen config.
* Tests green: ml `python -m pytest -q`, backend in `apps/backend`, web `npx vitest run` and `npm run build`.
* Numbers go into `docs/tier1_ticklist.md` and `model_scores.md`.
* No dummy data on any screen. No emojis, italics or hyphens in prose.
* No Claude or Anthropic line in any commit. Commit and push after each verified step.
