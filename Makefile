# Sentinel: one place to run anything. `make` or `make help` lists every target.
#
#   make help
#   make check                              lint + all CPU tests
#   make pipeline SRC=clip.mp4 CLIP=my_clip     the whole pipeline on one video (all five models)
#   make b-infer SPLIT=val GPU=1            Model B on the GPU PC (through the team GPU lock)
#
# Variables (set on the command line, e.g. `make track SPLIT=val`):
#   SPLIT   val | test | train        (default val; test is only for final numbers)
#   DEVICE  cuda | cpu                (default cuda; used by the model commands)
#   GPU     1 = run the Python job in the GPU docker container behind infra/pc/gpu-job.sh
#           0 = run it directly with .venv (default)
#   PY      the Python to use         (default .venv/bin/python)
#   DATA_ROOT  DroneCrowd folder      (default /srv/sentinel/datasets/dronecrowd)
#
# Heavy GPU jobs share one GPU: announce them to the team first. GPU=1 takes the GPU lock.

SHELL := /bin/bash
.DEFAULT_GOAL := help

PY        ?= .venv/bin/python
SPLIT     ?= val
DEVICE    ?= cuda
GPU       ?= 0
DATA_ROOT ?= /srv/sentinel/datasets/dronecrowd
NODE_BIN  ?= $(HOME)/.local/node/bin

# Config files (override on the command line if you need another one).
INFER_CFG    ?= ml/configs/infer_b.yaml
TRACKER_CFG  ?= ml/configs/tracker_selected.yaml
TRACKER_LIVE ?= ml/configs/tracker_live_c.yaml
COUNT_CFG    ?= ml/configs/track_count_error.yaml
SWEEP_CFG    ?= ml/configs/threshold_sweep.yaml
TRACKS_CFG   ?= ml/configs/tracker.yaml
THR_CFG      ?= ml/configs/score_thr_candidates.yaml
POINTS_DIR   ?= data/outputs/points
TRACKS_DIR   ?= data/outputs/tracks

ifeq ($(GPU),1)
RUN      = env UID=$$(id -u) GID=$$(id -g) SENTINEL_DATA_DIR=$(DATA_ROOT) bash infra/pc/gpu-job.sh \
	       docker compose -p sentinel-$(USER) -f infra/ml/compose.gpu.yaml run --rm -T ml \
	       env PYTHONPATH=ml/src:eval python
ROOT_ARG =
else
RUN      = PYTHONPATH=ml/src:eval $(PY)
ROOT_ARG = $(if $(wildcard $(DATA_ROOT)),--root $(DATA_ROOT),)
endif

BACKEND_PY = $(abspath $(PY))
MANAGE     = cd apps/backend && PYTHONPATH=../../ml/src $(BACKEND_PY) manage.py
CLIPS_ROOT ?= data/samples

.PHONY: help install install-full weights weights-check lint test test-backend test-frontend check \
	    check-gpu pipeline ingest models validate demo-clips stream backend frontend backend-migrate \
	    b-infer b-sweep track count-error trackeval benchmark benchmark-live clip-failure \
	    thr-candidates thr-live-check live-rate thr-test latency gpu-status clean-outputs

help: ## Show this list
	@echo "Sentinel make targets (variables: SPLIT=$(SPLIT) DEVICE=$(DEVICE) GPU=$(GPU))"; echo
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-16s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# ---------------------------------------------------------------- setup
install: ## Create .venv and install the ml package with dev and eval extras (CPU)
	python3 -m venv .venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e "ml[dev,eval]"

install-full: ## Install everything: all five models, backend and test tools (needs torch first)
	$(PY) -m pip install -e "ml[density,infra,points,export,dev,eval]"
	$(PY) -m pip install -r apps/backend/requirements.txt pytest-django

weights: ## Download model weights that are missing (needs gh logged in)
	$(PY) eval/pipeline/fetch_weights.py

weights-check: ## Only report which weights are present
	$(PY) eval/pipeline/fetch_weights.py --check

# ---------------------------------------------------------------- checks
lint: ## ruff, same as CI
	cd ml && ../$(PY) -m ruff check .

test: ## All ml tests on the CPU (tests that need weights or data skip themselves)
	PYTHONPATH=ml/src:eval $(PY) -m pytest ml/tests -q

test-backend: ## Backend tests (includes an end-to-end run on a few frames)
	cd apps/backend && PYTHONPATH=../../ml/src $(BACKEND_PY) -m pytest -q

test-frontend: ## Frontend tests, lint and build
	cd apps/frontend && PATH=$(NODE_BIN):$$PATH npm test && PATH=$(NODE_BIN):$$PATH npm run lint \
	    && PATH=$(NODE_BIN):$$PATH npm run build

check: lint test ## Lint + ml tests (what CI runs for ml)

check-gpu: ## Smoke test of the whole system on the GPU PC (infra/pc/check_all.sh)
	bash infra/pc/check_all.sh

# ---------------------------------------------------------------- the whole pipeline
# SRC = an mp4 or a folder of numbered images; CLIP = the id the clip gets. Optional camera facts:
# ALT (metres), HFOV (degrees), MODULES (default all: density,infrastructure,points,tracks,flow).
MODULES ?= all
ingest: ## Step 1: turn SRC into the clip CLIP (ALT=, HFOV=, FPS= optional)
	@test -n "$(SRC)" -a -n "$(CLIP)" || { echo "usage: make ingest SRC=<video or folder> CLIP=<id>"; exit 2; }
	$(MANAGE) ingest_clip $(abspath $(SRC)) $(CLIP) $(if $(ALT),--altitude $(ALT)) \
	    $(if $(HFOV),--hfov $(HFOV)) $(if $(FPS),--fps $(FPS))

models: ## Step 2: run the models on CLIP (MODULES=all or e.g. points,tracks; REPLACE=1 to redo)
	@test -n "$(CLIP)" || { echo "usage: make models CLIP=<id> [MODULES=points,tracks]"; exit 2; }
	$(MANAGE) run_models $(CLIP) --modules $(MODULES) --device $(DEVICE) $(if $(REPLACE),--replace)

validate: ## Step 3: check the clip's layers against the layer contract
	@test -n "$(CLIP)" || { echo "usage: make validate CLIP=<id>"; exit 2; }
	$(PY) docs/layers/validate.py $(CLIPS_ROOT)/$(CLIP)

pipeline: ingest models validate ## Whole pipeline on one video: ingest, every model, validate

demo-clips: ## Build the four DroneCrowd demo clips (all models; needs DroneCrowd and weights)
	$(PY) eval/pipeline/build_demo_clips.py --device $(DEVICE) $(ROOT_ARG)

stream: ## Live replay of SRC through the models (run_stream; MODULES=, FPS= optional)
	@test -n "$(SRC)" || { echo "usage: make stream SRC=<file, folder, URL or webcam index>"; exit 2; }
	$(MANAGE) run_stream $(SRC) --modules $(MODULES) $(if $(FPS),--fps $(FPS))

backend-migrate: ## Create or update the backend database (once)
	$(MANAGE) migrate

backend: ## Start the backend on this machine's GPU (models run locally) at :8000
	cd apps/backend && PIPELINE_RUNNER=local PIPELINE_DEVICE=$(DEVICE) \
	    PYTHONPATH=../../ml/src $(BACKEND_PY) manage.py runserver

frontend: ## Start the dashboard at http://localhost:5173 (run `make backend` in another terminal)
	cd apps/frontend && PATH=$(NODE_BIN):$$PATH npm run dev

# ---------------------------------------------------------------- Model B (points)
b-infer: ## Model B over SPLIT, writes *_points.json (GPU=1 on the lab PC)
	$(RUN) -m sentinel_ml.localization.infer --config $(INFER_CFG) --split $(SPLIT) \
	    --device $(DEVICE) $(ROOT_ARG)

b-sweep: ## F1 vs score threshold on SPLIT (use val; test only once with a chosen threshold)
	$(RUN) eval/threshold_sweep.py --config $(SWEEP_CFG) --split $(SPLIT)

# ---------------------------------------------------------------- Model E (tracking)
track: ## Model E: *_points.json -> *_tracks.json for SPLIT (CPU is enough)
	$(RUN) -m sentinel_ml.tracking.run_tracker --config $(TRACKS_CFG) --split $(SPLIT)

count-error: ## Tracking count error per clip for SPLIT (test results are never overwritten)
	$(RUN) eval/track_count_error.py --config $(COUNT_CFG) --split $(SPLIT) \
	    --tracker-config $(TRACKER_CFG)

trackeval: ## HOTA / IDF1 with TrackEval for SPLIT (test needs ALLOW_TEST=1)
	$(RUN) eval/trackeval_eval.py --config ml/configs/trackeval.yaml --split $(SPLIT) \
	    $(if $(ALLOW_TEST),--allow-test)

benchmark: ## B+E speed, 1/3/4 streams, fixed threshold (run alone on the GPU; announce it)
	$(RUN) eval/benchmark_be.py --infer-config $(INFER_CFG) --tracker-config ml/configs/tracker_selected_e2.yaml \
	    --split test --streams 1 3 4 --frames 250 --warmup 10 --device $(DEVICE) \
	    --label $(or $(LABEL),make_fixed) $(ROOT_ARG)

benchmark-live: ## Same with the live per-stream threshold (decision 0018)
	$(RUN) eval/benchmark_be.py --infer-config $(INFER_CFG) --tracker-config $(TRACKER_LIVE) \
	    --split test --streams 1 3 4 --frames 250 --warmup 10 --device $(DEVICE) \
	    --label $(or $(LABEL),make_live_c) $(ROOT_ARG)

# ---------------------------------------------------------------- tracking count error work
clip-failure: ## Why do some clips fail? needs COUNT_CSV=<track_count_error.csv> (SPLIT=val|test)
	@test -n "$(COUNT_CSV)" || { echo "usage: make clip-failure SPLIT=test COUNT_CSV=<csv>"; exit 2; }
	$(RUN) eval/clip_failure_analysis.py --split $(SPLIT) --count-csv $(COUNT_CSV) $(ROOT_ARG)

thr-candidates: ## Val-only comparison of tracker score thresholds (decision 0016)
	$(RUN) eval/score_thr_candidates.py --config $(THR_CFG) $(ROOT_ARG)

thr-live-check: ## Val-only check of the live per-stream threshold (decision 0018)
	$(RUN) eval/score_thr_live_check.py --config $(THR_CFG) $(ROOT_ARG)

live-rate: ## Count error at slower frame rates on val (decision 0020)
	$(RUN) eval/live_rate_check.py --config $(THR_CFG) $(ROOT_ARG)

thr-test: ## The single test scoring of the chosen threshold. Refuses to overwrite; needs CONFIRM_TEST=yes
	@test "$(CONFIRM_TEST)" = yes || { echo "this scores the TEST split (once). Re-run with CONFIRM_TEST=yes"; exit 2; }
	$(RUN) eval/score_thr_test.py --config ml/configs/score_thr_test.yaml --allow-test $(ROOT_ARG)

# ---------------------------------------------------------------- latency and GPU
latency: ## Repeat the live latency runs (GPU PC; see eval/pipeline/run_latency.sh)
	bash eval/pipeline/run_latency.sh

gpu-status: ## Who is using the GPU right now, and the GPU lock holder
	@nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
	@nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
	@cat /srv/sentinel/locks/gpu.lock.info 2>/dev/null || echo "GPU lock: free"

clean-outputs: ## Delete ONLY caches (pycache, .pytest_cache, .ruff_cache); never data/outputs
	find . -name __pycache__ -not -path "./.venv/*" -not -path "*/node_modules/*" -prune -exec rm -rf {} +
	rm -rf .pytest_cache ml/.pytest_cache ml/.ruff_cache .ruff_cache
