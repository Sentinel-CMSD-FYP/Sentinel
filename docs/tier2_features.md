# Tier 2: how the risk layer is built, how to plug in a model, how to read it

For Mahid and Ahmed. The design is in decisions 0022 and 0023 (features, timing, rule), 0027 (the
evaluation protocol) and 0029 (stop and go); `docs/decisions/0008-tier2-design.md` is the first
design and says which parts these replaced. The layer format is in `docs/layers/layers.md`
("Example: the risk layer"). Code: `ml/src/sentinel_ml/features/` (timing, units, zone maths, the
window and the engine) and `ml/src/sentinel_ml/risk/` (rule, persistence, module, alerts, scorer).

## How it fits together

```
density, flow (and points, tracks when they run), one sample per tick
  -> FeatureEngine      features per zone in metres and seconds, each with its own valid mask
  -> WindowBuffer       the last window_ticks ticks; a zone is scored only when all required
                        features were valid in every one of them
  -> scorer             the rule of risk_score.yaml (density over the critical density), or a
                        trained model named in risk_scorer.yaml
  -> AlertPersistence   flag only after persist_ticks high ticks in a row
  -> risk layer         risk, flag, history, count_source, stop_go_valid, why_<feature>
```

A tick is frame `tick_offset + n * every` (5, 30, 55, ...). Nothing reads a sample from a later
frame. A gap in time empties the window and resets the alert count. A zone that cannot be scored
is "not enough history" (`valid` 0, drawn grey), never "low risk".

## Which inputs run

| Modules in the run | Zone counts | Stop and go |
| --- | --- | --- |
| density and flow (the live site engine) | A only (`count_rule` `a_only`) | invalid |
| plus points | A where its frame total is above 200, else B's points | invalid |
| plus points and tracks | as above | computed (optional, never blocks a score) |

`registry.build_modules(["risk"])` builds the whole chain (density, flow, points, tracks).
`build_modules(["risk"], live=True)`, used by the live streams, builds density and flow only;
naming `points` or `tracks` as well makes live risk read them (`LIVE_NEEDS`, `OPTIONAL_READS`).
Live, risk runs in its own thread and waits up to `wait_s` (1 s, the site engine drops samples older than 2 s) for a slower model's sample
before it scores with what exists.

## Settings (all starting values, none tuned, see 0022 and 0023)

* `ml/configs/risk.yaml`: grid, tick spacing, window, the assumed camera for footage without one
  (60 m, 84 degrees, labelled "assumed" in the layer), stop and go.
* `ml/configs/risk_score.yaml`: critical density 5 per m2 (Helbing and Mukerji 2012), flag
  threshold 1.0, persistence 3, convergence weight 0, and `horizon_s` 0. A `horizon_s` above 0 adds
  the density trend times that many seconds before comparing with the critical density (baseline
  B2 of decision 0027). It stays off until validation shows it earns its place.
* `ml/configs/risk_scorer.yaml`: `kind: rule`, or a trained model.

The window and persistence are chosen on validation only. A window of 10 with persistence 3 cannot
flag anything on a 300 frame clip (0027 section 9), so the 12 second demo and test clips need
their own pair, reported as such.

## Plug in a trained model (Ahmed's G, then Mahid's F)

Deliver two files:

* the weights: for G, an XGBoost `Booster.save_model` file
* the feature order: a JSON list of feature names from `FEATURE_NAMES` (`density`,
  `density_trend`, `density_gradient`, `speed_mean`, `speed_var`, `convergence`, `counter_flow`,
  `stop_go`), in the column order used for training

Put them under `data/weights/risk/` and edit `ml/configs/risk_scorer.yaml`:

```yaml
kind: xgb
weights: data/weights/risk/model_g.json
feature_order: data/weights/risk/model_g_features.json
name: G
```

and run `pip install -e ml[risk]`. The module is built with the checks done before any frame: both
files exist and every name in the order list is a feature the module computes. Columns are built
by name in the model's own order, so they cannot be swapped. A zone where any feature the model
uses is invalid is left unscored, not scored low. `why_<feature>` holds each feature's
contribution (SHAP values with XGBoost; a model without `contributions(X)` splits the score
evenly, so nothing is invented). `clip.json` `produced_by` records the scorer name and the
weights' md5. F's file format is not known yet: add a loader to `MODEL_KINDS` in
`ml/src/sentinel_ml/risk/scorer.py` (any object with `predict(X)`, optionally `contributions(X)`).

## Add a feature

Features are functions in `ml/src/sentinel_ml/features/zones.py`, called by the engine
(`engine.py`, `FeatureEngine.step`) and named in `FEATURE_NAMES` (`window.py`). To add one: write
its function (units in the docstring, a valid mask next to the values, NaN never stored in a
valid zone), put it into `step`, add its name to `FEATURE_NAMES` (the order is part of every
trained model, so it is appended, never inserted), and add tests next to
`ml/tests/test_features_zones.py`. Whether it is required for a score or optional (like stop and
go) is decided in `REQUIRED` and `OPTIONAL` in `window.py`.

## Open values (not to be tuned on test)

* Window, persistence, threshold and horizon: validation only.
* The camera for DroneCrowd is an assumption (no altitude is stated). The live site engine uses
  its own site camera, chosen so one 120 px zone is one 5 m site cell (see `docs/deploy.md`).
