# Tier 2: how to add a feature, plug in a model, and read the risk layer

For Mahid and Ahmed. The design is in `docs/decisions/0008-tier2-design.md`, and the risk layer
format is in `docs/layers/layers.md` ("Example: the risk layer"). Code:
`ml/src/sentinel_ml/features/` and `ml/src/sentinel_ml/risk/`.

## How it fits together

```
density / flow / tracks samples (1 Hz)
  -> WindowBuffer        keeps the last W ticks on the 9 x 16 zone grid, NaN where not valid
  -> Window              what every feature function gets
  -> features            one (rows, cols) array per feature, NaN where unknown
  -> scorer              the rule today, Model G (then F) later: risk 0 to 1, plus each
                         feature's contribution
  -> risk layer          risk, flag, history, top1..3 per zone, one entry per second
```

A zone gets a score only when every layer its features read was valid for all W ticks
(the dwell rule). Any gap restarts the count for that zone.

## Write a feature

A feature is a pure function of the window. Register it with `@feature`. Give its name, the
layers it reads (`density`, `flow`, `tracks`) and its owner:

```python
# ml/src/sentinel_ml/features/flow.py   (Mahid)
import numpy as np

from sentinel_ml.features.api import feature
from sentinel_ml.features.window import Window


@feature("convergence", needs=("flow",), owner="mahid")
def convergence(w: Window) -> np.ndarray:
    """Negative divergence of the window mean flow (1 / s). Positive = people converging."""
    u, v = np.nanmean(w.u, axis=0), np.nanmean(w.v, axis=0)
    ...
    return out          # shape (w.rows, w.cols), NaN where it cannot be computed
```

Then:

1. Import the new file in `ml/src/sentinel_ml/features/__init__.py`, next to `density`, so the
   feature registers itself.
2. Add its name to `features:` in `ml/configs/risk.yaml`. The risk module then reads the layer
   it needs (`flow` here) and waits for flow's samples as well.
3. Add tests in `ml/tests/`. `ml/tests/test_risk.py` builds windows from synthetic samples
   without any model. `dsample(...)` and `build_module(...)` there are the helpers to copy.

What a feature gets (`Window`). Arrays are `(W, rows, cols)`, oldest tick first, NaN where the
layer was not valid:

| Field | Meaning |
| --- | --- |
| `density` | people per zone |
| `u`, `v`, `speed` | flow resampled to the zone grid, in `flow_units` (`px_per_frame` or `m_per_s`) |
| `tracks[i]` | `(frame_id, rows)` pairs seen between tick i-1 and tick i; rows are `[id, x, y, score]` |
| `ticks`, `dt` | frame id of each tick, seconds between ticks |
| `rows`, `cols`, `frame_size`, `zone_of(x, y)` | the grid, and which zone a pixel falls in |
| `zone_area_m2` | ground area of one zone when the clip has a camera block, else None |

Rules:

* Return `(rows, cols)`. A wrong shape raises.
* Do not read the clock, the disk or anything outside `w`. Replay and live must give the same
  numbers.
* Put the units in the docstring.
* Return NaN where the feature is unknown, never 0. NaN makes the zone unscored. A 0 would claim
  a calm zone.

## Plug in a trained model (Ahmed's G, then Mahid's F)

Deliver two files:

* the weights: for G, an XGBoost `Booster.save_model` file (`.json` or `.ubj`)
* the feature order: a JSON list of the feature names, in the column order used for training,
  for example `["density_mean", "density_trend", "density_gradient", "convergence"]`

Put them under `data/weights/risk/` and switch the `scorer:` block in `ml/configs/risk.yaml`:

```yaml
scorer:
  kind: xgb
  weights: data/weights/risk/model_g.json
  feature_order: data/weights/risk/model_g_features.json
  name: G
```

and run `pip install -e ml[risk]` (xgboost). The checks happen when the module is built, before
any frame: both files exist, and every feature in the order list is in `features:`. A wrong
feature order or a missing feature fails at once with the name of the missing feature.

Explanations: for each flagged zone, `top1..3` name the features that pushed it up most. With
XGBoost these come from `pred_contribs` (SHAP values). A model without `contributions(X)`
splits the score evenly, so top features are never made up. `clip.json` `produced_by` records
the scorer name and the weights' md5.

F's file format is not known yet. When it is, add a loader to `MODEL_KINDS` in
`ml/src/sentinel_ml/risk/scorer.py` (any object with `predict(X)`, and optionally
`contributions(X)`).

## Sample risk layer

`docs/samples/demo_fake_risk.json` is a risk layer for the fake clip
(`python docs/layers/make_sample_clip.py data/samples/demo_fake`), made from its density layer.
It uses **window 4 and critical density 0.4 / m2**, so the fake blob gets flagged. Those
settings were chosen to exercise the display, and the numbers are not results. Ticks 0 to 50
are still filling up (everything `valid` 0). From tick 75 one or two zones of the blob are
flagged, with `top1` naming the feature behind each flag.

What today's generic grid viewer does with it (checked in Chrome on 2026-11-06), as input for
the risk view (m7):

* It draws `risk` as a heatmap, and the layer and its colour bar show in the panel.
* Zones with `valid` 0 are drawn transparent. The grey "filling up" display needs the risk view
  to read `history`.
* The heatmap's top is the clip's highest risk, not 1. Pin the scale to 0 to 1 in the risk view.
* `flag`, `top1..3` and `feature_names` are not shown yet.

## Open values (not to be tuned on test)

* W (10), critical density (4 / m2) and horizon (10 s) are placeholders. They are fixed by
  decision m2 and by validation on the simulation set.
* The zone area is assumed to be 100 m2 when a clip has no camera block (all of DroneCrowd).
