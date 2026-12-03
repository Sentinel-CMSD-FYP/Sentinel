"""Plug a trained model into the risk module in place of the rule score (sprint task p8a).

A scorer is ``scorer(values, valid) -> (risk, contributions)``: ``values`` and ``valid`` are the
dicts of ``(rows, cols)`` arrays of one tick (``Tick.values``, ``Tick.valid``, names from
``sentinel_ml.features.FEATURE_NAMES``), ``risk`` is 0 to 1 with NaN where the model cannot score
a zone, ``contributions`` has one array per feature. ``ModelScorer`` wraps any trained model that
has ``predict(X)`` and optionally ``contributions(X)`` (per feature share of the score, e.g.
SHAP values of Model G). The weights file travels with the **feature order it was trained on**
(a JSON list). The columns are built by name in that order, and a name the module does not
compute raises at build, so a model can never be fed columns in the wrong order. A zone where any
feature the model uses is invalid gets NaN: it is unscored, never low.

    scorer = load_scorer("data/weights/risk/g.json", "data/weights/risk/g_features.json")
    RiskModule(density, flow, points, tracks, cfg, rule, fps, scorer=scorer)

In the pipeline ``ml/configs/risk_scorer.yaml`` picks it (``ScorerConfig``, ``build_scorer``);
``kind: rule`` keeps the rule of ``risk_score.yaml``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from sentinel_ml.features import FEATURE_NAMES


class ModelScorer:
    """A trained model as the risk scorer.

    ``scaled`` names features that are densities per m2: they are divided by ``critical`` (the
    critical density of the rule), because the model was trained on densities as a fraction of
    its label level. ``optional`` names features that may be missing in a zone (flow on a fast
    drone): they are passed to the model as NaN, which XGBoost handles, and do not unscore the
    zone. Any other missing feature leaves the zone unscored, never low.
    """

    lags = 0  # a forecaster (ForecastScorer) reads this many recent ticks of density

    def __init__(self, model, feature_order: list[str], name: str = "G", scaled=(),
                 optional=(), critical: float = 1.0, explain: bool = True) -> None:
        self.model, self.feature_order, self.name = model, list(feature_order), name
        self.explain = explain  # attribution costs 30 ms of XGBoost; live extras skip it
        self.scaled, self.optional, self.critical = set(scaled), set(optional), float(critical)

    def _columns(self, values, valid, size: int) -> tuple[np.ndarray, np.ndarray]:
        cols, need = [], []
        for n in self.feature_order:
            if n in values and n in valid:
                col = np.where(valid[n], values[n], np.nan).ravel().astype(float)
                if n in self.scaled:
                    col = col / self.critical
            else:  # the module did not compute it at this tick (input missing)
                col = np.full(size, np.nan)
            cols.append(col)
            need.append(n not in self.optional)
        X = np.stack(cols, axis=1)
        ok = np.isfinite(X[:, np.array(need)]).all(axis=1)
        return X, ok

    def _features(self, values, valid, history):
        shape = next(iter(values.values())).shape
        X, ok = self._columns(values, valid, int(np.prod(shape)))
        return X, ok, shape

    def __call__(self, values: dict[str, np.ndarray], valid: dict[str, np.ndarray],
                 history: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        X, ok, shape = self._features(values, valid, history)
        names = self.contribution_names
        risk = np.full(len(X), np.nan)
        parts = {n: np.full(len(X), np.nan) for n in self.feature_order}
        if ok.any():
            risk[ok] = np.clip(np.asarray(self.model.predict(X[ok]), dtype=float), 0.0, 1.0)
            contrib = getattr(self.model, "contributions", None) if self.explain else None
            if contrib is not None and len(names) == len(self.feature_order):
                c = np.abs(np.asarray(contrib(X[ok]), dtype=float))  # SHAP is in log odds
                share = c / np.maximum(c.sum(axis=1, keepdims=True), 1e-12)
                for i, n in enumerate(self.feature_order):  # part of the score each feature caused
                    parts[n][ok] = risk[ok] * share[:, i]
            else:  # no attribution: spread the score evenly, so top features are not invented
                for n in self.feature_order:
                    parts[n][ok] = risk[ok] / len(self.feature_order)
        return risk.reshape(shape), {n: v.reshape(shape) for n, v in parts.items()}

    @property
    def contribution_names(self) -> list[str]:
        return self.feature_order


class ForecastScorer(ModelScorer):
    """Model F: the zone's density over the last ``lags`` ticks, its trend and gradient, the flow
    features, the largest density among its 3 x 3 neighbours and the frame mean density.

    ``feature_order`` lists the engine features after the density: the order of the columns after
    the lags is ``feature_order`` (trend, gradient, then flow), then neighbour maximum and frame
    mean. ``history`` is the density of the newest ticks, oldest first, (ticks, rows, cols), NaN
    where invalid. Attribution is not available, so the score is spread evenly.
    """

    def __init__(self, model, feature_order, name="F", scaled=(), optional=(), critical=1.0,
                 lags: int = 3, explain: bool = True) -> None:
        super().__init__(model, feature_order, name, scaled, optional, critical, explain)
        self.lags = int(lags)

    @property
    def contribution_names(self) -> list[str]:
        return []

    def _features(self, values, valid, history):
        from scipy.ndimage import maximum_filter

        shape = next(iter(values.values())).shape
        size = int(np.prod(shape))
        X, ok = self._columns(values, valid, size)
        if history is None or len(history) < self.lags:
            return X, np.zeros(size, bool), shape
        hist = np.asarray(history, float)[-self.lags:][::-1] / self.critical  # newest first
        lag_cols = hist.reshape(self.lags, size).T
        cur = np.nan_to_num(hist[0], nan=0.0)
        nbr = maximum_filter(cur, size=3).reshape(size, 1)
        glob = np.full((size, 1), float(cur.mean()))
        ok = ok & np.isfinite(lag_cols).all(axis=1)
        return np.concatenate([lag_cols, X[:, 1:], nbr, glob], axis=1), ok, shape


class XGBModel:
    """Model G: an XGBoost booster saved by ``Booster.save_model`` (needs ``xgboost``)."""

    def __init__(self, path: str | Path) -> None:
        import xgboost as xgb

        self.xgb = xgb
        self.booster = xgb.Booster()
        self.booster.load_model(str(path))
        self.booster.set_param({"nthread": 1})  # 144 rows: threads cost more than they save

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.booster.inplace_predict(np.ascontiguousarray(X, dtype=np.float32))

    def contributions(self, X: np.ndarray) -> np.ndarray:
        return self.booster.predict(self.xgb.DMatrix(X), pred_contribs=True)[:, :-1]


def load_scorer(weights: str | Path, feature_order_json: str | Path, name: str = "G", **kw
                ) -> ModelScorer:
    order = json.loads(Path(feature_order_json).read_text())
    if not isinstance(order, list) or not all(isinstance(n, str) for n in order):
        raise ValueError(f"{feature_order_json} must hold a JSON list of feature names")
    return ModelScorer(XGBModel(weights), order, name, **kw)


# kind -> loader(weights) returning an object with predict(X) (and optionally contributions(X)).
MODEL_KINDS = {"xgb": XGBModel, "xgb_forecast": XGBModel}


@dataclass(frozen=True)
class ScorerConfig:
    """``ml/configs/risk_scorer.yaml``. ``kind: rule`` (default) needs nothing else.

    ``threshold`` is the alert threshold on the model's 0 to 1 score (chosen on validation); the
    rule's own threshold means "density at the critical value" and does not fit a probability.
    """

    kind: str = "rule"
    weights: str | None = None
    feature_order: str | None = None  # JSON list saved with the weights
    name: str = "G"
    scaled: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    lags: int = 3
    threshold: float | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> ScorerConfig:
        data = yaml.safe_load(Path(path).read_text()) or {}
        for k in ("scaled", "optional"):
            data[k] = tuple(data.get(k, ()))
        return cls(**data)

    def __post_init__(self) -> None:
        if self.kind != "rule" and self.kind not in MODEL_KINDS:
            raise ValueError(f"scorer kind {self.kind!r} is not 'rule' or one of "
                             f"{sorted(MODEL_KINDS)}")
        if self.kind != "rule" and not (self.weights and self.feature_order):
            raise ValueError(f"scorer kind {self.kind!r} needs weights and feature_order")
        if self.threshold is not None and not 0 < self.threshold <= 1:
            raise ValueError("the scorer threshold must be in (0, 1]")


def build_scorer(cfg: ScorerConfig, features: tuple[str, ...] | list[str] = FEATURE_NAMES,
                 resolve=Path, critical: float = 1.0, explain: bool = True) -> ModelScorer | None:
    """The trained scorer named by ``cfg``, or None for the rule.

    ``resolve`` turns a config path into a real one (the registry resolves against the repo).
    Checked here, before any frame: the files exist and every feature the model was trained on
    is computed by the module (``features``), so a wrong config fails at build, not mid-clip.
    ``critical`` is the rule's critical density, which the density features are divided by.
    """
    if cfg.kind == "rule":
        return None
    weights, order_file = Path(resolve(cfg.weights)), Path(resolve(cfg.feature_order))
    for p in (weights, order_file):
        if not p.is_file():
            raise FileNotFoundError(f"risk scorer {cfg.name}: {p} is missing")
    order = json.loads(order_file.read_text())
    if not isinstance(order, list) or not all(isinstance(n, str) for n in order):
        raise ValueError(f"{order_file} must hold a JSON list of feature names")
    missing = [n for n in order if n not in features]
    if missing:
        raise ValueError(f"model {cfg.name} was trained on {missing}, which the risk module does "
                         f"not compute (features: {list(features)})")
    unknown = [n for n in (*cfg.scaled, *cfg.optional) if n not in order]
    if unknown:
        raise ValueError(f"scaled or optional names {unknown} are not in the feature order")
    model = MODEL_KINDS[cfg.kind](weights)
    if cfg.kind == "xgb_forecast":
        return ForecastScorer(model, order, cfg.name, cfg.scaled, cfg.optional, critical,
                              cfg.lags, explain)
    return ModelScorer(model, order, cfg.name, cfg.scaled, cfg.optional, critical, explain)
