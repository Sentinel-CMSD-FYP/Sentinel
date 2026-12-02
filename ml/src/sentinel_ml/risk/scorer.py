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
    def __init__(self, model, feature_order: list[str], name: str = "G") -> None:
        self.model, self.feature_order, self.name = model, list(feature_order), name

    def __call__(self, values: dict[str, np.ndarray], valid: dict[str, np.ndarray]
                 ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        shape = next(iter(values.values())).shape
        cols = []
        for n in self.feature_order:
            if n in values and n in valid:
                cols.append(np.where(valid[n], values[n], np.nan).ravel())
            else:  # the module did not compute it at this tick (input missing): unscored
                cols.append(np.full(int(np.prod(shape)), np.nan))
        X = np.stack(cols, axis=1)
        ok = np.isfinite(X).all(axis=1)
        risk = np.full(len(X), np.nan)
        parts = {n: np.full(len(X), np.nan) for n in self.feature_order}
        if ok.any():
            risk[ok] = np.clip(np.asarray(self.model.predict(X[ok]), dtype=float), 0.0, 1.0)
            contrib = getattr(self.model, "contributions", None)
            if contrib is not None:
                c = np.asarray(contrib(X[ok]), dtype=float)
                for i, n in enumerate(self.feature_order):
                    parts[n][ok] = c[:, i]
            else:  # no attribution: spread the score evenly, so top features are not invented
                for n in self.feature_order:
                    parts[n][ok] = risk[ok] / len(self.feature_order)
        return risk.reshape(shape), {n: v.reshape(shape) for n, v in parts.items()}


class XGBModel:
    """Model G: an XGBoost booster saved by ``Booster.save_model`` (needs ``xgboost``)."""

    def __init__(self, path: str | Path) -> None:
        import xgboost as xgb

        self.xgb = xgb
        self.booster = xgb.Booster()
        self.booster.load_model(str(path))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.booster.predict(self.xgb.DMatrix(X))

    def contributions(self, X: np.ndarray) -> np.ndarray:
        return self.booster.predict(self.xgb.DMatrix(X), pred_contribs=True)[:, :-1]


def load_scorer(weights: str | Path, feature_order_json: str | Path, name: str = "G"
                ) -> ModelScorer:
    order = json.loads(Path(feature_order_json).read_text())
    if not isinstance(order, list) or not all(isinstance(n, str) for n in order):
        raise ValueError(f"{feature_order_json} must hold a JSON list of feature names")
    return ModelScorer(XGBModel(weights), order, name)


# kind -> loader(weights) returning an object with predict(X) (and optionally contributions(X)).
# Mahid's F gets its own entry when its file format is known.
MODEL_KINDS = {"xgb": XGBModel}


@dataclass(frozen=True)
class ScorerConfig:
    """``ml/configs/risk_scorer.yaml``. ``kind: rule`` (default) needs nothing else."""

    kind: str = "rule"
    weights: str | None = None
    feature_order: str | None = None  # JSON list saved with the weights
    name: str = "G"

    @classmethod
    def from_yaml(cls, path: str | Path) -> ScorerConfig:
        return cls(**(yaml.safe_load(Path(path).read_text()) or {}))

    def __post_init__(self) -> None:
        if self.kind != "rule" and self.kind not in MODEL_KINDS:
            raise ValueError(f"scorer kind {self.kind!r} is not 'rule' or one of "
                             f"{sorted(MODEL_KINDS)}")
        if self.kind != "rule" and not (self.weights and self.feature_order):
            raise ValueError(f"scorer kind {self.kind!r} needs weights and feature_order")


def build_scorer(cfg: ScorerConfig, features: tuple[str, ...] | list[str] = FEATURE_NAMES,
                 resolve=Path) -> ModelScorer | None:
    """The trained scorer named by ``cfg``, or None for the rule.

    ``resolve`` turns a config path into a real one (the registry resolves against the repo).
    Checked here, before any frame: the files exist and every feature the model was trained on
    is computed by the module (``features``), so a wrong config fails at build, not mid-clip.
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
    return ModelScorer(MODEL_KINDS[cfg.kind](weights), order, cfg.name)
