"""Plug a trained model into the risk module in place of the rule score (sprint task p8a).

A scorer is ``scorer(features, window) -> (risk, contributions)`` with ``features`` and
``contributions`` dicts of ``(rows, cols)`` arrays. ``ModelScorer`` wraps any trained model that
has ``predict(X)`` and optionally ``contributions(X)`` (per feature share of the score, e.g.
SHAP values of Model G). The weights file travels with the **feature order it was trained on**
(a JSON list); a mismatch with the features the module computes raises, so a model can never be
fed columns in the wrong order.

    scorer = load_scorer("data/weights/risk/g.json", "data/weights/risk/g_features.json")
    RiskModule(sources, cfg, scorer=scorer)

In the pipeline the ``scorer:`` block of ``ml/configs/risk.yaml`` picks it (``ScorerConfig``,
``build_scorer``); ``kind: rule`` keeps the rule.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class ModelScorer:
    def __init__(self, model, feature_order: list[str], name: str = "G") -> None:
        self.model, self.feature_order, self.name = model, list(feature_order), name

    def __call__(self, feats: dict[str, np.ndarray], w) -> tuple[np.ndarray, dict]:
        missing = [n for n in self.feature_order if n not in feats]
        if missing:
            raise ValueError(f"model {self.name} needs features {missing}, module has "
                             f"{sorted(feats)}; set them in ml/configs/risk.yaml")
        shape = next(iter(feats.values())).shape
        X = np.stack([feats[n].ravel() for n in self.feature_order], axis=1)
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
    """``scorer:`` block of ml/configs/risk.yaml. ``kind: rule`` (default) needs nothing else."""

    kind: str = "rule"
    weights: str | None = None
    feature_order: str | None = None  # JSON list saved with the weights
    name: str = "G"

    def __post_init__(self) -> None:
        if self.kind != "rule" and self.kind not in MODEL_KINDS:
            raise ValueError(f"scorer kind {self.kind!r} is not 'rule' or one of "
                             f"{sorted(MODEL_KINDS)}")
        if self.kind != "rule" and not (self.weights and self.feature_order):
            raise ValueError(f"scorer kind {self.kind!r} needs weights and feature_order")


def build_scorer(cfg: ScorerConfig, features: list[str], resolve=Path) -> ModelScorer | None:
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
        raise ValueError(f"model {cfg.name} was trained on {missing}, which risk.yaml does not "
                         f"compute (features: {features})")
    return ModelScorer(MODEL_KINDS[cfg.kind](weights), order, cfg.name)
