"""Module names to builders, so callers (backend, scripts) pick modules by name.

Each builder loads its model with the configs in ``ml/configs/`` and resolves relative weight
paths against the repo root, so it works from any working directory. Imports happen inside the
builders: only the modules that are asked for pull in torch or ultralytics.

To add a model, write a class that follows ``Module`` next to the model (as
``sentinel_ml.density.layer.DensityModule``) and add one builder here. A module that needs
another module's output also gets an entry in ``NEEDS``; use ``build_modules`` to build such sets.

Every built module also gets ``produced_by`` (model, weights file and short md5, sample rate,
device), which the backend writes into clip.json, and ``default_visible`` (``SHOWN``).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from sentinel_ml.pipeline.module import Module

REPO = Path(__file__).resolve().parents[4]  # ml/src/sentinel_ml/pipeline -> repo root
CONFIGS = REPO / "ml" / "configs"

logger = logging.getLogger(__name__)


def _from_repo(path: str) -> str:
    p = Path(path)
    return str(p if p.is_absolute() else REPO / p)


def _about(module: Module, model: str, every: int, device, weights: str | None = None) -> Module:
    """Note on ``module`` what produced its layer; ``weights_md5`` tells checkpoints apart."""
    info = {"model": model, "every": every, "device": str(device)}
    if weights is not None:
        with open(weights, "rb") as f:
            md5 = hashlib.file_digest(f, "md5").hexdigest()
        info.update(weights=Path(weights).name, weights_md5=md5[:12])
    module.produced_by = info
    return module


def _density(device: str | None, **overrides) -> Module:
    from sentinel_ml.density import DensityLayerConfig, DensityModule, DMCount, DMCountConfig

    cfg = DMCountConfig.from_yaml(CONFIGS / "density_dmcount.yaml")
    cfg = replace(cfg, device=device or cfg.device, **overrides)
    cfg = replace(cfg, weights=_from_repo(cfg.weights))
    model = DMCount(cfg)
    layer_cfg = DensityLayerConfig.from_yaml(CONFIGS / "density_layer.yaml")
    wide = None
    if layer_cfg.wide_weights:
        wide_path = _from_repo(layer_cfg.wide_weights)
        if Path(wide_path).is_file():
            wide = DMCount(replace(cfg, weights=wide_path))
        else:  # the product still runs, with the DroneCrowd model alone; say so in the log
            logger.warning("density: %s missing, running without the QNRF model", wide_path)
    m = DensityModule(model, layer_cfg, wide)
    precision = "fp16" if model.half else "fp32"
    name = f"dmcount {precision}" + (f" + qnrf x{layer_cfg.wide_scale}" if wide else "")
    m = _about(m, name, m.cfg.every, model.device, cfg.weights)
    if wide is not None:
        with open(wide.config.weights, "rb") as f:
            md5 = hashlib.file_digest(f, "md5").hexdigest()
        m.produced_by.update(wide_weights=Path(wide.config.weights).name, wide_weights_md5=md5[:12],
                             wide_scale=layer_cfg.wide_scale)
    return m


def _infrastructure(device: str | None, **overrides) -> Module:
    from sentinel_ml.infrastructure import InfraConfig, InfraModel, InfraModule

    cfg = InfraConfig.from_yaml(CONFIGS / "infrastructure_yolo26.yaml")
    cfg = replace(cfg, device=device or cfg.device, **overrides)
    cfg = replace(cfg, weights=_from_repo(cfg.weights))
    model = InfraModel(cfg)
    precision = "fp16" if model.half else "fp32"
    return _about(InfraModule(model), f"yolo26s-seg {precision}", cfg.every, model._kw["device"],
                  cfg.weights)


def _flow(device: str | None, fps: float | None = None, camera: dict | None = None,
          **overrides) -> Module:
    """Flow in px per frame, or in m/s when ``camera`` (clip.json) gives altitude and FOV."""
    from sentinel_ml.flow.layer import FlowModule, load_flow_config

    cfg, farneback = load_flow_config(CONFIGS / "flow_layer.yaml")
    from sentinel_ml.features.units import uses_measured_scale

    # with a measured scale flow stays in px per frame: risk converts it row by row
    if camera and camera.get("altitude_m") is not None and not uses_measured_scale(camera):
        overrides = {"altitude_m": camera["altitude_m"], "hfov_deg": camera["hfov_deg"],
                     **overrides}
    m = FlowModule(replace(cfg, **overrides), farneback, fps)  # OpenCV on the CPU; no device
    _about(m, "farneback", m.every, "cpu")
    m.produced_by["units"] = m.units
    return m


def _points(device: str | None, **overrides) -> Module:
    import torch
    import yaml

    from sentinel_ml.localization.infer import DotDetector
    from sentinel_ml.localization.layer import PointsLayerConfig, PointsModule

    cfg = yaml.safe_load((CONFIGS / "infer_b.yaml").read_text())
    unknown = set(overrides) - set(cfg)
    if unknown:
        raise TypeError(f"unknown points model settings {sorted(unknown)}")
    cfg.update(overrides)
    for key in ("repo_dir", "checkpoint"):
        cfg[key] = _from_repo(cfg[key])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    detector = DotDetector(cfg, device)
    fill_cfg = (yaml.safe_load((CONFIGS / "points_layer.yaml").read_text()) or {}).get("fill")
    layer_cfg = PointsLayerConfig.from_yaml(CONFIGS / "points_layer.yaml")
    m = PointsModule(detector, layer_cfg, _density_fill(device, fill_cfg))
    name = "uav-dot" + (" + density fill" if m.fill is not None else "")
    return _about(m, name, m.cfg.every, detector.device, cfg["checkpoint"])


def _density_fill(device: str | None, settings: dict | None):
    """A's models for filling the zones B misses (points_layer.yaml ``fill``), or None."""
    if not settings:
        return None
    from sentinel_ml.density import DensityLayerConfig, DMCount, DMCountConfig
    from sentinel_ml.localization.fill import DensityFill, FillConfig

    cfg = DMCountConfig.from_yaml(CONFIGS / "density_dmcount.yaml")
    cfg = replace(cfg, device=device or cfg.device, weights=_from_repo(cfg.weights))
    if not Path(cfg.weights).is_file():
        logger.warning("points: %s missing, running B without the density fill", cfg.weights)
        return None
    layer_cfg = DensityLayerConfig.from_yaml(CONFIGS / "density_layer.yaml")
    wide = None
    if layer_cfg.wide_weights and Path(_from_repo(layer_cfg.wide_weights)).is_file():
        wide = DMCount(replace(cfg, weights=_from_repo(layer_cfg.wide_weights)))
    fill_cfg = FillConfig(rows=layer_cfg.rows, cols=layer_cfg.cols, **settings)
    return DensityFill(DMCount(cfg), wide, layer_cfg.wide_scale, fill_cfg)


def _model_scorers(critical: float) -> dict:
    """Models G and F, when their weights and xgboost are there; live they run beside the rule."""
    from sentinel_ml.risk import ScorerConfig, build_scorer

    out = {}
    for key in ("g", "f"):
        try:
            cfg = ScorerConfig.from_yaml(CONFIGS / f"risk_scorer_{key}.yaml")
            built = build_scorer(cfg, resolve=_from_repo, critical=critical, explain=False)
        except Exception:  # missing weights or xgboost: the model is simply not offered
            continue
        if built is not None:
            out[key] = built
    return out


def _risk(device: str | None, density: Module, flow: Module, points: Module | None = None,
          tracks: Module | None = None, fps: float | None = None, camera: dict | None = None,
          **overrides) -> Module:
    """Tier 2 risk layer (decisions 0022, 0023): reads the layers that run, builds no model.

    Density and flow are required. Points and tracks are read when they are in the set being
    built; live (``LIVE_NEEDS``, ``OPTIONAL_READS``) they are optional, so the site engine runs it
    on density and flow alone.
    """
    from sentinel_ml.features import FeatureConfig
    from sentinel_ml.risk import RuleConfig, ScorerConfig, build_scorer
    from sentinel_ml.risk.module import RiskModule

    rule = replace(RuleConfig.from_yaml(CONFIGS / "risk_score.yaml"), **overrides)
    import os

    choice = os.environ.get("SENTINEL_RISK_SCORER", "rule").lower()  # rule (shipped), g or f
    if choice not in ("rule", "g", "f"):
        raise ValueError(f"SENTINEL_RISK_SCORER must be rule, g or f, not {choice!r}")
    scorer_cfg = ScorerConfig.from_yaml(
        CONFIGS / ("risk_scorer.yaml" if choice == "rule" else f"risk_scorer_{choice}.yaml"))
    scorer = build_scorer(scorer_cfg, resolve=_from_repo, critical=rule.critical_density)
    if scorer is not None and scorer_cfg.threshold is not None:
        rule = replace(rule, threshold=scorer_cfg.threshold)
    extras = _model_scorers(rule.critical_density) if scorer is None else {}
    m = RiskModule(density, flow, points, tracks, FeatureConfig.from_yaml(CONFIGS / "risk.yaml"),
                   rule, fps, camera, scorer, extras=extras)  # pure numpy; no device
    weights = _from_repo(scorer_cfg.weights) if scorer is not None else None
    return _about(m, f"risk ({m.scorer_name}, decision 0023)", m.cfg.every, "cpu", weights)


def _tracks(device: str | None, points: Module, fps: float | None, **overrides) -> Module:
    import yaml

    from sentinel_ml.tracking.layer import TracksLayerConfig, TracksModule
    from sentinel_ml.tracking.tracker import TrackerConfig

    cfg = yaml.safe_load((CONFIGS / "tracker_e2_candidate.yaml").read_text())["tracker"]
    tracker = replace(TrackerConfig(**cfg), **overrides)  # pure numpy; no device
    m = TracksModule(points, tracker, TracksLayerConfig.from_yaml(CONFIGS / "tracks_layer.yaml"),
                     fps)
    return _about(m, "point tracker (tracker_e2_candidate)", points.cfg.every, "cpu")


BUILDERS: dict[str, Callable[..., Module]] = {
    "density": _density,
    "flow": _flow,
    "infrastructure": _infrastructure,
    "points": _points,
    "risk": _risk,
    "tracks": _tracks,
}
# passed to the builder by name
NEEDS: dict[str, tuple[str, ...]] = {"tracks": ("points",),
                                     "risk": ("density", "flow", "points", "tracks")}
# Live (``build_modules(live=True)``) risk needs only these two, so the site engine can run it
# without B and E. It reads the optional ones only when they are among the requested modules,
# and then they are built first. Its layer says what it was scored with (``count_rule``).
LIVE_NEEDS: dict[str, tuple[str, ...]] = {"risk": ("density", "flow")}
OPTIONAL_READS: dict[str, tuple[str, ...]] = {"risk": ("points", "tracks")}
USES_FPS = {"flow", "risk", "tracks"}  # builders that take the clip's fps
USES_CAMERA = {"flow", "risk"}  # builders that take the clip.json "camera" block (altitude, FOV)
# Layers switched on when a clip opens. Points stay off (tracks already mark the people) and so
# does flow (on DroneCrowd people barely move, so its arrows are mostly noise there).
SHOWN = {"density", "infrastructure", "tracks"}  # risk stays off: it is not validated
# Modules the live scheduler cannot run (none today: risk waits for its inputs live).
OFFLINE_ONLY: set[str] = set()


def available() -> list[str]:
    return sorted(BUILDERS)


def build_modules(names: list[str], device: str | None = None, fps: float | None = None,
                  errors: dict[str, str] | None = None,
                  camera: dict | None = None, live: bool = False) -> list[Module]:
    """The modules called ``names`` plus the ones they need, each built once.

    A needed module comes before the module that needs it (``run_clip`` checks this), and is
    added even if not asked for, so asking for ``tracks`` also gives the ``points`` layer, and
    ``risk`` gives the whole chain (density, flow, points, tracks). With ``live`` a module in
    ``LIVE_NEEDS`` needs only those and reads the ``OPTIONAL_READS`` that were asked for: live
    ``risk`` on density and flow counts with A alone, with ``points`` and ``tracks`` named too it
    scores with B and stop and go.
    ``fps`` is the clip's frame rate, passed to the builders in ``USES_FPS``, and ``camera``
    the clip.json ``camera`` block (``altitude_m``, ``hfov_deg``), passed to ``USES_CAMERA``.

    Without ``errors`` a builder's exception (missing weights, missing package) is raised. With
    it, that module and the ones needing it are left out and ``errors[name]`` says why. An
    unknown name always raises.
    """
    built: dict[str, Module] = {}
    failed: dict[str, str] = {}

    def add(name: str) -> None:
        if name in built or name in failed:
            return
        if name not in BUILDERS:
            raise KeyError(f"unknown module {name!r}; available: {', '.join(available())}")
        needs = (LIVE_NEEDS if live and name in LIVE_NEEDS else NEEDS).get(name, ())
        for dep in needs:
            add(dep)
        lost = [dep for dep in needs if dep in failed]
        if lost:
            failed[name] = f"needs {lost}, which failed"
            return
        kwargs = {dep: built[dep] for dep in needs}
        optional = OPTIONAL_READS.get(name, ()) if live else ()
        for dep in optional:  # the ones asked for are built before this module
            if dep in names:
                add(dep)
        kwargs.update({dep: built[dep] for dep in optional if dep in built})
        if name in USES_FPS:
            kwargs["fps"] = fps
        if name in USES_CAMERA:
            kwargs["camera"] = camera
        try:
            built[name] = _shown(name, BUILDERS[name](device, **kwargs))
        except Exception as e:
            if errors is None:
                raise
            logger.exception("module %r could not be built", name)
            failed[name] = f"build failed: {type(e).__name__}: {e}"

    for name in names:
        add(name)
    if errors is not None:
        errors.update(failed)
    return list(built.values())


def build_module(name: str, device: str | None = None, **overrides) -> Module:
    """The module called ``name``; ``device`` ("cpu", "cuda") overrides its config.

    ``overrides`` replace fields of the model config, e.g. ``weights="/kaggle/input/.../best.pth"``
    or ``half=False`` (an unknown field raises TypeError). A module listed in ``NEEDS`` also
    takes those modules (and ``fps`` if in ``USES_FPS``) here, e.g.
    ``build_module("tracks", points=points_module, fps=25.0)``.
    """
    if name not in BUILDERS:
        raise KeyError(f"unknown module {name!r}; available: {', '.join(available())}")
    return _shown(name, BUILDERS[name](device, **overrides))


def _shown(name: str, module: Module) -> Module:
    module.default_visible = name in SHOWN
    return module
