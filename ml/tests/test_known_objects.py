"""The ground scale config and the window rule for flow (decision 0035 section 11)."""

import numpy as np

from sentinel_ml.features import FeatureConfig
from sentinel_ml.features.window import DENSITY_ONLY, FLOW_FEATURES, REQUIRED
from sentinel_ml.geometry.known_objects import GroundScaleConfig
from sentinel_ml.pipeline.registry import CONFIGS


def test_ground_scale_config_reads():
    cfg = GroundScaleConfig.from_yaml(CONFIGS / "ground_scale.yaml")
    assert cfg.imgsz == 0 and cfg.max_imgsz == 3840 and cfg.every_s == 1.0


def test_density_only_scoring_drops_just_the_flow_features():
    assert set(REQUIRED) - set(DENSITY_ONLY) == FLOW_FEATURES
    assert "density" in DENSITY_ONLY
    assert FeatureConfig.from_yaml(CONFIGS / "risk.yaml").flow_optional
    assert not FeatureConfig().flow_optional  # off unless the config turns it on


def test_vehicles_pool_for_the_horizon_only_when_cars_are_few():
    from sentinel_ml.geometry.scale_estimate import fit_objects

    rows = np.linspace(300, 1000, 40)
    ppl = [(500, y, 500 + 0.5 * 0.05 * (y + 1500), y + 10, "person") for y in rows]
    trucks = [(0, y, 8 * 0.05 * (y + 600), y + 10, "truck") for y in np.linspace(200, 900, 12)]
    alone = fit_objects(ppl, (1920, 1080))
    pooled = fit_objects(ppl + trucks, (1920, 1080))
    assert -pooled.a / pooled.b > -alone.a / alone.b  # the trucks show a stronger perspective
