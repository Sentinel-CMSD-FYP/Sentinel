"""The real footage report on a small made up clip with known answers (CPU, no models)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import real_footage as R  # noqa: E402


def write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def make_clip(root: Path, out: Path) -> None:
    d = root / "c1"
    n, fps = 100, 25.0
    write(d / "clip.json", {"clip_id": "c1", "name": "C 1", "fps": fps, "frame_size": [40, 20],
                            "n_frames": n, "layers": [],
                            "produced_by": {"density": {"seconds": 0.4, "every": 25},
                                            "points": {"seconds": 1.0, "every": 1},
                                            "flow": {"seconds": 0.1, "every": 25}}})
    grid = np.full((2, 4), 2.5).tolist()  # 20 people per sample
    write(d / "layers" / "density.json",
          {"frames": {str(f): {"density": grid} for f in range(0, n, 25)}})
    write(d / "layers" / "points.json",
          {"frames": {str(f): [[1.0, 1.0, 0.9]] * 10 for f in range(n)}})  # 10 points per frame
    ones = np.ones((2, 2), int).tolist()
    speed = np.full((2, 2), 0.5).tolist()
    # 3 of the 4 expected samples (0, 25, 50, 75) are present: one was withheld
    write(d / "layers" / "flow.json", {"units": "px_per_frame", "frames": {
        str(f): {"valid": ones, "speed": speed} for f in (0, 25, 50)}})
    write(out / "c1_points_e5.json", {"counts": {str(f): 12 for f in range(n)},
                                      "ms_per_frame_median": 8.0, "peak_gpu_mib": 1000.0})
    write(out / "c1_camera.json", {"samples": {str(f): {
        "shift_px_per_frame": s, "zoom_percent_per_s": 0.1, "rotation_deg_per_s": 0.0,
        "inlier_fraction": 0.9} for f, s in ((0, 0.2), (25, 0.4), (50, 3.0), (75, 2.0))}})


def test_window_jitter_is_zero_for_a_constant_count_and_positive_otherwise():
    assert R.window_jitter({f: 5 for f in range(50)}, 25.0) == 0.0
    alt = {f: (4 if f % 2 else 6) for f in range(50)}
    assert np.isclose(R.window_jitter(alt, 2.0), 1.0)  # every window holds one 4 and one 6


def test_summary_of_a_made_up_clip(tmp_path, monkeypatch):
    root, out = tmp_path / "clips", tmp_path / "out"
    make_clip(root, out)
    monkeypatch.setattr(R, "CLIPS_ROOT", root)
    s = R.summarise_clip("c1", out)
    assert s["A"]["mean"] == 20.0 and s["A"]["ms_per_sample"] == 100.0
    assert s["B_released"]["mean"] == 10.0 and s["B_released"]["ms_per_frame"] == 10.0
    assert s["B_e5"]["mean"] == 12.0
    assert s["A_over_B_released_median"] == 2.0
    assert s["A_over_B_e5_median"] == round(20 / 12, 2)
    assert s["B_e5_over_released_mean"] == 1.2
    assert s["D_flow"]["expected"] == 4 and s["D_flow"]["withheld_share"] == 0.25
    assert s["D_flow"]["median_cell_speed"] == 0.5
    assert s["camera"]["share_shift_over_1px"] == 0.5
    assert s["camera"]["shift_px_per_frame_max"] == 3.0
