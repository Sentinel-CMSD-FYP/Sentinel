"""The training file list of the Model B fine-tune (CPU, made-up files)."""

import pytest

from sentinel_ml.localization.finetune import train_images

MANIFEST = {"train": [1, 2], "val": [3], "test": [11]}


def make(tmp_path, clips, frames=8):
    (tmp_path / "images").mkdir()
    for c in clips:
        for f in range(1, frames + 1):
            (tmp_path / "images" / f"img{c:03d}{f:03d}.jpg").touch()
    return tmp_path


def test_only_train_clips_every_nth_frame(tmp_path):
    files = train_images(MANIFEST, make(tmp_path, [1, 2, 3]), 4)
    assert [f.name for f in files] == ["img001001.jpg", "img001005.jpg", "img002001.jpg",
                                      "img002005.jpg"]


def test_a_missing_or_shared_clip_is_refused(tmp_path):
    folder = make(tmp_path, [1])
    with pytest.raises(ValueError, match="no frames"):
        train_images(MANIFEST, folder, 4)
    with pytest.raises(ValueError, match="val or test"):
        train_images({**MANIFEST, "val": [1]}, folder, 4)
