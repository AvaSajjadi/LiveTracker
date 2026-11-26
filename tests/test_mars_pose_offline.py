"""Tests for scripts/mars_pose_offline.py: the parts that need no TensorFlow (corners, boxes, keypoints, the notebook file)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from live_tracker import screen_map as sm

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mars_pose_offline", ROOT / "scripts" / "mars_pose_offline.py")
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)


def test_the_corner_text_from_the_app_is_what_the_script_reads():
    corners = ((0.23, 0.22), (0.81, 0.22), (0.81, 0.65), (0.23, 0.65))
    text = sm.corners_text(corners)
    assert text == "0.230,0.220,0.810,0.220,0.810,0.650,0.230,0.650"
    assert [v for xy in mp.parse_corners(text) for v in xy] == pytest.approx([v for xy in corners for v in xy])
    assert mp.parse_corners("") is None
    with pytest.raises(SystemExit):
        mp.parse_corners("0.1,0.2,0.3")
    with pytest.raises(SystemExit):
        mp.parse_corners("0,0,2,0,1,1,0,1")


def test_the_script_and_the_app_stretch_the_screen_the_same_way():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[120:360, 160:480] = (200, 200, 200)
    corners = ((0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75))
    a, b = mp.to_frame(image, corners), sm.warp(image, corners)
    assert a.shape == b.shape == (570, 1024, 3) and int(np.abs(a.astype(int) - b.astype(int)).max()) <= 1
    assert mp.to_frame(image, None).shape == (570, 1024, 3)






