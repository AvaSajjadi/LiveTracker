"""Tests for scout.py, EthoLive's first look at a video. Made-up detections and pictures."""

import json
from pathlib import Path

import cv2
import numpy as np

from live_tracker import scout


def det(x, y, score=0.9, length=20.0):
    return (score, float(x), float(y), length)


def test_the_count_is_the_largest_number_seen_often_enough():
    seen = [[det(0, 0)]] * 6 + [[det(0, 0), det(50, 50)]] * 4
    assert scout.count_of(seen)[0] == 2                                     # a second animal may arrive late
    assert scout.count_of([[det(0, 0)]] * 9 + [[det(0, 0), det(50, 50)]])[0] == 1
    assert scout.count_of([[], []])[0] == 0


def test_a_spot_that_never_moves_is_part_of_the_arena():
    rng = np.random.default_rng(0)
    seen = [[det(100, 3), det(*rng.uniform(50, 400, 2))] for _ in range(40)]
    spots = scout.fixed_spots(seen, 5.0, 40)
    assert len(spots) == 1 and np.hypot(spots[0][0] - 100, spots[0][1] - 3) < 1


def test_a_spot_at_the_edge_needs_fewer_pictures_than_one_in_the_middle():
    edge = [[det(100, 3)]] * 16 + [[]] * 24
    middle = [[det(100, 100)]] * 16 + [[]] * 24
    assert scout.fixed_spots(edge, 5.0, 40, picture=(640, 480), length=20.0)
    assert not scout.fixed_spots(middle, 5.0, 40, picture=(640, 480), length=20.0)


def write_video(path, n=45, fps=30.0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(n):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()


def test_the_clock_is_30_per_second_whatever_the_video(tmp_path):
    for fps in (60.0, 30.0, 15.0):                                         # 3 seconds of video
        path = tmp_path / f"v{int(fps)}.mp4"
        write_video(path, n=int(3 * fps), fps=fps)
        assert abs(sum(1 for _ in scout.clock(path)) - 90) <= 2


def fake_look(species, count, path):
    return lambda video, eyes=None, images=None: scout.Look(species, count, path, 60)


def test_no_behavior_model_runs_on_the_wrong_number(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(scout, "run_behavior", lambda *a: called.append("behavior") or {})
    monkeypatch.setattr(scout, "run_tracking", lambda *a: called.append("tracking") or {})
    for count, path, expected in ((0, "none", []), (3, "count only", []), (1, "tracking", ["tracking"]), (2, "behavior", ["behavior"])):
        called.clear()
        monkeypatch.setattr(scout, "look", fake_look("fly", count, path))
        summary = scout.analyze("v.mp4", tmp_path, eyes={})
        assert called == expected and summary["look"]["count"] == count
        assert json.loads((Path(tmp_path) / "summary.json").read_text())["look"]["path"] == path


def test_the_button_sets_the_grid_of_the_animal_it_sees(monkeypatch):
    shapes = {}

    def fake_detections(eyes, image, species):
        shapes[species] = image.shape[:2]
        return [(0.95, 10.0, 10.0, 20.0)] if eyes == "sure" else []

    monkeypatch.setattr(scout, "detections", fake_detections)
    monkeypatch.setattr(scout, "look", lambda video, eyes, images: scout.Look("fly", 2, "behavior", len(images)))
    picture = [np.zeros((480, 640, 3), np.uint8)]
    corners = ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9))
    r = scout.identify(picture, corners, eyes={"mouse": "unsure", "fly": "sure"})
    assert r["species"] == "fly" and r["frame"] == (144, 144) and r["count"] == 2
    assert shapes == {"fly": (144, 144), "mouse": (570, 1024)}              # each animal's eyes saw their own stretch
    r = scout.identify(picture, corners, eyes={"mouse": "unsure", "fly": "unsure"})
    assert r["species"] is None and r["frame"] is None

