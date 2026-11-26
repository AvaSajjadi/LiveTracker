"""Tests for assay.py, on made-up clips of dark dots on a bright tube."""

import cv2
import numpy as np
import pandas as pd
import pytest

from live_tracker import assay


def clip(path, n=30, flies=((10, 80, 0, -2), (30, 80, 0, -2), (50, 90, 0, 0))):
    """64 x 100 picture, one tube, dots that climb (dy = -2 per frame) or stay low and shift a little."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 100))
    for f in range(n):
        im = np.full((100, 64, 3), 220, np.uint8)
        for x, y, dx, dy in flies:
            cv2.circle(im, (x + (f % 3) * 4 * (dy == 0), y + f * dy), 3, (20, 20, 20), -1)
        w.write(im)
    w.release()


def plan(**kw):
    return assay.ClimbPlan(**{**dict(region=(0, 0, 64, 100), vials=1, px_per_cm=10, line_cm=5, seconds=29 / 30, fps=30.0), **kw})


def test_flies_above_the_line_are_counted_at_the_end(tmp_path):
    clip(tmp_path / "c.mp4")
    r = assay.run_climb(tmp_path / "c.mp4", plan())["vials"][0]
    assert r["above_at_end"] == 2 and r["flies_seen"] == 3 and r["first_above_s"] is not None


def test_a_higher_line_counts_fewer(tmp_path):
    clip(tmp_path / "c.mp4")
    assert assay.run_climb(tmp_path / "c.mp4", plan(line_cm=9.9))["vials"][0]["above_at_end"] == 0


def test_a_blob_of_two_flies_counts_two_and_a_huge_one_none():
    p = plan()
    two = assay.flies_in(np.array([[5.0, 5.0, 20.0], [9.0, 9.0, 41.0], [1.0, 1.0, 900.0]]), p, 20.0)
    assert len(two) == 3


def test_a_change_of_light_is_not_a_fly():
    p = plan(min_area=4)
    scene = np.full((100, 64), 200, np.int16)
    assert len(assay.blobs(np.full((100, 64), 150, np.uint8), scene, p)) == 0


def test_a_faint_patch_of_changing_light_is_not_a_fly():
    p = plan(min_area=4)
    scene = np.full((100, 64), 200, np.int16)
    gray = np.full((100, 64), 200, np.uint8)
    gray[10:40, 10:40] = 170                                   # a 30 px patch 30 levels darker: flicker, not a fly
    gray[70:74, 30:36] = 60                                    # a real fly, 140 levels darker
    found, _ = assay.dark_enough([assay.blobs(gray, scene, p)], p)
    assert len(found[0]) == 1 and found[0][0][1] > 60


def test_a_speck_much_smaller_than_a_fly_is_dropped():
    found = np.array([[5.0, 5.0, 20.0], [9.0, 9.0, 6.0]])
    assert len(assay.flies_in(found, plan(), 20.0)) == 1


def test_a_shaken_frame_is_lined_up_again():
    base = np.full((80, 80), 200, np.uint8)
    base[30:50, 20:60] = 40
    shaken = np.roll(base, 3, axis=1)
    out = assay.steady_frames([base, base, shaken])
    assert np.abs(out[2].astype(int) - base.astype(int))[:, 5:75].mean() < 3


def arena_clip(path, dark=True, n=60):
    """A mouse-sized blob that walks left to right across a 200 x 100 picture, in and out of the middle."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (200, 100))
    for f in range(n):
        im = np.full((100, 200, 3), 120, np.uint8)
        cv2.circle(im, (20 + f * 3, 50), 9, (20, 20, 20) if dark else (240, 240, 240), -1)
        w.write(im)
    w.release()


def arena_plan(**kw):
    return assay.ArenaPlan(**{**dict(zones={"centre": [(80, 0), (120, 0), (120, 100), (80, 100)]}, px_per_cm=3.0, seconds=2.0, fps=30.0), **kw})


def test_one_animal_of_either_coat_is_tracked_and_timed_in_a_zone(tmp_path):
    for dark in (True, False):
        path = tmp_path / f"a{dark}.mp4"
        arena_clip(path, dark)
        r, t = assay.run_arena(path, arena_plan())
        assert r["seen_share"] > 0.9
        assert abs(r["distance_cm"] - 59) < 6                              # 177 px at 3 px per cm
        z = r["zones"]["centre"]
        assert z["entries"] == 1 and abs(z["seconds"] - 40 / 3 / 30) < 0.15


def test_a_graze_of_the_border_is_not_an_entry():
    assert assay.visits(np.array([0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0]), 3) == [(5, 11)]


def test_a_point_is_in_or_out_of_a_zone():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert assay.inside(np.array([[5.0, 5.0], [20.0, 5.0], [np.nan, np.nan]]), square).tolist() == [True, False, False]


def test_alternation_counts_runs_of_all_different_arms():
    assert assay.alternation(list("ABCABC")) == (100.0, 4)
    assert assay.alternation(list("BCACAB"))[0] == 50.0                    # BCA, CAC, ACA, CAB
    assert assay.alternation(list("AB")) == (None, 0)


def test_zone_sequence_keeps_order_and_drops_repeats():
    p = assay.ArenaPlan(zones={"left": [(0, 0), (10, 0), (10, 10), (0, 10)], "right": [(20, 0), (30, 0), (30, 10), (20, 10)]}, px_per_cm=1, seconds=1, fps=10)
    xs = [5] * 3 + [15] * 2 + [25] * 3 + [15] * 2 + [5] * 3 + [15] + [5] * 3
    t = pd.DataFrame({"x": np.array(xs, float), "y": 5.0})
    assert assay.zone_sequence(t, p) == ["left", "right", "left"]


def test_a_still_period_needs_both_low_speed_and_enough_time():
    p = assay.ArenaPlan(zones={}, px_per_cm=1, seconds=1, fps=10, smooth_frames=1)
    x = np.r_[np.arange(0, 200, 10.0), np.full(30, 200.0), 200 + np.arange(0, 100, 10.0), np.full(5, 300.0)]
    t = pd.DataFrame({"x": x, "y": 0.0})
    assert [round(a, 1) for a, _ in assay.still_periods(t, p, 5.0, 2.0)] == [2.1]


def test_a_choice_index_is_clear_about_who_did_not_choose():
    assert assay.choice_index(30, 10) == 0.5
    assert assay.choice_index(30, 10, others=40, count_others=True) == 0.25
    assert assay.choice_index(0, 0) is None


def test_a_file_without_the_column_is_refused(tmp_path):
    (tmp_path / "t.csv").write_text("vial,alive\n1,8\n")
    assert list(assay.load_table(tmp_path / "t.csv", {"tube": "vial", "count": "alive"}).columns) == ["tube", "count"]
    with pytest.raises(ValueError, match="no column"):
        assay.load_table(tmp_path / "t.csv", {"count": "dead"})

