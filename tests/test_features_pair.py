"""Tests for body center, two-mouse features, tracking_ok and warnings (new file).

Keypoint names here (SYN_*) are made up for a synthetic fixture; they are not
the CalMS21 keypoints, which we take from the dataset readme once we have it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from etholive.features import (DYADIC_COLS, FEATURE_COLS, FeatureParams, body_center,
                                   compute_features, dyadic_features, frame_tracking_ok,
                                   individual_features, tracking_warning_events)
from live_tracker.formats import inject_tracking_failures, wide_to_long
from etholive.quality import flag_tracking, interpolate_short_gaps

FPS = 30.0
RAW = FeatureParams(smooth=None)
TORSO = ("SYN_neck", "SYN_hip_l", "SYN_hip_r")
# offsets from the true body center, so the torso mean is exactly the center
OFFSETS = {"SYN_nose": (30, 0), "SYN_neck": (10, 0), "SYN_hip_l": (-5, 6), "SYN_hip_r": (-5, -6)}
DEMO = Path(__file__).resolve().parents[1] / "example_pose_demo.csv"


def _mouse(cx, cy, mouse, session="SYNTHETIC_s1", keypoints=None):
    """Long table for one mouse; one point per frame unless keypoints are given."""
    n = len(cx)
    base = {"session": session, "mouse": mouse, "frame": np.arange(n), "time_s": np.arange(n) / FPS}
    if keypoints is None:
        return pd.DataFrame({**base, "x": np.asarray(cx, float), "y": np.asarray(cy, float)})
    return pd.concat([pd.DataFrame({**base, "keypoint": k, "x": np.asarray(cx, float) + OFFSETS[k][0],
                                    "y": np.asarray(cy, float) + OFFSETS[k][1]})
                      for k in keypoints], ignore_index=True)


def _pair(ax, ay, bx, by, **kw):
    return pd.concat([_mouse(ax, ay, "a", **kw), _mouse(bx, by, "b", **kw)], ignore_index=True)


# --- body center -------------------------------------------------------------









# --- dyadic --------------------------------------------------------------------













# --- tracking_ok and warnings ----------------------------------------------------

def _flagged_keypoint_pair(n=60):
    d = _pair(np.zeros(n) + np.arange(n), np.zeros(n), 200 + np.arange(n), np.zeros(n),
              keypoints=list(OFFSETS))
    return d






def test_warnings_on_injected_failures():
    demo = pd.read_csv(DEMO)
    flags = flag_tracking(wide_to_long(inject_tracking_failures(demo), session="SYNTHETIC_demo"))
    events = tracking_warning_events(flags)
    found = {(e["evidence"]["flag"], e["evidence"]["mouse"]): (e["start_s"], e["end_s"])
             for e in events}
    assert found[("missing", "b")] == pytest.approx((5.0, 6.5))
    assert found[("frozen", "a")] == pytest.approx((2.5, 3.5))
    assert [e["event_id"] for e in events] == [f"T{i}" for i in range(1, len(events) + 1)]
    assert [e["start_s"] for e in events] == sorted(e["start_s"] for e in events)
    for e in events:
        assert e["action"] == "tracking_warning" and e["session"] == "SYNTHETIC_demo"
        assert set(e) == {"event_id", "session", "rule_id", "behavior", "start_s", "end_s",
                          "confidence", "action", "researcher_answer", "evidence"}
        json.dumps(e)  # must be writable to the JSONL event log




def test_no_warnings_on_clean_data():
    flags = flag_tracking(wide_to_long(pd.read_csv(DEMO), session="SYNTHETIC_demo"))
    assert tracking_warning_events(flags) == []


# --- whole table -------------------------------------------------------------------

def test_compute_features_table():
    demo = pd.read_csv(DEMO)
    long = wide_to_long(inject_tracking_failures(demo), session="SYNTHETIC_demo")
    table = compute_features(long)
    assert len(table) == len(demo)
    expected = (["session", "frame", "time_s", "tracking_ok"]
                + [f"{c}_{m}" for m in ("a", "b") for c in FEATURE_COLS] + list(DYADIC_COLS))
    assert list(table.columns) == expected
    gap = table[table["time_s"].between(5.0, 6.49)]
    assert not gap["tracking_ok"].any()
    assert gap["speed_b"].isna().all() and gap["dist_center"].isna().all()
    assert table["tracking_ok"].iloc[:60].all()


