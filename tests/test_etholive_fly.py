"""Tests for EthoLive's fly pack: Fly vs. Fly loading, the ScopeScore fly steps, fly scores, a fly model file.

Made-up flies (SYNTHETIC) except the last test, which reads the real Fly vs. Fly files when they are on this computer.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.io import savemat

from etholive import model as etholive
from etholive import flyvsfly as fv
from live_tracker import monitor_runner as mr
from live_tracker import run_sources as rsrc
from etholive import scope_model as sm
from etholive import scopescore_fly as sf
from etholive import species as sp
from etholive.classify import feature_columns
from etholive.live_scoring import LiveScorer, LiveScoringError
from live_tracker.run_sources import lost_pose_rows

SESSION = "SYNTHETIC_fly"
DATA = Path(__file__).resolve().parents[1] / "data/raw/flyvsfly/Aggression"
MODEL_FILE = Path(__file__).resolve().parents[1] / "models/etholive/fly.pt"


def fly_rows(frame, fly, cx, cy, heading, spread=0.2, flip=False):
    d = np.array([np.cos(heading), -np.sin(heading)])
    perp = np.array([-d[1], d[0]])
    th = np.array([cx, cy])
    pts = {"head": th + 9 * d, "thorax": th, "abdomen": th - 9 * d,
           "wing_l": th - 15 * np.cos(spread) * d + 15 * np.sin(spread) * perp,
           "wing_r": th - 15 * np.cos(spread) * d - 15 * np.sin(spread) * perp}
    if flip:
        pts["head"], pts["abdomen"] = pts["abdomen"], pts["head"]
    return [{"session": SESSION, "mouse": fly, "keypoint": k, "frame": frame, "time_s": frame / fv.FPS,
             "x": float(v[0]), "y": float(v[1]), "score": 1.0} for k, v in pts.items()]


def make_flies(n, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(40, 100, size=(2, 2))
    head = rng.uniform(-np.pi, np.pi, 2)
    rows = []
    for f in range(n):
        pos = np.clip(pos + rng.normal(0, 1.0, (2, 2)), 20, 124)
        head = head + rng.normal(0, 0.1, 2)
        for j, fly in enumerate(fv.FLIES):
            rows += fly_rows(f, fly, *pos[j], head[j], spread=0.2 + 0.6 * (rng.random() < 0.1))
    return pd.DataFrame(rows)




















class FakeFlyNetwork(torch.nn.Module):
    """3 anchors at 160 x 160: fly near x=40 (0.9), fly near x=120 (0.8), a duplicate of the first (0.85)."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.centers = [40.0, 120.0, 41.0]

    def forward(self, x):
        out = torch.zeros(x.shape[0], 20, 3)
        for j, (cx, s) in enumerate(zip(self.centers, (0.9, 0.8, 0.85))):
            out[:, 0:4, j] = torch.tensor([cx, 80.0, 20.0, 10.0])
            out[:, 4, j] = s
            for k in range(5):
                out[:, 5 + 3 * k, j], out[:, 6 + 3 * k, j], out[:, 7 + 3 * k, j] = cx + k, 80.0, 0.9
        return out + self.w * 0




def test_the_pose_checker_takes_fly_points_and_still_refuses_unknown_names():
    from live_tracker import pose_model
    rows = pd.DataFrame(fly_rows(0, "a", 50, 70, 0.0) + fly_rows(0, "b", 90, 70, np.pi))[["mouse", "keypoint", "x", "y", "score"]]
    assert len(pose_model.check_output(rows)) == 10
    with pytest.raises(pose_model.PoseModelError):
        pose_model.check_output(rows.assign(keypoint="tentacle"))
    with pytest.raises(pose_model.PoseModelError):
        pose_model.check_output(rows.assign(mouse="c"))


def fly_behavior(tmp_path, poses):
    """A small untrained fly file, enough to run the live path."""
    p = sf.FlyParams()
    feats = sf.session_features(poses, p)
    cols = feature_columns(feats)
    torch.manual_seed(0)
    net = etholive.BehaviorNet(len(cols), len(sp.FLY.classes)).eval()
    info = {"name": etholive.MODEL_NAME, "n_features": len(cols), "feature_columns": cols, "species": sp.FLY.to_dict(),
            "classes": list(sp.FLY.classes), "params": {"width": 64, "dropout": 0.1}}
    etholive.save_behavior(tmp_path / "b.pt", net, sm.fit_normalizer(feats, [SESSION], cols), info)
    path = etholive.pack(tmp_path / "etholive/fly.pt", None, p.to_dict(), tmp_path / "b.pt")
    return etholive.load_behavior(path), path


def run_live(scorer, poses):
    rows = []
    for f, g in poses.groupby("frame", sort=True):
        rows += scorer.push(int(f), g)
    return rows + scorer.flush()


def test_a_live_fly_run_survives_lost_flies(tmp_path):
    poses = make_flies(120, seed=4)
    behavior, _ = fly_behavior(tmp_path, poses)
    scorer = LiveScorer(behavior, behavior.feature_columns, session=SESSION, chunk=5)
    rows = []
    for f, g in poses.groupby("frame", sort=True):
        if 40 <= f < 50:                                        # the camera source's "nothing found" rows are mouse rows
            g = lost_pose_rows(SESSION, int(f), f / fv.FPS)
        elif 60 <= f < 70:                                      # only one fly found
            g = g[g["mouse"] == "a"]
        rows += scorer.push(int(f), g)
    rows += scorer.flush()
    assert [r["frame"] for r in rows] == list(range(120))
    assert not any(r["tracking_ok"] for r in rows if 40 <= r["frame"] < 50)
    assert all(np.isfinite(r["lunge"]) for r in rows)








def test_a_run_at_another_clock_is_refused_for_flies(tmp_path):
    _, path = fly_behavior(tmp_path, make_flies(60, seed=12))
    cfg = SimpleNamespace(model=str(path.with_suffix("")), fps=200.0)
    with pytest.raises(mr.RunRefusedError, match="30 frames per second"):
        mr.build_scorer(cfg, SimpleNamespace(kind="pose", session=SESSION))


def test_only_a_fly_camera_is_measured(tmp_path):
    poses = make_flies(60, seed=7)
    _, path = fly_behavior(tmp_path, poses)
    cfg = SimpleNamespace(model=str(path.with_suffix("")), fps=30.0)
    live = mr.build_scorer(cfg, SimpleNamespace(kind="pose", live=True, session=SESSION, picture_size=(640, 480)))
    assert live.setup == "auto" and live.picture_size() == (640, 480)
    assert mr.build_scorer(cfg, SimpleNamespace(kind="pose", session=SESSION)).setup is None


def test_a_camera_source_knows_its_picture_size():
    class Capture:
        def read(self):
            return True, np.zeros((48, 64, 3), np.uint8)

        def release(self):
            pass

    source = rsrc.CameraSource(Capture(), lambda image: None, session=SESSION, now_fn=iter(range(100)).__next__)
    source.read()
    assert source.picture_size == (64, 48)
















def test_a_filmed_fly_chamber_keeps_its_square_shape():
    from live_tracker import screen_map as sc
    picture = np.zeros((480, 640, 3), np.uint8)
    seen = []
    pose = sc.with_screen(lambda image: seen.append(image.shape), sc.DEFAULT_CORNERS, sc.FRAME["fly"])
    pose(picture)
    sc.with_screen(lambda image: seen.append(image.shape), sc.DEFAULT_CORNERS)(picture)
    assert seen == [(144, 144, 3), (570, 1024, 3)]


