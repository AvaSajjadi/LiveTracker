"""Tests for the scope model: animal packs, the added ScopeScore methods, model B inside the file, one file per animal.

Made-up poses (SYNTHETIC session) and an untrained head: only behavior and equality matter here, not accuracy.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from live_tracker import monitor_runner as mr
from live_tracker import pose_model
from live_tracker import run_control as rc
from live_tracker import run_sources as rsrc
from etholive import scope_model as sm
from etholive import scopescore_mouse as sc
from etholive import species as sp
from etholive.calms21 import FPS, KEYPOINTS
from etholive.classify import feature_columns
from etholive.live_scoring import LiveScorer
from pose_fixtures import SESSION, features_of, make_poses, tiny_model

ALL_ON = sc.ScopeParams(swap_fix=True, geometry=True, keypoint_smoothing=True)


def straight_mouse(frames=3, swap_at=None):
    """Mouse a lies along +x (nose at the right), mouse b sits 100 px in front of it."""
    along = {"nose": 40, "left_ear": 30, "right_ear": 30, "neck": 20, "left_hip": 0, "right_hip": 0, "tail_base": -10}
    side = {"left_ear": -5, "right_ear": 5, "left_hip": -6, "right_hip": 6}
    rows = []
    for f in range(frames):
        for mouse, x0 in (("a", 300.0), ("b", 410.0)):
            for kp in KEYPOINTS:
                name = kp
                if f == swap_at and mouse == "a" and kp in ("nose", "tail_base"):
                    name = {"nose": "tail_base", "tail_base": "nose"}[kp]
                rows.append({"session": "s", "mouse": mouse, "keypoint": name, "frame": f, "time_s": f / FPS,
                             "x": x0 + along[kp], "y": 200.0 + side.get(kp, 0), "score": 0.9})
    return pd.DataFrame(rows)














@pytest.fixture(scope="module")
def world():
    poses = make_poses(300, seed=4)
    feats = sc.session_features(poses, ALL_ON)
    cols = feature_columns(feats)
    torch.manual_seed(0)
    head = sm.TemporalHead(len(cols)).eval()
    norm = sm.fit_normalizer(feats, [SESSION], cols)
    info = {"name": sm.MODEL_NAME, "n_features": len(cols), "feature_columns": cols, "species": sp.MOUSE.to_dict(),
            "classes": list(sp.MOUSE.classes), "params": {"width": 64, "dropout": 0.1}}
    model, bcols = tiny_model(features_of(poses))
    part = {"feature_columns": bcols, "classes": ["attack", "investigation", "mount", "other"],
            "median": model[0].statistics_, "mean": model[1].mean_, "scale": model[1].scale_,
            "coef": model[-1].coef_, "intercept": model[-1].intercept_}
    return poses, feats, cols, head, norm, info, part


def one_file(tmp_path, world):
    _, _, _, head, norm, info, part = world
    head_path = tmp_path / "head.pt"
    sm.save_head(head_path, head, norm, info)
    weights = tmp_path / "pose.pt"
    weights.write_bytes(b"not really weights")
    return sm.pack(tmp_path / sm.MODEL_DIR / "mouse.pt", head_path, weights,
                   {"imgsz": [384, 640], "conf": 0.15, "hold": 3, "device": "mps"},
                   methods=ALL_ON.to_dict(), model_b=part, model_b_weight=0.3)




def test_the_pose_backend_reads_the_weights_out_of_the_one_file(tmp_path, world, monkeypatch):
    path = one_file(tmp_path, world)
    seen = {}
    from etholive import pose_backends
    monkeypatch.setattr(pose_backends, "yolo_factory", lambda s, root: seen.update(s) or (lambda image: None))
    settings = tmp_path / "pose.json"
    settings.write_text(json.dumps({"backend": "scope", "file": str(path), "device": "cpu"}))
    function, reason = pose_model.load(root=tmp_path, env={pose_model.CONFIG_ENV: str(settings)})
    assert reason is None and function is not None
    assert seen["hold"] == 3 and seen["device"] == "cpu" and open(seen["weights"], "rb").read() == b"not really weights"




def test_a_run_uses_the_scope_model_and_model_b_is_the_fallback(tmp_path, world):
    assert rc.scoring_model(tmp_path) == rc.MODEL_B
    one_file(tmp_path, world)
    assert rc.scoring_model(tmp_path) == rc.ETHOLIVE
    cfg = mr.RunConfig(run_dir=str(tmp_path / "run"), schedule={}, rules=[], source={}, model=rc.ETHOLIVE)
    scorer = mr.build_scorer(cfg, rsrc.KeypointFileSource(make_poses(5), SESSION), root=tmp_path)
    assert isinstance(scorer.model, sm.BehaviorScorer) and scorer.model.model_b_weight == 0.3


