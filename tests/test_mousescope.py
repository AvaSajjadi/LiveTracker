"""Tests for MouseScope: a causal head, one file that carries both parts, and the same scores live as offline.

Made-up poses (SYNTHETIC session) and an untrained head: only causality and equality matter here, not accuracy.
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from live_tracker import monitor_runner as mr
from etholive import mousescope as ms
from live_tracker import pose_model
from live_tracker import run_control as rc
from live_tracker import run_sources as rsrc
from etholive.classify import feature_columns
from etholive.live_scoring import LiveScorer
from pose_fixtures import SESSION, features_of, make_poses


@pytest.fixture(scope="module")
def world():
    feats = features_of(make_poses(300, seed=4))
    cols = feature_columns(feats)
    torch.manual_seed(0)
    head = ms.TemporalHead(len(cols)).eval()
    norm = ms.fit_normalizer(feats, [SESSION], cols)
    info = {"name": ms.MODEL_NAME, "n_features": len(cols), "feature_columns": cols,
            "params": {"width": 64, "dropout": 0.1}}
    return feats, cols, head, norm, info










def one_file(tmp_path, world):
    feats, cols, head, norm, info = world
    head_path = tmp_path / "head.pt"
    ms.save_head(head_path, head, norm, info)
    weights = tmp_path / "pose.pt"
    weights.write_bytes(b"not really weights")
    out = tmp_path / "models" / "mousescope.pt"
    out.parent.mkdir(exist_ok=True)
    return ms.pack(out, head_path, weights, {"imgsz": [384, 640], "conf": 0.15, "hold": 3, "device": "mps"})




def test_the_pose_backend_reads_the_weights_out_of_the_one_file(tmp_path, world, monkeypatch):
    path = one_file(tmp_path, world)
    seen = {}
    from etholive import pose_backends
    monkeypatch.setattr(pose_backends, "yolo_factory", lambda s, root: seen.update(s) or (lambda image: None))
    settings = tmp_path / "pose.json"
    settings.write_text(json.dumps({"backend": "mousescope", "file": str(path), "device": "cpu"}))
    function, reason = pose_model.load(root=tmp_path, env={pose_model.CONFIG_ENV: str(settings)})
    assert reason is None and function is not None
    assert seen["conf"] == 0.15 and seen["hold"] == 3 and seen["device"] == "cpu"
    assert open(seen["weights"], "rb").read() == b"not really weights"




def test_a_run_with_the_mousescope_model_uses_its_head(tmp_path, world):
    one_file(tmp_path, world)
    cfg = mr.RunConfig(run_dir=str(tmp_path / "run"), schedule={}, rules=[], source={}, model="models/mousescope")
    scorer = mr.build_scorer(cfg, rsrc.KeypointFileSource(make_poses(5), SESSION), root=tmp_path)
    assert isinstance(scorer.model, ms.BehaviorScorer)
