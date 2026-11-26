"""Tests for EthoLive: Section 1 (Eyes) picks and maps the mice itself, Section 2 starts as Model B (frame branch), one file.

A small fake network stands in for the YOLO network, and the poses are made up (SYNTHETIC): only the logic matters here.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from live_tracker import monitor_runner as mr
from live_tracker import pose_model
from live_tracker import run_control as rc
from live_tracker import run_sources as rsrc
from etholive import scope_model as sm
from etholive import model as sn
from etholive import scopescore_mouse as sc
from etholive.calms21 import KEYPOINTS
from etholive.classify import feature_columns
from etholive.live_scoring import LiveScorer
from pose_fixtures import SESSION, features_of, make_poses, tiny_model

ANCHORS = 10


class FakeNetwork(nn.Module):
    """Anchor 2 is a black mouse (0.9), anchor 5 a white one (0.6), anchor 7 a weaker black one (0.5)."""

    def __init__(self, white=0.6):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))
        self.white = white

    def forward(self, x):
        out = torch.zeros(x.shape[0], 27, ANCHORS)
        out[:, 4, 2], out[:, 4, 7], out[:, 5, 5] = 0.9, 0.5, self.white
        for j in range(len(KEYPOINTS)):
            out[:, 6 + 3 * j, :] = 100.0 + j          # x in network pixels
            out[:, 7 + 3 * j, :] = 14.0 + 2 * j       # y: the 14-pixel top border, then 2 px per keypoint
            out[:, 8 + 3 * j, :] = 0.8
        out[:, 6, 7] = 999.0                          # the weaker black mouse is somewhere else
        return out + self.w * 0








@pytest.fixture(scope="module")
def world():
    poses = make_poses(300, seed=4)
    methods = sc.ScopeParams(swap_fix=True, geometry=True, keypoint_smoothing=True)
    feats = sc.session_features(poses, methods)
    model, bcols = tiny_model(features_of(poses))
    part = {"feature_columns": bcols, "classes": ["attack", "investigation", "mount", "other"],
            "median": model[0].statistics_, "mean": model[1].mean_, "scale": model[1].scale_,
            "coef": model[-1].coef_, "intercept": model[-1].intercept_}
    return poses, feats, methods, model, bcols, part






def one_file(tmp_path, world):
    _, feats, methods, *_ , part = world
    cols = feature_columns(feats)
    norm = sm.fit_normalizer(feats, [SESSION], cols)
    torch.manual_seed(0)
    net = sn.BehaviorNet(len(cols)).eval()
    sn.frame_branch_init(net, cols, norm, part)
    info = {"name": sn.MODEL_NAME, "n_features": len(cols), "feature_columns": cols, "species": sm.MOUSE.to_dict(),
            "classes": list(sm.MOUSE.classes), "params": {"width": 64, "dropout": 0.1}}
    sn.save_behavior(tmp_path / "behavior.pt", net, norm, info)
    return sn.pack(tmp_path / sm.MODEL_DIR / "mouse.pt", sn.Eyes(FakeNetwork()), methods.to_dict(), tmp_path / "behavior.pt")




def test_the_app_reads_section_1_through_the_pose_backend(tmp_path, world):
    path = one_file(tmp_path, world)
    settings = tmp_path / "pose.json"
    settings.write_text(json.dumps({"backend": "etholive", "file": str(path), "device": "cpu"}))
    function, reason = pose_model.load(root=tmp_path, env={pose_model.CONFIG_ENV: str(settings)})
    assert reason is None and len(function(np.zeros((570, 1024, 3), np.uint8))) == 14


def test_a_run_uses_section_2_and_live_equals_whole_session(tmp_path, world):
    poses, feats, *_ = world
    one_file(tmp_path, world)
    cfg = mr.RunConfig(run_dir=str(tmp_path / "run"), schedule={}, rules=[], source={}, model=rc.ETHOLIVE)
    scorer = mr.build_scorer(cfg, rsrc.KeypointFileSource(make_poses(5), SESSION), root=tmp_path)
    behavior = scorer.model
    assert isinstance(behavior, sn.Behavior)
    whole = behavior.score_buffer(feats, set(feats["frame"])).set_index("frame")
    live_scorer = LiveScorer(behavior, behavior.feature_columns, session=SESSION, chunk=5)
    rows = []
    for f, g in poses.groupby("frame", sort=True):
        rows += live_scorer.push(int(f), g)
    live = pd.DataFrame(rows + live_scorer.flush()).set_index("frame")
    b = ["attack", "investigation", "mount"]
    assert np.abs(live[b].to_numpy() - whole.loc[live.index, b].to_numpy()).max() < 1e-4


