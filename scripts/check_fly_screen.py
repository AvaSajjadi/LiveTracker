"""A simulated filmed screen for flies. Aggression 3 (validation), first 10 minutes: each picture is shown on a tilted screen in a 1280 x 720 camera
picture, blurred, with glare and noise, then the 4 corners are stretched back, as the corner stretch does, and scored from the eyes on.
A simulation, not a real camera: real screens add moire and flicker. Compares the file itself, the mouse-shaped stretch and the right one.

Run from the repo root:  python scripts/check_fly_screen.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from etholive import model as etholive, flyvsfly as fv     # noqa: E402
from live_tracker import screen_map as sc     # noqa: E402

N = 18000
CORNERS = ((0.27, 0.10), (0.74, 0.14), (0.72, 0.90), (0.25, 0.86))


def filmed(image, rng, glare):
    w, h = 1280, 720
    big = cv2.resize(image, (640, 640), interpolation=cv2.INTER_CUBIC)
    dst = np.float32([(x * w, y * h) for x, y in CORNERS])
    m = cv2.getPerspectiveTransform(np.float32([(0, 0), (640, 0), (640, 640), (0, 640)]), dst)
    out = cv2.warpPerspective(big, m, (w, h), borderValue=(25, 25, 25))
    out = cv2.GaussianBlur(out, (0, 0), 1.5).astype(np.float32) * 0.85 + glare
    return np.clip(out + rng.normal(0, 4, out.shape), 0, 255).astype(np.uint8)


def score(b, eyes_path, frames, make, labels):
    eyes = etholive.load_eyes(eyes_path, device="mps")
    rows = []
    for f, image in enumerate(frames()):
        p = eyes.find_mice(make(image))
        if p is not None:
            rows.append(p.assign(frame=f))
    grid = pd.MultiIndex.from_product([range(N), list(fv.FLIES), list(fv.KEYPOINTS)], names=["frame", "mouse", "keypoint"])
    full = pd.concat(rows, ignore_index=True).set_index(["frame", "mouse", "keypoint"]).reindex(grid).reset_index()
    full = full.assign(session=fv.session_id(3), time_s=full["frame"] / fv.FPS)
    full["score"] = full["score"].fillna(0.0)
    found = float((full[full["keypoint"] == "thorax"]["score"] > 0).mean())
    f = b.session_features(full[["session", "mouse", "keypoint", "frame", "time_s", "x", "y", "score"]])
    m = fv.metrics(b.score_buffer(f, set(f["frame"])), labels)
    return {"flies found": found, **{k: m[k] for k in ("macro_f1", "lunge_f1", "wing_threat_f1", "tussle_f1", "hold_f1", "lunge_bout_recall", "lunge_bout_precision")}}


def main():
    path = ROOT / "models/etholive/fly.pt"
    b = etholive.load_behavior(path)
    _, labels = fv.load_movie(ROOT / "data/raw/flyvsfly/Aggression", 3)
    labels = labels[labels["frame"] < N]

    def frames():
        cap = cv2.VideoCapture(str(ROOT / "data/raw/flyvsfly/Aggression/movie3/movie3.mp4"))
        for _ in range(N):
            yield cap.read()[1]

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:720, 0:1280]
    glare = (30 * np.exp(-((xx - 800) ** 2 + (yy - 250) ** 2) / (2 * 180 ** 2)))[..., None].astype(np.float32) + 12
    cases = {"the file itself": lambda im: im,
             "filmed, stretched to 144 x 144": lambda im: sc.warp(filmed(im, rng, glare), CORNERS, sc.FRAME["fly"]),
             "filmed, stretched to 1024 x 570 (the old way)": lambda im: sc.warp(filmed(im, rng, glare), CORNERS, sc.FRAME["mouse"])}
    out = {}
    for name, make in cases.items():
        out[name] = score(b, path, frames, make, labels)
        print(pd.DataFrame(out).T.tail(1).round(3).to_string(), flush=True)
    t = pd.DataFrame(out).T
    t.to_csv(ROOT / "outputs/etholive/fly_screen_check.csv")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
