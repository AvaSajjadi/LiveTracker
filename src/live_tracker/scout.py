"""EthoLive's first look at a video: which animal, how many, and so which path to run (new file).

    from live_tracker import scout
    look = scout.look("video.mp4")          # Look(species="fly", count=2, ...)
    scout.analyze("video.mp4", "out/")      # looks, runs the right path, writes summary.json and a table

Every model is built for exactly two animals, so a video with another number must not reach it silently:
    0 animals    stop and say so
    1 animal     tracking only (position, speed, distance): behaviors are all about two animals
    2 animals    the full model of that species
    3 or more    the count only: the eyes keep two animals, so scores would look fine and mean nothing

How it decides, on pictures spread over the whole video (an animal can arrive late):
    species   each animal's eyes are confident on their animal and almost silent on the other
    count     the largest number seen in at least SHARE of the pictures, after dropping what is not an animal: a detection far shorter
              than the sure ones, or one that stays put in nearly every picture (a dark mark at the top of the Boy meets boy arena
              scores 0.5 to 0.6 as a fly, at 8 px long; a real one is 28)
Flies are counted at the training size: the eyes first measure the flies, as a live run does (FlyEyes.learn_size).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from etholive import model as etholive
from etholive import flyvsfly as fv

ROOT = Path(__file__).resolve().parents[2]
FILES = {"mouse": ROOT / "models/etholive/mouse.pt", "fly": ROOT / "models/etholive/fly.pt"}
CLASSES = {"mouse": 2, "fly": 1}
PICTURES = 60
SURE = 0.5                # a detection counts from this confidence
SPECIES_SURE = 0.8        # the median best detection of the right eyes (0.93 to 0.98 on real video; the wrong eyes 0.00 to 0.20)
SHARE = 0.3               # a number of animals must be seen in this share of the pictures
SHORT = 0.5               # a detection shorter than this share of the sure animals is not an animal
LOW = 0.25                # fixed spots are looked for from this score: a mark can hover around SURE
FIXED_SHARE = 0.7         # in this share of the pictures at one spot: part of the arena
EDGE_SHARE = 0.3          # the same, for a spot at the picture's edge: flies rest anywhere, but marks sit at the border
EDGE = 1.0                # the border, in animal lengths
FPS = 30.0


@dataclass
class Look:
    species: str | None
    count: int
    path: str                                  # "none", "tracking", "behavior", "count only"
    pictures: int
    counts: dict = field(default_factory=dict)  # number of animals -> share of pictures
    fixed_spots: list = field(default_factory=list)
    note: str = ""


def pictures_of(video, n=PICTURES):
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError(f"{Path(video).name} has no readable pictures")
    out = []
    for f in np.unique(np.linspace(0, total - 1, min(n, total)).astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, image = cap.read()
        if ok:
            out.append(image)
    cap.release()
    return out


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


@torch.no_grad()
def detections(eyes, image, species):
    """Every animal the eyes see in a picture, not only the two they keep: (score, x, y, length), in the picture's pixels (mice: the
    1024 x 570 frame), most certain first."""
    x, gain, left, top = eyes.prepare(image)
    raw = eyes(x[None].to(next(eyes.network.parameters()).device))[0]
    nc = CLASSES[species]
    score = raw[4:4 + nc].max(dim=0).values
    cand = raw[:, torch.argsort(score, descending=True)[:60]].cpu().numpy()
    kept, out = [], []
    conf = cand[4:4 + nc].max(axis=0)
    for j in range(cand.shape[1]):
        if conf[j] < 0.15:
            break
        if all(_iou(cand[:4, j], cand[:4, k]) < 0.3 for k in kept):
            kept.append(j)
            kp = cand[4 + nc:, j].reshape(-1, 3)
            length = float(np.hypot((kp[0, 0] - kp[2, 0]) / gain[0], (kp[0, 1] - kp[2, 1]) / gain[1]))
            out.append((float(conf[j]), float((cand[0, j] - left) / gain[0]), float((cand[1, j] - top) / gain[1]), length))
    return out


def which_animal(images, eyes):
    """(species, its median best score), or (None, best score) when neither set of eyes is sure."""
    best = {s: float(np.median([(detections(e, im, s) or [(0.0,)])[0][0] for im in images])) for s, e in eyes.items()}
    species = max(best, key=best.get)
    return (species if best[species] >= SPECIES_SURE else None), best[species]


def fit_fly_size(fly_eyes, images):
    """The eyes' size for this camera: measure the flies and rescale, as FlyEyes.learn_size does live (it settles in about 3 steps)."""
    fly_eyes.learning = False
    fly_eyes.scale = None
    if max(images[0].shape[:2]) <= max(fly_eyes.imgsz):
        return
    for _ in range(3):
        lengths = [d[3] for im in images for d in detections(fly_eyes, im, "fly") if d[0] >= SPECIES_SURE]    # fragments score lower
        if lengths:
            fly_eyes.scale = min(1.0, fv.REFERENCE_BODY_PX / float(np.median(lengths)))


def fixed_spots(seen, size, n, picture=None, length=20.0):
    """Spots with a detection in at least FIXED_SHARE of the n pictures, or EDGE_SHARE at the border of the picture (width, height).
    size: how close counts as the same spot."""
    spots = []
    points = [(x, y) for dets in seen for _, x, y, _ in dets]
    while points:
        c = np.median(np.array(points), axis=0) if len(spots) > 50 else np.array(points[0])
        near = [p for p in points if np.hypot(p[0] - c[0], p[1] - c[1]) < size]
        c = np.mean(near, axis=0)
        hits = sum(any(np.hypot(x - c[0], y - c[1]) < size for _, x, y, _ in dets) for dets in seen)
        edge = picture is not None and min(c[0], c[1], picture[0] - c[0], picture[1] - c[1]) < EDGE * length
        if hits >= (EDGE_SHARE if edge else FIXED_SHARE) * n:
            spots.append((float(c[0]), float(c[1])))
        points = [p for p in points if np.hypot(p[0] - c[0], p[1] - c[1]) >= size]
    return spots


def count_of(seen):
    """The largest number of animals seen in at least SHARE of the pictures, and the share of each number."""
    n = np.array([len(d) for d in seen])
    shares = {int(k): round(float((n == k).mean()), 3) for k in np.unique(n)}
    return max((k for k in range(int(n.max()) + 1) if (n >= k).mean() >= SHARE), default=0), shares


def look(video, eyes=None, images=None):
    images = images if images is not None else pictures_of(video)
    eyes = eyes or {s: etholive.load_eyes(p) for s, p in FILES.items()}
    species, best = which_animal(images, eyes)
    if species is None:
        return Look(None, 0, "none", len(images), note=f"no mouse or fly found (best score {best:.2f})")
    if species == "fly":
        fit_fly_size(eyes["fly"], images)
    every = [[d for d in detections(eyes[species], im, species) if d[0] >= LOW] for im in images]
    length = float(np.median([d[3] for ds in every for d in ds if d[0] >= 0.8] or [20.0]))
    spots = fixed_spots(every, 0.25 * length, len(images), (images[0].shape[1], images[0].shape[0]) if species == "fly" else None, length)
    seen = [[d for d in ds if d[0] >= SURE and d[3] >= SHORT * length
             and all(np.hypot(d[1] - x, d[2] - y) >= 0.25 * length for x, y in spots)] for ds in every]
    count, shares = count_of(seen)
    path = {0: "none", 1: "tracking", 2: "behavior"}.get(count, "count only")
    note = {"none": f"only a fixed spot, no moving {species}", "tracking": "one animal: tracking only, behaviors need two",
            "behavior": "", "count only": f"{count} animals: the model is built for two, so no behavior scores"}[path]
    return Look(species, count, path, len(images), shares, [[round(x, 1), round(y, 1)] for x, y in spots], note)


def identify(images, corners=None, eyes=None):
    """For an "identify the animal" button: a few camera pictures -> which animal, and the frame (grid) to stretch the screen to.

    With corners the shape depends on the animal, and the animal must be seen first, so the pictures are stretched each animal's way and
    shown to that animal's eyes; the confident ones win. Returns species (None when unsure), frame (width, height), count, path, note."""
    from . import screen_map
    eyes = eyes or {s: etholive.load_eyes(p) for s, p in FILES.items()}
    views = {s: [screen_map.warp(im, corners, screen_map.FRAME[s]) for im in images] if corners else list(images) for s in eyes}
    best = {s: float(np.median([(detections(e, im, s) or [(0.0,)])[0][0] for im in views[s]])) for s, e in eyes.items()}
    species = max(best, key=best.get)
    if best[species] < SPECIES_SURE:
        return {"species": None, "frame": None, "count": 0, "path": "none", "scores": best,
                "note": "no mouse or fly recognised: check the corners and the focus, or wait for the animals to come into view"}
    found = look(None, eyes, views[species])
    return {"species": species, "frame": tuple(screen_map.FRAME[species]), "count": found.count, "path": found.path, "scores": best, "note": found.note}


def clock(video):
    """(picture, frame number) at 30 per second, whatever the video's rate: the models' speeds and windows are in seconds. A picture is
    repeated or skipped to keep the clock. The rate comes from the file's header."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    raw, image, tick = -1, None, 0
    while True:
        want = int(round(tick / FPS * fps))
        if want >= total:
            break
        while raw < want:
            ok, image = cap.read()
            raw += 1
            if not ok:
                cap.release()
                return
        yield image, tick
        tick += 1
    cap.release()


def bouts(on):
    d = np.diff(np.r_[0, np.asarray(on, dtype=int), 0])
    return int((d == 1).sum())


def run_behavior(video, species, eyes, spots, out):
    """The two-animal path: picture -> eyes -> live scorer. Flies: the camera is measured (LiveScorer setup "auto")."""
    from etholive.live_scoring import LiveScorer
    behavior = etholive.load_behavior(FILES[species])
    e = eyes[species]
    size = None
    camera = {"setup": "auto", "picture_size": lambda: size} if species == "fly" else {}
    if species == "fly":
        e.learning = True          # the spots are not passed to the eyes: on Boy meets boy 3 that gave lunge 0.313, against 0.384 without
    scorer = LiveScorer(behavior, behavior.feature_columns, session="video", chunk=15, fps=FPS, **camera)
    rows, empty = [], None
    for image, frame in clock(video):
        size = (image.shape[1], image.shape[0])
        found = e.find_mice(image)
        if found is None:
            from .run_sources import lost_pose_rows
            pose = lost_pose_rows("video", frame, frame / FPS)
        else:
            pose = found.assign(session="video", frame=frame, time_s=frame / FPS)
        rows += scorer.push(frame, pose)
    rows += scorer.flush()
    if not rows:
        return {"note": "no scores: the animals were not seen together for long enough"}
    t = pd.DataFrame(rows)
    t.to_csv(out / "scores.csv", index=False)
    names = list(behavior.species.behaviors)
    p = t[names].to_numpy(float)
    call = np.asarray(names + ["other"])[np.c_[p, 1 - p.sum(axis=1)].argmax(axis=1)]
    return {"seconds_scored": len(t) / FPS, "first_scored_s": float(t["time_s"].iloc[0]),
            "tracking_ok_share": float(t["tracking_ok"].mean()),
            "behaviors": {b: {"bouts": bouts(call == b), "seconds": float((call == b).sum() / FPS)} for b in names}}


def run_tracking(video, species, eyes, spots, out):
    """The one-animal path: the surest detection in each picture, off the arena's fixed spots."""
    e = eyes[species]
    rows = []
    for image, frame in clock(video):
        ds = [d for d in detections(e, image, species) if d[0] >= SURE
              and all(np.hypot(d[1] - x, d[2] - y) >= 8 for x, y in spots)]
        rows.append({"frame": frame, "time_s": frame / FPS, "x": ds[0][1] if ds else np.nan, "y": ds[0][2] if ds else np.nan,
                     "score": ds[0][0] if ds else 0.0, "length_px": ds[0][3] if ds else np.nan})
    t = pd.DataFrame(rows)
    step = np.hypot(t["x"].diff(), t["y"].diff())
    t["speed_px_s"] = step * FPS
    t.to_csv(out / "track.csv", index=False)
    length = float(t["length_px"].median())
    return {"seconds": len(t) / FPS, "seen_share": float(t["x"].notna().mean()), "distance_px": float(step.sum()),
            "distance_body_lengths": float(step.sum() / length), "animal_length_px": length,
            "median_speed_px_s": float(t["speed_px_s"].median())}


def analyze(video, out_dir, eyes=None):
    """Look at the video, take the right path, write summary.json (and scores.csv or track.csv). Returns the summary.
    Mice are in the 1024 x 570 frame, flies in the picture's pixels."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eyes = eyes or {s: etholive.load_eyes(p) for s, p in FILES.items()}
    first = look(video, eyes)
    summary = {"video": Path(video).name, "look": asdict(first)}
    if first.path == "behavior":
        summary["result"] = run_behavior(video, first.species, eyes, first.fixed_spots, out)
    elif first.path == "tracking":
        summary["result"] = run_tracking(video, first.species, eyes, first.fixed_spots, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("--out", help="also run the right path and write the results to this folder")
    a = ap.parse_args(argv)
    print(json.dumps(analyze(a.video, a.out) if a.out else asdict(look(a.video)), indent=1, default=float))


if __name__ == "__main__":
    main()
