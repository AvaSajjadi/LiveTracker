"""How well scout.look counts: real recordings, and scenes built from real animals on real empty backgrounds (nothing here has 0, 1, 3 or 4
animals on film, except one-fly openings). Each built scene has 60 pictures, the animals cut from real pictures and placed at random.
Validation and training movies only. Run from the repo root:  python scripts/check_scout.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from etholive import model as etholive, flyvsfly as fv                 # noqa: E402
from live_tracker import scout                 # noqa: E402

RAW = ROOT / "data/raw/flyvsfly"
MOUSE = ROOT / "data/raw/calms21_video/mouse064_task1_annotator1.mp4"


def grab(path, frames):
    cap, out = cv2.VideoCapture(str(path)), []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, image = cap.read()
        if ok:
            out.append(image)
    return out


def cutouts(images, centres, half, background):
    """Square patches around animals, with what differs from the background as the mask."""
    out = []
    for im, (x, y) in zip(images, centres):
        x, y = int(x), int(y)
        if x < half or y < half or x + half > im.shape[1] or y + half > im.shape[0]:
            continue
        patch = im[y - half:y + half, x - half:x + half]
        bg = background[y - half:y + half, x - half:x + half]
        mask = (np.abs(patch.astype(int) - bg).max(axis=2) > 30).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if mask.sum() > 20:
            out.append((patch, mask.astype(bool)))
    return out


def scene(background, parts, n, rng, half, pictures=60):
    w, h = background.shape[1], background.shape[0]
    out = []
    for _ in range(pictures):
        im, placed = background.copy(), []
        for _ in range(n):
            patch, mask = parts[rng.integers(len(parts))]
            for _ in range(50):
                x, y = rng.integers(half + 25, w - half - 25), rng.integers(half + 25, h - half - 25)
                if all(np.hypot(x - a, y - b) > 2.2 * half for a, b in placed):
                    break
            placed.append((x, y))
            view = im[y - half:y + half, x - half:x + half]
            view[mask] = patch[mask]
        out.append(im)
    return out


def main():
    eyes = {s: etholive.load_eyes(p, device="mps") for s, p in scout.FILES.items()}
    rng = np.random.default_rng(0)
    rows = []

    def check(name, truth, species, video=None, images=None):
        look = scout.look(video, eyes, images)
        ok = look.count == truth and (look.species == species or truth == 0)
        rows.append({"case": name, "true": truth, "found": look.count, "species": look.species, "path": look.path, "right": ok, "shares": look.counts})
        print(f"{'ok ' if ok else 'BAD'} {name:<30} true {truth}, found {look.count} ({look.species}), {look.path}; {look.counts}", flush=True)

    check("mouse video", 2, "mouse", MOUSE)
    for m in (1, 3, 5):
        check(f"Aggression {m}", 2, "fly", RAW / f"Aggression/movie{m}/movie{m}.mp4")
    for m in (1, 2, 3):
        check(f"Boy meets boy {m}", 2, "fly", RAW / f"new_bmb_video/movie{m}.avi")
    check("Boy meets boy 1, one-fly opening", 1, "fly", images=grab(RAW / "new_bmb_video/movie1.avi", np.linspace(3000, 18000, 60)))
    check("Boy meets boy 2, one-fly opening", 1, "fly", images=grab(RAW / "new_bmb_video/movie2.avi", np.linspace(500, 9500, 60)))
    check("Boy meets boy 3, one-fly opening", 1, "fly", images=grab(RAW / "new_bmb_video/movie3.avi", np.linspace(500, 4000, 60)))

    # flies: real flies on the empty Boy meets boy arena
    frames = np.linspace(30000, 230000, 200).astype(int)
    images = grab(RAW / "new_bmb_video/movie3.avi", frames)
    background = np.median(np.stack(images[::4]), axis=0).astype(np.uint8)
    track, _ = fv.load_movie(RAW / "BoyMeetsBoy", 3, part="boymeetsboy")
    th = track[track["keypoint"] == "thorax"].set_index(["frame", "mouse"])[["x", "y"]]
    parts = cutouts(images, [th.loc[(int(f), "a")].to_numpy() for f in frames], 26, background)
    for n in (0, 1, 2, 3, 4, 6):
        check(f"built: {n} flies, Boy meets boy", n, "fly", images=scene(background, parts, n, rng, 26))

    # flies: the Aggression chamber
    # mice: real mice on the empty frame
    frames = np.linspace(100, 7100, 200).astype(int)
    images = grab(MOUSE, frames)
    background = np.median(np.stack(images[::4]), axis=0).astype(np.uint8)
    poses = pd.read_parquet(MOUSE.with_name("mouse064_task1_annotator1_poses.parquet"))
    print(poses.columns.tolist()[:10], poses["mouse"].unique() if "mouse" in poses else "", flush=True)
    body = poses.groupby(["frame", "mouse"])[["x", "y"]].mean()
    scale = images[0].shape[1] / 1024.0
    for mouse in ("a",):        # the white mouse cannot be cut out by colour from pale bedding: its built scenes are garbage, so it stays untested
        parts = cutouts(images, [body.loc[(int(f), mouse)].to_numpy() * scale for f in frames if (int(f), mouse) in body.index], 90, background)
        print(f"  mouse {mouse}: {len(parts)} cutouts", flush=True)
        for n in (1, 3):
            check(f"built: {n} mice, colour {mouse}", n, "mouse", images=scene(background, parts, n, rng, 90))
    check("built: empty mouse frame", 0, "mouse", images=[background] * 60)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "outputs/etholive/scout_check.csv", index=False)
    print(f"right: {int(t['right'].sum())} of {len(t)}")


if __name__ == "__main__":
    main()
