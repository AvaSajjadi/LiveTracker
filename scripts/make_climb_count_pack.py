"""Frames for counting climbing flies by hand. No detections are drawn, so the count is independent of the code.
Run from the repo root:  python scripts/make_climb_count_pack.py   -> hand_counts/climbing/tuning/ (20 pictures, used to tune the code)
                         python scripts/make_climb_count_pack.py --test   -> hand_counts/climbing/test/ (10 fresh pictures, for one final score)
Both folders already hold Ava's counts (counts.csv): the script refuses to overwrite a counts.csv that has numbers in it.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_climbing as cc                                             # noqa: E402

TEST = "--test" in sys.argv
OUT = ROOT / "hand_counts/climbing" / ("test" if TEST else "tuning")
CLIPS = ["ex_1/climbing_1", "ex_2/climbing_2", "ex_3/climbing_3", "ex_4/climbing_4", "ex_5/climbing_5"]


def main():
    done = OUT / "counts.csv"
    if done.is_file() and any(c.strip() for line in done.read_text().splitlines()[1:] for c in line.split(",")[2:]):
        sys.exit(f"{done} already has hand counts: not overwriting")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in CLIPS:
        path = ROOT / "data/raw/assay_clips/freeclimber_fng" / name
        s = cc.settings(path.with_suffix(".cfg"))
        x, y, w, h, n = int(s["x"]), int(s["y"]), int(s["w"]), int(s["h"]), int(s["vials"])
        cap = cv2.VideoCapture(str(path.with_suffix(".mov")))
        used = np.linspace(s["crop_0"] + 10, s["crop_n"] - 10, 4).astype(int)
        frames = ((used[:-1] + used[1:]) // 2)[:2] if TEST else used          # test: halfway between counted frames, while the flies climb
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, im = cap.read()
            if not ok:
                continue
            v = im[y:y + h, x:x + w].copy()
            v = cv2.resize(v, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
            H, W = v.shape[:2]
            cv2.line(v, (0, H // 2), (W, H // 2), (0, 0, 255), 1)
            for i in range(n):
                xx = int((i + 1) * W / n)
                if i < n - 1:
                    cv2.line(v, (xx, 0), (xx, H), (255, 120, 0), 1)
                cv2.putText(v, f"vial {i + 1}", (int(i * W / n) + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            stem = f"{path.name}_frame{int(f):03d}"
            cv2.imwrite(str(OUT / f"{stem}.png"), v)
            rows += [[stem, i + 1, "", ""] for i in range(n)]
    with open(OUT / "counts.csv", "w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["picture", "vial", "flies_above_red_line", "flies_below_red_line"])
        c.writerows(rows)
    print(len(rows), "rows;", len(list(OUT.glob("*.png"))), "pictures")


if __name__ == "__main__":
    main()
