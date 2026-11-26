"""Compare assay.py with FreeClimber's own detections on the 6 public climbing clips. Agreement between two tools, not accuracy: only hand counts give that.
Run from the repo root:  python scripts/check_climbing.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from live_tracker import assay                                           # noqa: E402

CLIPS = ROOT / "data/raw/assay_clips"


def settings(path):
    text = path.read_text()
    get = lambda k: re.search(rf"^{k}=(.+)$", text, re.M).group(1).strip().strip('"')      # noqa: E731
    return {k: float(get(k)) for k in ("x", "y", "w", "h", "vials", "pixel_to_cm", "frame_rate", "crop_0", "crop_n")}


def main():
    rows = []
    for cfg in sorted(CLIPS.glob("freeclimber_*/**/*.cfg")) + sorted(CLIPS.glob("freeclimber_example/*.cfg")):
        d = cfg.parent
        video = next(iter(d.glob("*.mov")), None)
        filtered = next(iter(d.glob("*.filtered.csv")), None)
        if video is None or filtered is None:
            continue
        s = settings(cfg)
        n = int(s["crop_n"] - s["crop_0"])
        plan = assay.ClimbPlan(region=(int(s["x"]), int(s["y"]), int(s["w"]), int(s["h"])), vials=int(s["vials"]), px_per_cm=s["pixel_to_cm"], line_cm=0.5 * s["h"] / s["pixel_to_cm"],
                               seconds=(n - 1) / s["frame_rate"], fps=s["frame_rate"], start_frame=int(s["crop_0"]))
        t, area = assay.tracks(video, plan)
        ours = t.groupby("frame").size()
        fc = pd.read_csv(filtered)
        theirs = fc.groupby("frame").size()
        both = pd.concat([ours.rename("ours"), theirs.rename("theirs")], axis=1).dropna()
        rows.append({"clip": video.stem, "vials": plan.vials, "fly_area": area, "ours_median": both["ours"].median(), "theirs_median": both["theirs"].median(),
                     "difference": float((both["ours"] - both["theirs"]).abs().median()), "correlation": float(both["ours"].corr(both["theirs"]))})
        print(rows[-1], flush=True)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
