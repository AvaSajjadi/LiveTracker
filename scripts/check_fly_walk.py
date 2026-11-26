"""One fly in an arena, from video, against the FlyTracker thorax: Boy meets boy 1 before the second fly arrives (train movie for the eyes, but this tracker has no learning).
Run from the repo root:  python scripts/check_fly_walk.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from etholive import flyvsfly as fv                           # noqa: E402
from live_tracker import assay                           # noqa: E402

VIDEO = ROOT / "data/raw/flyvsfly/new_bmb_video/movie1.avi"
FIRST, LAST = 2000, 18000                                                # one fly in view: the second first appears at frame 20122


def main():
    poses, _ = fv.load_movie(ROOT / "data/raw/flyvsfly/BoyMeetsBoy", 1, part="boymeetsboy")
    th = poses[(poses["keypoint"] == "thorax") & (poses["mouse"] == "a")].set_index("frame")[["x", "y"]]
    plan = assay.ArenaPlan(zones={}, px_per_cm=120.0, seconds=(LAST - FIRST) / 200.0, fps=200.0, start_s=FIRST / 200.0, min_area=25, max_area=1500, contrast=40.0, smooth_frames=11, region=(25, 15, 595, 450))
    t = assay.track_one(VIDEO, plan)
    ref = th.reindex(t["frame"]).to_numpy(float)
    err = np.hypot(t["x"].to_numpy() - ref[:, 0], t["y"].to_numpy() - ref[:, 1])
    a = assay.measure_arena(t, plan)
    r = assay.measure_arena(t.assign(x=ref[:, 0], y=ref[:, 1]), plan)
    print(f"seen {a['seen_share']:.3f}; error median {np.nanmedian(err):.1f} px, p95 {np.nanpercentile(err, 95):.1f} px (fly 29 px long); distance {a['distance_cm']:.1f} cm vs {r['distance_cm']:.1f} cm")


if __name__ == "__main__":
    main()
