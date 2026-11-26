"""Check assay.py's one-animal tracking against the published DeepLabCut tracks of the Sturman 2020 videos (videos CC BY 4.0; tracks from the GPL DLCAnalyzer
repository, used as a research check only). Same video, same zones: position, distance, percent time and entries. A comparison of two trackers: DeepLabCut's body centre
is a good reference, not the truth, and zones come from its maze points. Run from the repo root:  python scripts/check_arena.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from live_tracker import assay                                           # noqa: E402

CLIPS = ROOT / "data/raw/assay_clips"


def read_dlc(path):
    d = pd.read_csv(path, header=[1, 2], index_col=0)
    return d


def med(d, name):
    g = d[name]
    return float(g["x"][g["likelihood"] > 0.9].median()), float(g["y"][g["likelihood"] > 0.9].median())


def zones_epm(d):
    p = {k: med(d, k) for k in ("tl", "tr", "bl", "br", "lt", "lb", "rt", "rb", "ctl", "ctr", "cbl", "cbr")}
    return {"top_arm": [p["tl"], p["tr"], p["ctr"], p["ctl"]], "bottom_arm": [p["cbl"], p["cbr"], p["br"], p["bl"]],
            "left_arm": [p["lt"], p["ctl"], p["cbl"], p["lb"]], "right_arm": [p["ctr"], p["rt"], p["rb"], p["cbr"]]}


def zones_oft(d):
    p = {k: np.array(med(d, k)) for k in ("tl", "tr", "bl", "br")}
    c = (p["tl"] + p["tr"] + p["bl"] + p["br"]) / 4
    return {"centre": [tuple(c + 0.5 * (p[k] - c)) for k in ("tl", "tr", "br", "bl")]}, [p[k] for k in ("tl", "tr", "bl", "br")]


def one(video, dlc, kind):
    d = read_dlc(dlc)
    if kind == "EPM":
        zones = zones_epm(d)
    else:
        zones, _ = zones_oft(d)
    pts = np.array([p for z in zones.values() for p in z])
    if kind == "OFT":
        pts = np.array(zones_oft(d)[1])
    lo, hi = pts.min(axis=0) - 15, pts.max(axis=0) + 15
    region = (max(int(lo[0]), 0), max(int(lo[1]), 0), int(hi[0] - lo[0]), int(hi[1] - lo[1]))
    plan = assay.ArenaPlan(zones=zones, px_per_cm=1.0, seconds=len(d) / 25.0, fps=25.0, min_entry_s=0.5, region=region)
    t = assay.track_one(video, plan)
    n = min(len(t), len(d))
    t = t.iloc[:n]
    b = d["bodycentre"].iloc[:n]
    ok = (b["likelihood"] > 0.9).to_numpy()
    ref = pd.DataFrame({"frame": t["frame"].to_numpy(), "time_s": t["time_s"].to_numpy(), "x": np.where(ok, b["x"], np.nan), "y": np.where(ok, b["y"], np.nan)})
    err = np.hypot(t["x"].to_numpy() - ref["x"].to_numpy(), t["y"].to_numpy() - ref["y"].to_numpy())
    a, r = assay.measure_arena(t, plan), assay.measure_arena(ref, plan)
    row = {"video": Path(video).stem, "seen": a["seen_share"], "error_px_median": float(np.nanmedian(err)), "error_px_p95": float(np.nanpercentile(err, 95)),
           "distance_ours": a["distance_cm"], "distance_ref": r["distance_cm"]}
    for z in zones:
        row[f"{z}_pct_ours"], row[f"{z}_pct_ref"] = a["zones"][z]["percent_time"], r["zones"][z]["percent_time"]
        row[f"{z}_entries_ours"], row[f"{z}_entries_ref"] = a["zones"][z]["entries"], r["zones"][z]["entries"]
    return row


def main():
    rows = {"EPM": [], "OFT": []}
    for f in sorted((CLIPS / "dlcanalyzer/data/EPM/Output_DLC").glob("EPM_*.csv"))[:8]:
        video = CLIPS / "sturman2020" / (re.match(r"EPM_\d+", f.name).group(0) + ".mp4")
        if video.is_file():
            rows["EPM"].append(one(video, f, "EPM"))
            print(rows["EPM"][-1]["video"], round(rows["EPM"][-1]["error_px_median"], 1), flush=True)
    # open field videos and tracks are named differently, and frame counts repeat: pair each video with the track whose path it follows, and only accept a clear match
    tracks = {f: read_dlc(f) for f in (CLIPS / "dlcanalyzer/data/OFT/Output_DLC").glob("*.csv")}
    for video in sorted((CLIPS / "sturman2020").glob("OFT_*.mp4")):
        probe = assay.ArenaPlan(zones={}, px_per_cm=1.0, seconds=120.0, fps=25.0)
        t = assay.track_one(video, probe)
        errors = {}
        for f, d in tracks.items():
            b = d["bodycentre"].iloc[:len(t)]
            n = min(len(t), len(b))
            errors[f] = float(np.nanmedian(np.hypot(t["x"].to_numpy()[:n] - b["x"].to_numpy()[:n], t["y"].to_numpy()[:n] - b["y"].to_numpy()[:n])))
        ranked = sorted(errors, key=errors.get)
        best, second = errors[ranked[0]], errors[ranked[1]]
        print(video.stem, "best", round(best, 1), "next", round(second, 1), flush=True)
        if best < 25 and second > 3 * best:
            rows["OFT"].append(one(video, ranked[0], "OFT"))
    for k, r in rows.items():
        if not r:
            print(k, "no clips matched")
            continue
        t = pd.DataFrame(r)
        t.to_csv(ROOT / f"outputs/etholive/arena_check_{k}.csv", index=False)
        print(k)
        print(t.round(1).T.to_string())


if __name__ == "__main__":
    main()
