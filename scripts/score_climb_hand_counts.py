"""Score climbing counts against hand counts (Ava, 2026-11-19): hand_counts/climbing/tuning/counts.csv (20 pictures, 100 vials: the tuning set;
counts_first_pass.csv is the first pass, with fixed vial totals) or, with --test, hand_counts/climbing/test/counts.csv (10 fresh pictures,
scored once). The red line is half the tube height, the same line check_climbing.py uses. "Above the line" is the scored number; the whole-vial count
is context. FreeClimber's filtered detections are scored the same way, as a second tool.
Run from the repo root:  python scripts/score_climb_hand_counts.py [--test]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from live_tracker import assay                                           # noqa: E402
import check_climbing as cc                                              # noqa: E402

TEST = "--test" in sys.argv
HAND = ROOT / "hand_counts/climbing" / ("test" if TEST else "tuning") / "counts.csv"
CLIPS = ROOT / "data/raw/assay_clips/freeclimber_fng"


def main():
    hand = pd.read_csv(HAND)
    hand["clip"] = hand["picture"].str.split("_frame").str[0]
    hand["frame"] = hand["picture"].str.split("_frame").str[1].astype(int)
    rows = []
    for clip, h in hand.groupby("clip"):
        d = CLIPS / f"ex_{clip.split('_')[1]}"
        s = cc.settings(d / f"{clip}.cfg")
        n = int(s["crop_n"] - s["crop_0"])
        line_cm = 0.5 * s["h"] / s["pixel_to_cm"]
        plan = assay.ClimbPlan(region=(int(s["x"]), int(s["y"]), int(s["w"]), int(s["h"])), vials=int(s["vials"]), px_per_cm=s["pixel_to_cm"],
                               line_cm=line_cm, seconds=(n - 1) / s["frame_rate"], fps=s["frame_rate"], start_frame=int(s["crop_0"]))
        t, _ = assay.tracks(d / f"{clip}.mov", plan)
        fc = pd.read_csv(d / f"{clip}.filtered.csv")                    # y is measured up from the floor, in pixels; vial 1..n
        for _, r in h.iterrows():
            ours = t[(t["frame"] == r["frame"] - int(s["crop_0"])) & (t["vial"] == r["vial"] - 1)]
            theirs = fc[(fc["frame"] == r["frame"]) & (fc["vial"] == r["vial"])]
            rows.append({"clip": clip, "frame": r["frame"], "vial": r["vial"], "hand_above": r["flies_above_red_line"],
                         "hand_total": r["flies_above_red_line"] + r["flies_below_red_line"],
                         "ours_above": int((ours["height_cm"] >= line_cm).sum()), "ours_total": len(ours),
                         "fc_above": int((theirs["y"] >= 0.5 * s["h"]).sum()), "fc_total": len(theirs)})
    df = pd.DataFrame(rows)
    out = ROOT / ("outputs/climb_hand_count_scores_test.csv" if TEST else "outputs/climb_hand_count_scores.csv")
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)

    def summary(name, col, ref="hand_above", frame=df):
        err = frame[col] - frame[ref]
        return {"tool": name, "vials": len(frame), "exact": int((err == 0).sum()), "within_1": int((err.abs() <= 1).sum()),
                "mean_abs_err": round(err.abs().mean(), 2), "bias": round(err.mean(), 2), "corr": round(frame[col].corr(frame[ref]), 3)}

    print("Flies ABOVE the line, per vial per picture (the scored number)")
    print(pd.DataFrame([summary("ours", "ours_above"), summary("FreeClimber", "fc_above")]).to_string(index=False))
    print("\nPer clip, mean absolute error above the line")
    print(df.assign(ours=(df.ours_above - df.hand_above).abs(), fc=(df.fc_above - df.hand_above).abs()).groupby("clip")[["ours", "fc"]].mean().round(2).to_string())
    print("\nFlies seen in the whole vial vs the hand total (context only)")
    print(pd.DataFrame([summary("ours", "ours_total", "hand_total"), summary("FreeClimber", "fc_total", "hand_total")]).to_string(index=False))
    print("\nSaved", out)


if __name__ == "__main__":
    main()
