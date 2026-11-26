"""Measurement blocks for experiments that need no behavior model (new file). Climbing past a line, and one animal in an arena with zones.

Plain code, no learning: find flies in a picture, set the scale, draw a line, count. A plan holds every setting, and none has a default that
stands for an experiment's name, because "climbing test" means different lines and times in different labs.

    plan = ClimbPlan(region=(100, 136, 1112, 380), vials=3, px_per_cm=46, line_cm=4, seconds=4, fps=29)
    result = run_climb("clip.mp4", plan)

Finding flies: the empty scene is the brightest value each pixel reaches over the clip, because a dark fly that moves at all leaves the pixel
bright at other times, while tubes and food stay. A fly is what is darker than that scene. A fly that never moves joins the scene and is not
seen. A blob much bigger than one fly counts as several.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
import pandas as pd


MAX_FLIES_PER_BLOB = 5


@dataclass
class ClimbPlan:
    region: tuple               # x, y, width, height of the tubes, floor at the bottom, in pixels
    vials: int                  # tubes side by side, equally wide
    px_per_cm: float            # the scale
    line_cm: float              # height of the line above the floor
    seconds: float              # the time window, from `start_frame`
    fps: float                  # the real frame rate: the scientist's, not the file's header
    start_frame: int = 0        # the frame the clock starts: the tap, or when the flies leave the floor
    contrast: float = 22.0      # how much darker than the surroundings a fly is (edge of a spot)
    peak_share: float = 0.5     # a spot is a fly only if its darkest pixel is at least this share of the clip's dark flies (90th percentile of
                                # spot darkness): faint light changes are not flies, and a camera with faint flies still finds them
    peak_contrast: float | None = None  # a fixed darkness instead of peak_share, when set
    local_px: int = 31          # light changes larger than this (pixels, odd) are removed before looking: flicker, tube glare
    min_fly_part: float = 0.5   # spots smaller than this share of one fly are specks or dirt, not flies
    min_area: int = 6           # pixels: smaller is noise
    fly_area: float | None = None   # pixels of one fly; None: the median spot of the clip
    steady: bool = True         # line every frame up with the middle one first: tapping shakes the camera, and a shaken edge looks like flies


def gray_region(image, plan):
    x, y, w, h = plan.region
    return cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)


def steady_frames(grays, max_shift=12.0):
    """Shift each frame so it lines up with the middle frame (whole-picture shift, found by phase correlation). A clip whose empty background has
    no fixed edges (tube walls, rack) has nothing to line up with, and moving flies would pull the match: left unchanged."""
    if cv2.Laplacian(empty_scene(grays).astype(np.float32), cv2.CV_32F).std() < 2.0:
        return grays
    ref = grays[len(grays) // 2].astype(np.float32)
    out = []
    for g in grays:
        (dx, dy), _ = cv2.phaseCorrelate(ref, g.astype(np.float32))
        if (abs(dx) < 0.25 and abs(dy) < 0.25) or max(abs(dx), abs(dy)) > max_shift:
            out.append(g)
            continue
        m = np.float32([[1, 0, -dx], [0, 1, -dy]])
        out.append(cv2.warpAffine(g, m, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return out


def empty_scene(grays):
    """The clip without its flies: a high percentile of each pixel, which ignores the odd bright flicker."""
    return np.percentile(np.stack(grays[::max(1, len(grays) // 60)]), 90, axis=0).astype(np.int16)


def blobs(gray, scene, plan):
    """(x, y, area, peak) of what is darker than the empty scene, in region pixels; peak is the spot's darkest pixel. y grows downward. Light
    that changes over a large patch (flicker, exposure, glare moving on a tube) is removed first by subtracting the local median of the difference."""
    diff = (scene - gray.astype(np.int16)).astype(np.float32)
    if plan.local_px and plan.local_px > 1:
        k = int(plan.local_px) | 1
        diff -= cv2.medianBlur(np.clip(diff + 128, 0, 255).astype(np.uint8), k).astype(np.float32) - 128
    else:
        diff -= float(np.median(diff))
    mask = (diff > plan.contrast).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros((0, 4))
    peak = np.zeros(n, np.float32)
    np.maximum.at(peak, labels.ravel(), diff.ravel())
    keep = stats[1:, cv2.CC_STAT_AREA] >= plan.min_area
    return np.c_[centres[1:][keep], stats[1:][keep, cv2.CC_STAT_AREA], peak[1:][keep]]


def dark_enough(per_frame, plan):
    """Keep spots dark enough to be flies: a fixed peak_contrast, or peak_share of the clip's 90th percentile spot darkness."""
    peaks = np.concatenate([b[:, 3] for b in per_frame if len(b)] or [np.zeros(0)])
    if not len(peaks):
        return per_frame, 0.0
    cut = plan.peak_contrast if plan.peak_contrast is not None else max(plan.contrast, plan.peak_share * float(np.percentile(peaks, 90)))
    return [b[b[:, 3] >= cut] for b in per_frame], cut


def flies_in(found, plan, fly_area):
    """One row per fly: a spot of about 2 or more flies gives that many rows; much smaller than a fly is dropped."""
    rows = []
    for x, y, area in np.asarray(found)[:, :3]:
        if plan.min_fly_part * fly_area <= area <= MAX_FLIES_PER_BLOB * fly_area:          # bigger is uneven light or a shadow, not a pile of flies
            rows += [(x, y)] * max(1, int(round(area / fly_area)))
    return np.array(rows, float).reshape(-1, 2)


def tracks(video, plan):
    """Fly table of the window: frame, time_s, vial, height_cm (above the floor)."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, plan.start_frame)
    last = int(round(plan.seconds * plan.fps))
    grays = []
    for f in range(last + 1):
        ok, image = cap.read()
        if not ok:
            break
        grays.append(gray_region(image, plan))
    cap.release()
    if plan.steady:
        grays = steady_frames(grays)
    scene = empty_scene(grays)
    per_frame, _ = dark_enough([blobs(g, scene, plan) for g in grays], plan)
    fly_area = plan.fly_area or float(np.median(np.concatenate([b[:, 2] for b in per_frame if len(b)])))
    rows = []
    width, height = plan.region[2] / plan.vials, plan.region[3]
    for f, found in enumerate(per_frame):
        for x, y in flies_in(found, plan, fly_area):
            rows.append((f, f / plan.fps, min(int(x // width), plan.vials - 1), (height - y) / plan.px_per_cm))
    return pd.DataFrame(rows, columns=["frame", "time_s", "vial", "height_cm"]), fly_area


def run_climb(video, plan):
    """Per vial: flies seen at the end, flies above the line at the end, and the most ever above it. Flies are not told apart, so "ever crossed"
    is reported as the most seen above the line at one moment, a lower bound."""
    t, fly_area = tracks(video, plan)
    end = int(t["frame"].max())
    rows = []
    for v in range(plan.vials):
        g = t[t["vial"] == v]
        above = g[g["height_cm"] >= plan.line_cm].groupby("frame").size().reindex(range(end + 1), fill_value=0)
        first = above[above > 0]
        rows.append({"vial": v + 1, "flies_seen": int((g["frame"] == end).sum()), "above_at_end": int(above.iloc[-1]), "most_above": int(above.max()),
                     "first_above_s": float(first.index[0] / plan.fps) if len(first) else None})
    return {"plan": asdict(plan), "fly_area_px": fly_area, "vials": rows}


# --- one animal in an arena, any coat ---------------------------------------------------------

@dataclass
class ArenaPlan:
    zones: dict                 # name -> polygon [(x, y), ...] in pixels of the picture
    px_per_cm: float            # the scale
    seconds: float              # the time window, from `start_s`
    fps: float                  # the real frame rate: the scientist's, not the file's header
    start_s: float = 0.0
    region: tuple | None = None     # x, y, width, height where the animal can be; None: the whole picture
    min_entry_s: float = 0.0    # time inside before an entry counts, so a graze of the border is not an entry
    contrast: float = 25.0
    min_area: int = 80          # pixels: smaller is noise
    max_area: int = 6000        # pixels: bigger is a person's hand or arm, not the animal
    smooth_frames: int = 5      # median over this many frames before measuring distance, so jitter does not add up


def empty_arena(video, plan, n=60):
    """The arena without the animal: the median of pictures spread over the clip. Unlike the fly tube, light or dark animals both vanish."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    grays = []
    for f in np.linspace(0, max(total - 1, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, image = cap.read()
        if ok:
            grays.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.median(np.stack(grays), axis=0).astype(np.int16)


def find_one(gray, arena, plan, last=None):
    """(x, y, area) of the animal: what differs from the empty arena, lighter or darker, of animal size, inside the arena; the nearest to where it
    was if that is known, otherwise the biggest. None if nothing fits. A person reaching in is bigger, and is left out."""
    mask = (np.abs(gray.astype(np.int16) - arena) > plan.contrast).astype(np.uint8)
    if plan.region is not None:
        x, y, w, h = plan.region
        keep = np.zeros_like(mask)
        keep[y:y + h, x:x + w] = 1
        mask &= keep
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    fits = [i for i in range(1, n) if plan.min_area <= areas[i] <= plan.max_area]
    if not fits:
        return None
    best = max(fits, key=lambda i: areas[i]) if last is None else min(fits, key=lambda i: np.hypot(centres[i][0] - last[0], centres[i][1] - last[1]))
    return float(centres[best][0]), float(centres[best][1]), int(areas[best])


def track_one(video, plan):
    """Table of the window: frame, time_s, x, y (pixels), area. A frame with no animal has empty x and y."""
    arena = empty_arena(video, plan)
    cap = cv2.VideoCapture(str(video))
    first = int(round(plan.start_s * plan.fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    rows, last = [], None
    for f in range(int(round(plan.seconds * plan.fps))):
        ok, image = cap.read()
        if not ok:
            break
        found = find_one(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), arena, plan, last)
        last = found[:2] if found else last
        rows.append((first + f, f / plan.fps, *(found if found else (np.nan, np.nan, 0))))
    cap.release()
    return pd.DataFrame(rows, columns=["frame", "time_s", "x", "y", "area"])


def inside(points, polygon):
    """For (n, 2) points: is each inside the polygon?"""
    poly = np.array(polygon, np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 if np.isfinite(x) else False for x, y in points])


def visits(flag, min_frames):
    """(start, end) of each stay of at least min_frames."""
    d = np.diff(np.r_[0, flag.astype(int), 0])
    return [(s, e) for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if e - s >= max(1, min_frames)]


def measure_arena(t, plan):
    """Path and zones. Distance skips lost frames, and a step too long for the animal is left out. The center of the body decides the zone."""
    xy = t[["x", "y"]].to_numpy(float)
    calm = t[["x", "y"]].rolling(plan.smooth_frames, center=True, min_periods=1).median().to_numpy(float)
    step = np.hypot(*np.diff(calm, axis=0).T) / plan.px_per_cm
    step = step[np.isfinite(step)]
    seen = np.isfinite(xy[:, 0])
    out = {"seconds": len(t) / plan.fps, "seen_share": float(seen.mean()), "distance_cm": float(step.sum()),
           "mean_speed_cm_s": float(step.sum() / max(seen.sum() / plan.fps, 1e-9)), "zones": {}}
    for name, polygon in plan.zones.items():
        flag = inside(xy, polygon)
        stays = visits(flag, int(round(plan.min_entry_s * plan.fps)))
        out["zones"][name] = {"seconds": float(flag.sum() / plan.fps), "percent_time": float(100 * flag.sum() / max(seen.sum(), 1)), "entries": len(stays),
                              "first_entry_s": float(stays[0][0] / plan.fps) if stays else None}
    return out


def run_arena(video, plan):
    t = track_one(video, plan)
    return {"plan": asdict(plan), **measure_arena(t, plan)}, t


# --- what the path says: order of entries, still or moving, choice scores ---------------------

def zone_sequence(t, plan):
    """The zones in the order they were entered, repeats of the same zone removed. An entry needs plan.min_entry_s inside."""
    xy = t[["x", "y"]].to_numpy(float)
    stays = []
    for name, polygon in plan.zones.items():
        stays += [(s, name) for s, _ in visits(inside(xy, polygon), int(round(plan.min_entry_s * plan.fps)))]
    order = [name for _, name in sorted(stays)]
    return [z for i, z in enumerate(order) if i == 0 or z != order[i - 1]]


def alternation(entries, arms=3):
    """Spontaneous alternation: the share of overlapping runs of `arms` entries that visit all different arms. Y-maze.
    Returns (percent, triads scored). Labs differ on the denominator: this one is entries - (arms - 1)."""
    runs = [entries[i:i + arms] for i in range(len(entries) - arms + 1)]
    if not runs:
        return None, 0
    return 100 * sum(len(set(r)) == arms for r in runs) / len(runs), len(runs)


def still_periods(t, plan, max_speed_cm_s, min_s):
    """Stays of at least min_s with the body slower than max_speed_cm_s, as (start_s, end_s). The rule behind freezing, immobility and video sleep, whose thresholds are the
    scientist's: there is no default. A slow body is not proof of the state: a grooming animal also moves little."""
    calm = t[["x", "y"]].rolling(plan.smooth_frames, center=True, min_periods=1).median().to_numpy(float)
    speed = np.r_[0.0, np.hypot(*np.diff(calm, axis=0).T)] / plan.px_per_cm * plan.fps
    slow = np.nan_to_num(speed, nan=np.inf) < max_speed_cm_s
    return [(s / plan.fps, e / plan.fps) for s, e in visits(slow, int(round(min_s * plan.fps)))]


def choice_index(a, b, others=0, count_others=False):
    """(A - B) / (A + B), the formula most choice tests share. Labs differ on animals that did not choose: count_others puts them in the denominator. None when nothing to divide."""
    total = a + b + (others if count_others else 0)
    return None if total == 0 else (a - b) / total


def load_table(path, columns):
    """A device or tally file: columns maps our names to the file's. Refuses a missing column rather than guessing."""
    t = pd.read_csv(path, sep=None, engine="python")
    missing = [c for c in columns.values() if c not in t.columns]
    if missing:
        raise ValueError(f"the file has no column {missing}; it has {list(t.columns)}")
    return t[list(columns.values())].rename(columns={v: k for k, v in columns.items()})

