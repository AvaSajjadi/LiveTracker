"""The question form between a scientist and the measurement blocks (new file). A chat agent fills it later; a person can fill it now.

Each experiment lists its questions. A required question has no default, because an experiment's name does not fix its settings (a "climbing test" uses lines from 2 to
about 17 cm and windows from 3 s to 2 minutes). The form refuses to build a plan while one is missing, says which, and checks answers against the video where it can:
frame rate against the file's header, animal and count against scout.look. Every answer is kept with the result, so a run can be repeated and reported.

    form = Form("climbing")
    form.answer(vials=3, px_per_cm=46, line_cm=4, seconds=10, fps=30, region=(100, 136, 1112, 380), count_rule="above_at_end")
    plan = form.plan()           # assay.ClimbPlan, or FormError naming what is missing
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import assay


class FormError(ValueError):
    """The answers do not make a plan: something is missing or does not fit."""


@dataclass(frozen=True)
class Question:
    key: str
    ask: str                    # what the agent says
    why: str                    # why it cannot be assumed
    kind: type = float
    choices: tuple = ()
    zero_ok: bool = False       # a time that may be 0; sizes, rates and counts must be above it


EXPERIMENTS = {
    "climbing": {
        "label": "Flies climbing past a line in tubes",
        "questions": (
            Question("region", "Mark the tubes: the box around them, floor at the bottom (x, y, width, height in pixels).", "the code cannot know where the tubes are", tuple),
            Question("vials", "How many tubes side by side?", "the tubes are split equally", int),
            Question("px_per_cm", "How many pixels is one centimetre? Mark two points a known distance apart.", "heights are reported in cm"),
            Question("line_cm", "How high is the line above the floor, in cm?", "labs use 2 to about 17 cm"),
            Question("seconds", "How long after the start do you count?", "labs use 3 s to 2 minutes"),
            Question("fps", "What is the real frame rate of the camera?", "file headers are wrong (one public clip claims 60,000 fps)"),
            Question("count_rule", "Count flies above the line at the end, or the most ever above it?", "flies fall back, so the two differ", str, ("above_at_end", "most_above")),
        ),
        "optional": {"start_frame": 0},
    },
    "arena": {
        "label": "One animal in an arena with zones (open field, plus maze, light-dark box, place preference)",
        "questions": (
            Question("zones", "Mark each zone: a name and its corners in the picture.", "centre sizes differ (36% or 50% of the floor) and maze arms differ by lab", dict),
            Question("px_per_cm", "How many pixels is one centimetre?", "distance is reported in cm"),
            Question("seconds", "How long is the test?", "5 or 10 minutes are both standard"),
            Question("fps", "What is the real frame rate of the camera?", "file headers can be wrong"),
            Question("min_entry_s", "How long must the animal be inside before it counts as an entry? 0 counts any entry.", "labs use the body centre, or all four paws: grazing a border must not count", zero_ok=True),
        ),
        "optional": {"start_s": 0.0, "region": None},
    },
}


@dataclass
class Form:
    experiment: str
    answers: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.experiment not in EXPERIMENTS:
            raise FormError(f"no plan for {self.experiment!r}; known: {', '.join(EXPERIMENTS)}")

    @property
    def questions(self):
        return EXPERIMENTS[self.experiment]["questions"]

    @staticmethod
    def _box(v):
        """A box as (x, y, width, height), from a list or from named parts, as people and models write it."""
        if isinstance(v, dict):
            get = lambda *names: next(v[n] for n in names if n in v)          # noqa: E731
            v = (get("x", "left"), get("y", "top"), get("width", "w"), get("height", "h"))
        v = tuple(int(round(float(x))) for x in v)
        if len(v) != 4 or v[2] <= 0 or v[3] <= 0:
            raise FormError("a box needs x, y, width and height, with width and height above 0")
        return v

    def answer(self, **given):
        if "region" in given and given["region"] is not None:
            try:
                given = {**given, "region": self._box(given["region"])}
            except (KeyError, StopIteration, TypeError, ValueError) as exc:
                raise FormError(f"region: {exc or 'needs x, y, width and height'}") from exc
        for q in self.questions:
            if q.key in given and given[q.key] is not None:
                value = q.kind(given[q.key]) if q.kind in (int, float, str) else given[q.key]
                if q.choices and value not in q.choices:
                    raise FormError(f"{q.key} must be one of {q.choices}")
                if q.kind in (int, float) and (value < 0 if q.zero_ok else value <= 0):
                    raise FormError(f"{q.key} must be {'0 or more' if q.zero_ok else 'above 0'}")
                self.answers[q.key] = value
        for k, v in given.items():
            if k in EXPERIMENTS[self.experiment]["optional"]:
                self.answers[k] = v
        return self

    def missing(self):
        """The questions still to ask, in order, with why each matters."""
        return [q for q in self.questions if q.key not in self.answers]

    def check_video(self, video, look=None):
        """Problems between the answers and the video: the file's frame rate, and the animal and count the scout sees. Words, not exceptions: the scientist decides."""
        import cv2
        notes = []
        header = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)
        fps = self.answers.get("fps")
        if fps and header and abs(header - fps) / fps > 0.05:
            notes.append(f"the file says {header:g} frames per second, you said {fps:g}; your number is used")
        if look is not None and self.experiment == "arena" and look.count != 1:
            notes.append(f"the scout sees {look.count} animals; this plan is for one")
        return notes

    def plan(self):
        gap = self.missing()
        if gap:
            raise FormError("still needed: " + "; ".join(f"{q.key} ({q.why})" for q in gap))
        a = {**EXPERIMENTS[self.experiment]["optional"], **self.answers}
        if self.experiment == "climbing":
            if a["line_cm"] * a["px_per_cm"] >= a["region"][3]:
                raise FormError("the line is above the top of the marked tubes")
            return assay.ClimbPlan(region=tuple(a["region"]), vials=a["vials"], px_per_cm=a["px_per_cm"], line_cm=a["line_cm"], seconds=a["seconds"], fps=a["fps"], start_frame=a["start_frame"])
        return assay.ArenaPlan(zones=a["zones"], px_per_cm=a["px_per_cm"], seconds=a["seconds"], fps=a["fps"], min_entry_s=a["min_entry_s"], start_s=a["start_s"], region=a["region"])

    def record(self):
        """Everything the scientist said, to save beside the result."""
        return {"experiment": self.experiment, "answers": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.answers.items()}}
