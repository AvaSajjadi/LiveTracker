"""A chat agent for fly and mouse experiments (new file). It talks with the scientist, fills the question form (plan_form.py), checks the video
(scout.py) and runs the measurement blocks (assay.py). Plain code measures; the language model only talks and picks tools.

    agent = Agent(ClaudeBrain())          # or any brain with the same step(); ScriptedBrain for tests, a local model later
    print(agent.send("10 flies in tubes, how many pass 4 cm in 10 seconds? Video: clip.mp4"))

Rules held by code, not by the prompt:
  - no plan runs while a required answer is missing (the form refuses);
  - every number saved to the form must appear in what the scientist typed, so no setting can be guessed;
  - every number in a reply must come from a tool result or from the scientist, or the reply is sent back once to be rewritten, then marked;
  - the video is checked against what the scientist says (animal, count, frame rate).
Command line:  python -m live_tracker.assay_agent [video]      (Anthropic credentials, or LIVE_TRACKER_LOCAL_MODEL=qwen3:8b for a local Ollama model)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict

from . import assay, scout
from .plan_form import EXPERIMENTS, Form, FormError

MODEL = os.environ.get("LIVE_TRACKER_ASSAY_MODEL", "claude-opus-5-5")
MAX_TOOL_ROUNDS = 12

SYSTEM = """You help a scientist measure a fly or mouse experiment from video. You talk; tools measure.
Ask only for what the form says is missing, one or two questions at a time, in plain words, and say why when it helps.
Never guess a setting from the experiment's name: labs differ (a climbing line can be 2 to 17 cm; a test 5 or 10 minutes).
Look at the video before running anything. Its animal check is advice only: mention a doubt at most, then carry on with what the scientist said.
When the form still has missing answers, end your reply by asking for them.
Every number you report must come from a tool result or from the scientist. If something cannot be measured with these tools, say so instead of estimating.
Keep replies short. Report results with what they cannot tell: for example, flies are not told apart, so "most above the line" is a lower bound of "ever crossed"."""

TOOLS = [
    {"name": "list_experiments", "description": "The experiments this system can measure, with their labels. Use when the scientist describes an experiment, to pick one.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "look_at_video", "description": "Which animal and how many are in a video, the frame rate in its file, and notes. Call before running anything. "
     "Its animal check knows top-view pairs of mice or flies; for many flies in tubes seen from the side it cannot judge, so there trust the scientist.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string", "description": "path to the video file"}}, "required": ["path"], "additionalProperties": False}},
    {"name": "choose_experiment", "description": "Start the form for one experiment. Returns the questions still to ask and why each matters.",
     "input_schema": {"type": "object", "properties": {"experiment": {"type": "string", "enum": sorted(EXPERIMENTS)}}, "required": ["experiment"], "additionalProperties": False}},
    {"name": "record_answers", "description": "Save the scientist's answers to the form. Use only keys the form asked for, and only values the scientist gave. "
     "Returns what is still missing, or problems with the answers.",
     "input_schema": {"type": "object", "properties": {
         "region": {"type": "array", "items": {"type": "number"}, "description": "climbing: the box around the tubes as [x, y, width, height] in pixels"},
         "vials": {"type": "integer", "description": "climbing: tubes side by side"},
         "px_per_cm": {"type": "number", "description": "pixels in one centimetre"},
         "line_cm": {"type": "number", "description": "climbing: height of the line above the floor, cm"},
         "seconds": {"type": "number", "description": "how long to measure, seconds"},
         "fps": {"type": "number", "description": "the camera's real frames per second, as the scientist says"},
         "count_rule": {"type": "string", "enum": ["above_at_end", "most_above"], "description": "climbing: count above the line at the end, or the most ever above it"},
         "zones": {"type": "object", "description": "arena: zone name -> list of [x, y] corners in pixels"},
         "min_entry_s": {"type": "number", "description": "arena: seconds inside before an entry counts; 0 counts any"}}}},
    {"name": "run_measurement", "description": "Run the measurement on the video once the form is complete. Returns the results.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}},
]


class ClaudeBrain:
    """The Anthropic Messages API. Refusals fall back to another model on the server (fallbacks "default")."""

    def __init__(self, model=MODEL, client=None):
        import anthropic
        self.model, self.client = model, client or anthropic.Anthropic()

    def step(self, system, messages, tools):
        return self.client.beta.messages.create(
            model=self.model, max_tokens=16000, system=system, messages=messages, tools=tools,
            output_config={"effort": "medium"}, betas=["server-side-fallback-2026-07-01"], fallbacks="default")


class _Block(dict):
    __getattr__ = dict.get


class OllamaBrain:
    """A local model through Ollama on this computer (nothing leaves it). Speaks Ollama's own chat API; the conversation is kept in the agent's
    format and translated each step. think=False keeps replies quick; the rules that matter are held by code either way."""

    def __init__(self, model="qwen3:8b", url="http://127.0.0.1:11434", think=False, timeout=600):
        self.model, self.url, self.think, self.timeout = model, url.rstrip("/"), think, timeout
        self._n = 0

    @staticmethod
    def _tools(tools):
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in tools]

    @staticmethod
    def _messages(system, messages):
        out, names = [{"role": "system", "content": system}], {}
        for m in messages:
            c = m["content"]
            if isinstance(c, str):
                out.append({"role": m["role"], "content": c})
            elif m["role"] == "assistant":
                text = "".join(b.get("text", "") for b in c if b.get("type") == "text")
                calls = [b for b in c if b.get("type") == "tool_use"]
                for b in calls:
                    names[b["id"]] = b["name"]
                out.append({"role": "assistant", "content": text, **({"tool_calls": [{"function": {"name": b["name"], "arguments": b["input"]}} for b in calls]} if calls else {})})
            else:
                for r in c:
                    out.append({"role": "tool", "content": r["content"], "tool_name": names.get(r["tool_use_id"], "")})
        return out

    def step(self, system, messages, tools):
        import urllib.request
        body = {"model": self.model, "messages": self._messages(system, messages), "tools": self._tools(tools), "stream": False, "think": self.think,
                "options": {"temperature": 0}}
        req = urllib.request.Request(self.url + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            msg = json.load(r)["message"]
        calls = msg.get("tool_calls") or []
        if calls:
            blocks = []
            for call in calls:
                self._n += 1
                args = call["function"].get("arguments") or {}
                blocks.append(_Block(type="tool_use", id=f"local_{self._n}", name=call["function"]["name"], input=json.loads(args) if isinstance(args, str) else args))
            return _Block(stop_reason="tool_use", content=blocks)
        return _Block(stop_reason="end_turn", content=[_Block(type="text", text=msg.get("content", ""))])


class ScriptedBrain:
    """A brain that plays back fixed turns, for tests. Each turn is ("tool", name, input) items, or ("text", words)."""

    def __init__(self, turns):
        self.turns = list(turns)

    def step(self, system, messages, tools):
        turn = self.turns.pop(0)
        if turn[0] == "text":
            return _Block(stop_reason="end_turn", content=[_Block(type="text", text=turn[1])])
        blocks = [_Block(type="tool_use", id=f"t{len(self.turns)}_{i}", name=n, input=a) for i, (n, a) in enumerate(turn[1])]
        return _Block(stop_reason="tool_use", content=blocks)


NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def numbers(text):
    """Numbers worth checking: anything with a decimal point, or an integer above 10."""
    out = set()
    for n in NUMBER.findall(text):
        v = float(n)
        if "." in n or v > 10:
            out.add(round(v, 2))
    return out


class Agent:
    def __init__(self, brain, eyes=None):
        self.brain, self.eyes = brain, eyes
        self.messages, self.form, self.seen = [], None, []        # seen: text the reply may quote numbers from
        self.warnings = []                                        # problems the scientist must hear, added by code if the reply leaves them out

    # --- tools ---
    def _tool(self, name, a):
        if name == "list_experiments":
            return {k: v["label"] for k, v in EXPERIMENTS.items()}
        if name == "look_at_video":
            look = scout.look(a["path"], self.eyes)
            import cv2
            out = {**asdict(look), "file_fps": cv2.VideoCapture(a["path"]).get(cv2.CAP_PROP_FPS)}
            out["how_to_use"] = ("Advice only. This check was trained on two setups: pairs of black and white mice, and fly chambers. It often misses a single animal "
                                 "in another arena, or many flies in tubes. Never stop or refuse because of it; trust the scientist, and use it only to mention a doubt.")
            if self.form is not None:
                out["checks"] = self.form.check_video(a["path"], look)
            return out
        if name == "choose_experiment":
            self.form = Form(a["experiment"])
            return {"missing": [{"key": q.key, "ask": q.ask, "why": q.why} for q in self.form.missing()]}
        if self.form is None:
            raise FormError("choose an experiment first")
        if name == "record_answers":
            given = a.get("answers", a) if isinstance(a.get("answers"), dict) else a    # flat, as small models write it, or wrapped
            unknown = sorted(set(given) - {q.key for q in self.form.questions} - set(EXPERIMENTS[self.form.experiment]["optional"]))
            if unknown:
                raise FormError(f"not questions of this form: {unknown}; the keys are {[q.key for q in self.form.questions]}")
            invented = [k for k, v in given.items() if not self._said(v)]
            if invented:
                raise FormError(f"the scientist has not given {invented}: ask them, do not guess")
            self.form.answer(**given)
            return {"missing": [{"key": q.key, "ask": q.ask, "why": q.why} for q in self.form.missing()]}
        if name == "run_measurement":
            plan = self.form.plan()
            checks = self.form.check_video(a["path"])
            self.warnings += checks
            if isinstance(plan, assay.ClimbPlan):
                result = assay.run_climb(a["path"], plan)
                rule = self.form.answers.get("count_rule", "above_at_end")
                result["counted"] = [{"vial": v["vial"], rule: v[rule], "first_above_s": v["first_above_s"]} for v in result["vials"]]
            else:
                result, _ = assay.run_arena(a["path"], plan)
            return {"answers": self.form.record(), "checks": checks, "result": result}
        raise FormError(f"no tool {name}")

    def _run(self, block):
        try:
            content, error = json.dumps(self._tool(block.name, block.input), default=str), False
        except (FormError, ValueError, KeyError, OSError) as exc:
            content, error = f"Error: {exc}", True
        self.seen.append(content)
        return {"type": "tool_result", "tool_use_id": block.id, "content": content, **({"is_error": True} if error else {})}

    def _said(self, value):
        """Every number in an answer must appear in what the scientist typed, so a model cannot fill a setting itself. Words (a choice) pass."""
        said = {round(float(n), 2) for m in self.messages if m["role"] == "user" and isinstance(m["content"], str) for n in NUMBER.findall(m["content"])}
        if isinstance(value, dict):
            return all(self._said(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return all(self._said(v) for v in value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value == 0 or round(float(value), 2) in said            # 0 is "none", as in "count any entry", not a guessed setting
        return True

    def _with_warnings(self, reply):
        """Warnings from the checks that the reply did not pass on are added to it, word for word."""
        left = [w for w in self.warnings if w not in reply]
        self.warnings = []
        return reply + "".join(f"\n\nNote: {w}." for w in left)

    # --- the loop ---
    def send(self, text):
        self.messages.append({"role": "user", "content": text})
        self.seen.append(text)
        checked = False
        for _ in range(MAX_TOOL_ROUNDS):
            r = self.brain.step(SYSTEM, self.messages, TOOLS)
            if r.stop_reason == "refusal":
                return "The assistant declined this request."
            self.messages.append({"role": "assistant", "content": r.content})
            uses = [b for b in r.content if b.type == "tool_use"]
            if uses:
                self.messages.append({"role": "user", "content": [self._run(b) for b in uses]})
                continue
            reply = "".join(b.text for b in r.content if b.type == "text")
            unknown = numbers(reply) - numbers(" ".join(self.seen))
            if not unknown:
                return self._with_warnings(reply)
            if checked:
                return self._with_warnings(reply + f"\n\n[Check: {', '.join(str(n) for n in sorted(unknown))} did not come from a measurement.]")
            checked = True
            self.messages.append({"role": "user", "content": f"Your reply has numbers no tool returned: {sorted(unknown)}. Rewrite it using only measured numbers."})
        return "Stopped: too many tool steps without an answer."


def main(argv=None):
    import sys
    args = sys.argv[1:] if argv is None else argv
    local = os.environ.get("LIVE_TRACKER_LOCAL_MODEL")
    agent = Agent(OllamaBrain(local) if local else ClaudeBrain())
    print("Describe your experiment (empty line to stop)." + (f" Video: {args[0]}" if args else ""))
    first = True
    while True:
        text = input("> ").strip()
        if not text:
            return
        if first and args:
            text += f"\n(The video is at {args[0]})"
            first = False
        print(agent.send(text))


if __name__ == "__main__":
    main()
