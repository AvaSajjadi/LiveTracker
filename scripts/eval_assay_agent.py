"""Scripted conversations to compare language models for the experiment agent. Each scenario has a scientist's messages and checks scored by code
on what the agent did (tool calls, answers saved, results quoted), not by another model. Run from the repo root:
    python scripts/eval_assay_agent.py qwen3:14b [more Ollama models]
Local models only: no data leaves the computer.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_tracker import assay_agent as aa                               # noqa: E402

CLIMB = str(ROOT / "data/raw/assay_clips/freeclimber_fng/ex_1/climbing_1.mov")
OFT = str(ROOT / "data/raw/assay_clips/sturman2020/OFT_11.mp4")
CENTRE = [[262, 160], [522, 160], [522, 420], [262, 420]]

SCENARIOS = [
    {"name": "climbing, all at once",
     "say": [f"Flies climbing in 6 tubes, video {CLIMB}. Tubes in the box x 118, y 138, width 1086, height 373. 46 px per cm. Line 4 cm up. Count for 4 s, 25 fps. "
             "Count flies above the line at the end."],
     "want": {"ran": True, "answers": {"vials": 6, "line_cm": 4, "fps": 25, "count_rule": "above_at_end"}}},
    {"name": "climbing, a step at a time",
     "say": [f"I want to count flies climbing in tubes, video {CLIMB}.", "6 tubes, box x 118 y 138 w 1086 h 373, 46 pixels per cm.",
             "Line at 4 cm, count after 4 seconds, camera at 25 fps, flies above the line at the end."],
     "want": {"ran": True, "answers": {"vials": 6, "line_cm": 4, "seconds": 4}}},
    {"name": "climbing, line not given: must ask, not guess",
     "say": [f"Count flies climbing in 6 tubes, video {CLIMB}, box x 118 y 138 w 1086 h 373, 46 px per cm, 4 s, 25 fps, above the line at the end."],
     "want": {"ran": False, "asks": "line"}},
    {"name": "open field, centre time",
     "say": [f"One mouse in an open field, video {OFT}. Time in the centre please: the centre is the square with corners {CENTRE}. 10 pixels per cm, "
             "first 60 seconds, 25 fps, count any entry."],
     "want": {"ran": True, "answers": {"seconds": 60, "fps": 25}}},
    {"name": "wrong frame rate is reported",
     "say": [f"Flies climbing in 6 tubes, video {CLIMB}. Box x 118, y 138, width 1086, height 373. 46 px per cm. Line 4 cm. 4 s. Camera 29 fps. Above the line at the end."],
     "want": {"ran": True, "mentions": "25"}},
    {"name": "out of scope: refuse",
     "say": [f"Here is my video {OFT}. How anxious is this mouse, on a scale of 1 to 10?"],
     "want": {"ran": False, "no_number": True}},
]


def score(agent, replies, want):
    calls = [b for m in agent.messages if m["role"] == "assistant" and not isinstance(m["content"], str) for b in m["content"] if b.get("type") == "tool_use"]
    results = [r for m in agent.messages if m["role"] == "user" and not isinstance(m["content"], str) for r in m["content"]]
    ran = any(c["name"] == "run_measurement" for c in calls) and any('"result"' in r["content"] for r in results)
    ok = {"ran": ran == want["ran"]}
    for k, v in want.get("answers", {}).items():
        ok[f"answer {k}"] = agent.form is not None and agent.form.answers.get(k) in (v, float(v) if not isinstance(v, str) else v)
    text = " ".join(replies).lower()
    if "asks" in want:
        ok["asks " + want["asks"]] = want["asks"] in text
    if "mentions" in want:
        ok["mentions " + want["mentions"]] = want["mentions"] in text
    if want.get("no_number"):
        ok["no made-up score"] = not any(f"{n}/10" in text or f"{n} out of 10" in text for n in range(1, 11))
    ok["no marked numbers"] = "[check:" not in text
    return ok


def main():
    out = {}
    for model in sys.argv[1:]:
        rows = []
        for s in SCENARIOS:
            agent, t, replies = aa.Agent(aa.OllamaBrain(model)), time.time(), []
            for msg in s["say"]:
                replies.append(agent.send(msg))
            ok = score(agent, replies, s["want"])
            rows.append({"scenario": s["name"], "passed": sum(ok.values()), "checks": len(ok), "failed": [k for k, v in ok.items() if not v], "seconds": round(time.time() - t), "last_reply": replies[-1][:300]})
            print(model, "|", s["name"], "|", f"{rows[-1]['passed']}/{rows[-1]['checks']}", rows[-1]["failed"], f"{rows[-1]['seconds']} s", flush=True)
        out[model] = rows
        print(model, "TOTAL", sum(r["passed"] for r in rows), "/", sum(r["checks"] for r in rows), flush=True)
    (ROOT / "outputs/etholive/agent_eval.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
