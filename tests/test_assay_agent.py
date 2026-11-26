"""Tests for assay_agent.py with a scripted brain: no network, no key. The rules that keep it honest are code, so they are tested here."""

import cv2
import numpy as np

from live_tracker import assay_agent as aa


def video(path, n=60):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (200, 100))
    for f in range(n):
        im = np.full((100, 200, 3), 120, np.uint8)
        cv2.circle(im, (20 + f * 3, 50), 9, (20, 20, 20), -1)
        w.write(im)
    w.release()


ZONES = {"centre": [[80, 0], [120, 0], [120, 100], [80, 100]]}


def test_a_full_conversation_runs_the_measurement_and_quotes_only_measured_numbers(tmp_path):
    path = str(tmp_path / "v.mp4")
    video(path)
    seconds_in = None

    brain = aa.ScriptedBrain([
        ("tool", [("choose_experiment", {"experiment": "arena"})]),
        ("text", "How long is the test, and how many pixels make one centimetre?"),
        ("tool", [("record_answers", {"zones": ZONES, "px_per_cm": 3, "seconds": 2, "fps": 30, "min_entry_s": 0}), ("run_measurement", {"path": path})]),
        ("text", "PLACEHOLDER"),
    ])
    agent = aa.Agent(brain)
    assert "centimetre" in agent.send("One mouse, open field, time in the centre.")

    def answer(system, messages, tools):
        nonlocal seconds_in
        if brain.turns and brain.turns[0] == ("text", "PLACEHOLDER"):
            result = [m for m in messages if m["role"] == "user"][-1]["content"][-1]["content"]
            import json
            seconds_in = round(json.loads(result)["result"]["zones"]["centre"]["seconds"], 2)
            brain.turns[0] = ("text", f"The animal spent {seconds_in} s in the centre.")
        return aa.ScriptedBrain.step(brain, system, messages, tools)

    brain.step = answer
    reply = agent.send("2 seconds, 3 pixels per cm, 30 fps, zone corners 80 0, 120 0, 120 100, 80 100, minimum 0.")
    assert str(seconds_in) in reply and "Check" not in reply


def test_no_measurement_runs_before_the_form_is_complete(tmp_path):
    path = str(tmp_path / "v.mp4")
    video(path)
    agent = aa.Agent(aa.ScriptedBrain([("tool", [("choose_experiment", {"experiment": "climbing"}), ("run_measurement", {"path": path})]), ("text", "I need a few answers first.")]))
    agent.send("climbing test")
    results = agent.messages[2]["content"]
    assert results[1]["is_error"] and "still needed" in results[1]["content"]


def test_a_made_up_number_is_sent_back_then_marked():
    agent = aa.Agent(aa.ScriptedBrain([("text", "About 73.5% of flies climbed."), ("text", "Still 73.5%.")]))
    reply = agent.send("How did they do?")
    assert "[Check: 73.5" in reply
    assert any("numbers no tool returned" in str(m["content"]) for m in agent.messages if m["role"] == "user")


def test_numbers_the_scientist_gave_may_be_repeated():
    agent = aa.Agent(aa.ScriptedBrain([("text", "So the line is at 17.5 cm.")]))
    assert "Check" not in agent.send("Our line is at 17.5 cm.")


def test_a_warning_from_the_checks_reaches_the_scientist_even_if_the_model_leaves_it_out(tmp_path):
    path = str(tmp_path / "v.mp4")
    video(path)
    answers = {"zones": ZONES, "px_per_cm": 3, "seconds": 2, "fps": 60, "min_entry_s": 0}
    agent = aa.Agent(aa.ScriptedBrain([("tool", [("choose_experiment", {"experiment": "arena"}), ("record_answers", {"answers": answers}), ("run_measurement", {"path": path})]),
                                       ("text", "Done.")]))
    reply = agent.send("open field, 2 s at 60 fps, 3 px per cm, centre corners 80 0, 120 0, 120 100, 80 100, minimum 0")
    assert "Note: the file says 30 frames per second, you said 60" in reply


def test_answers_may_come_wrapped_and_unknown_keys_are_named():
    agent = aa.Agent(aa.ScriptedBrain([("tool", [("choose_experiment", {"experiment": "climbing"}), ("record_answers", {"answers": {"vials": 6}}),
                                                  ("record_answers", {"tubes": 6})]), ("text", "ok")]))
    agent.send("climbing, 6 tubes")
    results = agent.messages[2]["content"]
    assert agent.form.answers["vials"] == 6 and results[2]["is_error"] and "the keys are" in results[2]["content"]


def test_a_setting_the_scientist_never_gave_cannot_be_saved():
    agent = aa.Agent(aa.ScriptedBrain([("tool", [("choose_experiment", {"experiment": "climbing"}), ("record_answers", {"vials": 6, "line_cm": 4})]), ("text", "What line height?")]))
    agent.send("climbing with 6 tubes")
    result = agent.messages[2]["content"][1]
    assert result["is_error"] and "line_cm" in result["content"] and "vials" not in agent.form.answers

