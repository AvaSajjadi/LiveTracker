"""Tests for plan_form.py: no plan without the answers that matter, and no settings from an experiment's name."""

import pytest

from live_tracker import assay
from live_tracker.plan_form import Form, FormError

CLIMB = dict(region=(0, 0, 100, 400), vials=3, px_per_cm=40, line_cm=4, seconds=10, fps=30, count_rule="above_at_end")


def test_a_name_alone_gives_no_plan_and_the_form_says_what_to_ask():
    form = Form("climbing")
    with pytest.raises(FormError, match="line_cm"):
        form.plan()
    assert [q.key for q in form.missing()][:3] == ["region", "vials", "px_per_cm"]


def test_full_answers_make_the_plan():
    plan = Form("climbing").answer(**CLIMB).plan()
    assert isinstance(plan, assay.ClimbPlan) and plan.line_cm == 4 and plan.fps == 30


def test_a_box_may_come_as_named_parts():
    plan = Form("climbing").answer(**{**CLIMB, "region": {"x": 0, "y": 0, "width": 100, "height": 400}}).plan()
    assert plan.region == (0, 0, 100, 400)
    with pytest.raises(FormError, match="region"):
        Form("climbing").answer(region={"x": 1})


def test_wrong_answers_are_refused():
    with pytest.raises(FormError, match="one of"):
        Form("climbing").answer(count_rule="ever")
    with pytest.raises(FormError, match="above 0"):
        Form("climbing").answer(fps=0)
    with pytest.raises(FormError, match="above the top"):
        Form("climbing").answer(**{**CLIMB, "line_cm": 20}).plan()
    with pytest.raises(FormError, match="no plan"):
        Form("mind reading")


def test_an_arena_plan_keeps_the_answers_for_the_record():
    zones = {"centre": [(10, 10), (20, 10), (20, 20), (10, 20)]}
    assert Form("arena").answer(min_entry_s=0).answers["min_entry_s"] == 0
    form = Form("arena").answer(zones=zones, px_per_cm=5, seconds=300, fps=25, min_entry_s=0.5)
    assert isinstance(form.plan(), assay.ArenaPlan)
    assert form.record()["answers"]["seconds"] == 300.0
