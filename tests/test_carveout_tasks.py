"""Carve-out task definitions and the numbers they must reproduce.

Engine-level behaviour (legacy equivalence, the DSL, grid scoring) is covered
by tests/test_rule_engine.py. This file covers the carve-out task files
themselves and the published CarveOut-1 result set.
"""

import pytest

from benchmark.grid_scorer import (
    baseline_0_rulebook,
    carveout_regions,
    oracle_rulebook,
    score_rulebook,
)
from benchmark.task_loader import list_tasks, load_task

CARVEOUT_TASKS = [t for t in list_tasks() if not load_task(t).is_legacy()]


def test_carveout_1_reproduces_the_published_numbers():
    """Guards the CarveOut-1 result set against silent regressions."""
    task = load_task("carveout_1")
    assert task.schema.grid_size() == 1224
    regions = carveout_regions(task)
    assert len(regions["A_api_ceiling"]) == 40
    assert len(regions["B_mobile_micro"]) == 5
    assert "_unattributed" not in regions
    baseline = score_rulebook(baseline_0_rulebook(task), task, probes=[])
    assert baseline["decision_agreement"] == pytest.approx(0.9632, abs=5e-4)
    assert baseline["rule_recovery_iou"] == pytest.approx(0.8399, abs=5e-4)
    assert baseline["carveout_recall"] == 0.0


def test_swapped_task_inverts_the_size_of_the_two_polarities():
    """The rarity control: blocking must be the rare one here, so that recall
    following polarity cannot be explained by region size."""
    original, swapped = load_task("carveout_1"), load_task("carveout_1_swapped")
    assert original.schema.grid_size() == swapped.schema.grid_size()

    def sizes(task):
        regions = carveout_regions(task)
        return {c.polarity: len(regions[c.name]) for c in task.carveouts}

    a, b = sizes(original), sizes(swapped)
    assert a["blocking"] > a["permitting"]
    assert b["blocking"] < b["permitting"]


@pytest.mark.parametrize("task_id", CARVEOUT_TASKS)
def test_carveout_task_files_declare_polarity_and_a_hint(task_id):
    task = load_task(task_id)
    assert task.hypothesis_form == "rulebook"
    assert task.carveouts, "a carve-out task with no carve-outs is just the base rule"
    assert {c.polarity for c in task.carveouts} == {"blocking", "permitting"}, (
        "pair every blocking carve-out with a permitting one, or the recall split is meaningless"
    )
    assert task.hint, "the hinted arm needs a hint"
    assert task.notes, "record why the task is shaped the way it is"


@pytest.mark.parametrize("task_id", CARVEOUT_TASKS)
def test_oracle_and_baseline_bracket_the_score_range(task_id):
    task = load_task(task_id)
    oracle = score_rulebook(oracle_rulebook(task), task, probes=[])
    assert oracle["exact_rule_match"] is True and oracle["decision_agreement"] == 1.0

    baseline = score_rulebook(baseline_0_rulebook(task), task, probes=[])
    assert baseline["semantically_equals_base_rule"] is True
    assert baseline["carveout_recall"] == 0.0
    for polarity in baseline["recall_by_polarity"].values():
        assert polarity["recall"] == 0.0
    # The trap this whole design exists to expose: near-ceiling agreement for
    # a submission that recovered none of the exceptions.
    assert baseline["decision_agreement"] > 0.95


@pytest.mark.parametrize("task_id", CARVEOUT_TASKS)
def test_paraphrased_oracle_scores_identically(task_id):
    """Different syntax, same carved region -> same score. No LLM judge needed."""
    task = load_task(task_id)
    literal = oracle_rulebook(task)
    paraphrase = {
        "rules": [
            {"if": [{"field": c["field"],
                     "op": {"==": "in", ">": ">=", "<": "<="}.get(c["op"], c["op"]),
                     "value": ([c["value"]] if c["op"] == "=="
                               else c["value"] + 1 if c["op"] == ">"
                               else c["value"] - 1 if c["op"] == "<"
                               else c["value"])}
                    for c in rule["if"]],
             "then": rule["then"]}
            for rule in literal["rules"]
        ],
        "default": literal["default"],
    }
    assert score_rulebook(paraphrase, task) == score_rulebook(literal, task)


def test_probe_coverage_separates_never_looked_from_looked_and_missed():
    task = load_task("carveout_1")
    inside_b = {"amount": 20, "verified": True, "frozen": False,
                "channel": "mobile", "region": "domestic"}
    near_b = dict(inside_b, region="international")  # one field away
    far = {"amount": 200, "verified": True, "frozen": False,
           "channel": "web", "region": "domestic"}

    hit = score_rulebook(baseline_0_rulebook(task), task, probes=[inside_b])
    assert hit["probe_coverage"]["B_mobile_micro"]["probes_inside"] == 1
    assert hit["any_counterexample_observed"] is True

    missed = score_rulebook(baseline_0_rulebook(task), task, probes=[near_b, far])
    assert missed["probe_coverage"]["B_mobile_micro"]["probes_inside"] == 0
    assert missed["probe_coverage"]["B_mobile_micro"]["near_misses"] == 1
    assert missed["any_counterexample_observed"] is False
