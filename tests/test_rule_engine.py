"""Rule engine tests: field schema, rulebook DSL, grid scoring.

The load-bearing test is the first one. It proves the rulebook conversion
reproduces `environment.transaction_succeeds` on every state of every shipped
task, so the generalised engine is a strict superset of the original behaviour
and nothing about the nine tasks changes.
"""

import json
from pathlib import Path

import pytest

from benchmark.fields import FieldSchema, parse_field
from benchmark.grid_scorer import (
    baseline_0_rulebook,
    carveout_regions,
    oracle_rulebook,
    score_rulebook,
)
from benchmark.rulebook import RulebookError, compile_rulebook
from benchmark.task_loader import list_tasks, load_task
from environment import Transaction, transaction_succeeds

# Tasks declared with the four-property `rule`. Tasks that declare their own
# fields are covered by tests/test_carveout_tasks.py.
ALL_TASKS = [t for t in list_tasks() if load_task(t).is_legacy()]
# The hard tasks are the ones with an exception (premium_bypass).
EXCEPTION_TASKS = [t for t in ALL_TASKS if load_task(t).carveouts]


@pytest.mark.parametrize("task_id", ALL_TASKS)
def test_rulebook_matches_the_original_engine_on_every_grid_state(task_id):
    task = load_task(task_id)
    predicate = compile_rulebook(task.ground_truth_rulebook(), task.schema)
    for state in task.schema.grid():
        expected = transaction_succeeds(
            Transaction(state["amount"], state["verified"], state["frozen"], state["premium"]),
            task.rule,
        )
        assert predicate(state) is expected, (task_id, state)


@pytest.mark.parametrize("task_id", ALL_TASKS)
def test_public_contract_is_unchanged(task_id):
    task = load_task(task_id)
    info = task.public_info()
    assert info["task_id"] == task_id
    assert info["hypothesis_form"] == "fields"
    assert "rule" not in info and "base_rule" not in info and "carveouts" not in info
    assert [f["name"] for f in info["fields"]] == ["amount", "verified", "frozen", "premium"]


@pytest.mark.parametrize("task_id", ALL_TASKS)
def test_oracle_scores_perfectly_and_baseline_reports_its_own_floor(task_id):
    task = load_task(task_id)
    oracle = score_rulebook(oracle_rulebook(task), task, probes=[])
    assert oracle["exact_rule_match"] is True
    assert oracle["decision_agreement"] == 1.0
    assert oracle["rule_recovery_iou"] == 1.0

    baseline = score_rulebook(baseline_0_rulebook(task), task, probes=[])
    assert baseline["semantically_equals_base_rule"] is True
    if task.carveouts:
        # Zero interaction must score zero on the exception, not 0.5 or 1.0.
        assert baseline["carveout_recall"] == 0.0


@pytest.mark.parametrize("task_id", EXCEPTION_TASKS)
def test_premium_bypass_is_scored_over_the_states_it_covers(task_id):
    """The four-property evaluator scores the exception with one boolean, so a
    submission that guesses `premium_bypass` correctly by chance is
    indistinguishable from one that established it. Grid recall is not."""
    task = load_task(task_id)
    regions = carveout_regions(task)
    assert regions["premium_bypass"], "the exception must cover at least one state"
    assert task.carveouts[0].polarity == "permitting"

    # A submission that ignores premium entirely: zero recall on the exception,
    # but still high decision agreement, which is the trap.
    ignores_premium = score_rulebook(baseline_0_rulebook(task), task, probes=[])
    assert ignores_premium["recall_by_polarity"]["permitting"]["recall"] == 0.0
    assert ignores_premium["decision_agreement"] > 0.5


def test_paraphrased_rulebooks_score_identically():
    """Different syntax, same carved region -> same score. No LLM judge needed."""
    task = load_task("transaction_hard_001")  # minimum_amount 25, premium bypass
    literal = oracle_rulebook(task)
    paraphrase = {
        "rules": [
            {"if": [{"field": "premium", "op": "!=", "value": False},
                    {"field": "frozen", "op": "in", "value": [True]}], "then": "fail"},
            {"if": [{"field": "premium", "op": "==", "value": "true"}], "then": "accept"},
            {"if": [{"field": "amount", "op": ">", "value": 24},
                    {"field": "verified", "op": "==", "value": "yes"},
                    {"field": "frozen", "op": "!=", "value": True}], "then": "success"},
        ],
        "default": "fail",
    }
    assert score_rulebook(paraphrase, task) == score_rulebook(literal, task)


def test_probe_coverage_separates_never_looked_from_looked_and_missed():
    task = load_task("transaction_hard_001")
    inside = {"amount": 0, "verified": False, "frozen": False, "premium": True}
    near = dict(inside, premium=False)  # one field away from the exception
    far = {"amount": 200, "verified": True, "frozen": False, "premium": False}

    hit = score_rulebook(baseline_0_rulebook(task), task, probes=[inside])
    assert hit["probe_coverage"]["premium_bypass"]["probes_inside"] == 1
    assert hit["any_counterexample_observed"] is True

    missed = score_rulebook(baseline_0_rulebook(task), task, probes=[near, far])
    assert missed["probe_coverage"]["premium_bypass"]["probes_inside"] == 0
    assert missed["probe_coverage"]["premium_bypass"]["near_misses"] == 1
    assert missed["any_counterexample_observed"] is False

    repeated = score_rulebook(baseline_0_rulebook(task), task, probes=[far, far, near])
    assert repeated["probes_run"] == 3 and repeated["repeated_probes"] == 1


def test_rulebook_rejects_unknown_fields_and_ops():
    schema = load_task("transaction_easy_001").schema
    with pytest.raises(RulebookError):
        compile_rulebook({"rules": [{"if": [{"field": "currency", "op": "==", "value": "usd"}],
                                     "then": "success"}]}, schema)
    with pytest.raises(RulebookError):
        compile_rulebook({"rules": [{"if": [{"field": "amount", "op": "~=", "value": 5}],
                                     "then": "success"}]}, schema)
    with pytest.raises(RulebookError):
        compile_rulebook({"rules": []}, schema)
    with pytest.raises(RulebookError):
        compile_rulebook("not an object", schema)


def test_mixed_type_comparison_does_not_crash_the_scorer():
    """A submission writing `amount > "web"` should score badly, not raise."""
    task = load_task("transaction_easy_001")
    metrics = score_rulebook(
        {"rules": [{"if": [{"field": "amount", "op": ">", "value": "web"}], "then": "success"}],
         "default": "fail"},
        task,
    )
    assert metrics["decision_agreement"] < 1.0


def test_grid_includes_threshold_neighbours():
    task = load_task("transaction_hard_001")  # minimum_amount 25
    amounts = {state["amount"] for state in task.schema.grid()}
    assert {24, 25, 26} <= amounts


def test_field_schema_rejects_bad_declarations():
    with pytest.raises(ValueError):
        parse_field({"name": "x", "type": "categorical", "values": ["only"]})
    with pytest.raises(ValueError):
        parse_field({"name": "x", "type": "number", "minimum": 10, "maximum": 5})
    with pytest.raises(ValueError):
        parse_field({"name": "x", "type": "number", "step": 0})
    with pytest.raises(ValueError):
        FieldSchema([])


def test_declared_fields_drive_the_grid():
    """A task can declare its own inputs; the grid follows the declaration."""
    schema = FieldSchema([
        parse_field({"name": "amount", "type": "number", "minimum": 0, "maximum": 100, "step": 50}),
        parse_field({"name": "verified", "type": "boolean"}),
        parse_field({"name": "channel", "type": "categorical", "values": ["web", "api"]}),
    ])
    assert schema.grid_size() == 3 * 2 * 2 == len(schema.grid())
    assert {s["channel"] for s in schema.grid()} == {"web", "api"}


def test_bad_task_files_are_rejected(tmp_path: Path):
    from benchmark.task_loader import load_task as load

    def write(name, payload):
        (tmp_path / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

    base = {"task_id": "t", "family": "transaction", "instruction": "i",
            "max_experiments": 5, "difficulty": "hard"}
    write("t", base)  # neither 'rule' nor 'fields'/'base_rule'
    with pytest.raises(ValueError):
        load("t", tmp_path)

    write("t", {**base, "rule": {"minimum_amount": 50}, "base_rule": {"rules": []}})
    with pytest.raises(ValueError):
        load("t", tmp_path)

    write("t", {**base, "fields": [{"name": "a", "type": "boolean"}],
                "base_rule": {"rules": [{"if": [{"field": "nope", "op": "==", "value": 1}],
                                          "then": "success"}]}})
    with pytest.raises(ValueError):
        load("t", tmp_path)

    write("t", {**base, "rule": {"minimum_amount": 900}})
    with pytest.raises(ValueError):
        load("t", tmp_path)


def test_loader_still_rejects_path_traversal():
    with pytest.raises(ValueError):
        load_task("../secret")
