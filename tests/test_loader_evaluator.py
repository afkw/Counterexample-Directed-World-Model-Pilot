import pytest

from benchmark.evaluator import evaluate_rule
from benchmark.task_loader import list_tasks, load_task
from environment import TransactionRule


def test_catalog_covers_all_difficulties() -> None:
    transaction_tasks = list_tasks(family="transaction")
    assert len(transaction_tasks) == 9
    assert {load_task(task_id).difficulty for task_id in transaction_tasks} == {"easy", "medium", "hard"}
    assert "rule" not in load_task(transaction_tasks[0]).public_info()


def test_loader_rejects_path_traversal() -> None:
    with pytest.raises(ValueError):
        load_task("../secret")


def test_evaluator_reports_exact_and_directional_errors() -> None:
    truth = TransactionRule(50, True, True, True)
    exact = evaluate_rule(truth, truth)
    broad = evaluate_rule(TransactionRule(0), truth)
    assert exact["exact_rule_match"] and exact["behavioral_accuracy"] == 1
    assert not broad["exact_rule_match"] and broad["overgeneralization_rate"] > 0
