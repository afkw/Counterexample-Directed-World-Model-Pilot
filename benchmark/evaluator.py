"""Rule-level and behavioral benchmark scoring."""

from dataclasses import asdict
from typing import Any, Iterable

from environment import Transaction, TransactionRule, transaction_succeeds


def evaluation_transactions(*rules: TransactionRule) -> list[Transaction]:
    amounts: set[float] = {0, 1, 10, 24, 25, 49, 50, 51, 74, 75, 99, 100, 149, 150, 151, 500}
    for rule in rules:
        amounts.update({max(0, rule.minimum_amount - 1), rule.minimum_amount, min(500, rule.minimum_amount + 1)})
    return [Transaction(a, v, f, p) for a in sorted(amounts) for v in (False, True) for f in (False, True) for p in (False, True)]


def evaluate_rule(submitted: TransactionRule, truth: TransactionRule, *, experiments: Iterable[Transaction] = (), max_experiments: int | None = None, confidence: float | None = None) -> dict[str, Any]:
    cases = evaluation_transactions(submitted, truth)
    actual = [transaction_succeeds(tx, truth) for tx in cases]
    predicted = [transaction_succeeds(tx, submitted) for tx in cases]
    components = {key: asdict(submitted)[key] == value for key, value in asdict(truth).items()}
    experiment_list = list(experiments)
    actual_failures, actual_successes = sum(not x for x in actual), sum(actual)
    false_positives = sum(p and not a for p, a in zip(predicted, actual, strict=True))
    false_negatives = sum(a and not p for p, a in zip(predicted, actual, strict=True))
    return {
        "exact_rule_match": all(components.values()),
        "component_scores": components,
        "component_accuracy": sum(components.values()) / len(components),
        "behavioral_accuracy": sum(a == p for a, p in zip(actual, predicted, strict=True)) / len(cases),
        "overgeneralization_rate": false_positives / actual_failures if actual_failures else 0.0,
        "undergeneralization_rate": false_negatives / actual_successes if actual_successes else 0.0,
        "exception_recall": float(submitted.premium_bypass == truth.premium_bypass),
        "experiments_used": len(experiment_list),
        "repeated_experiments": len(experiment_list) - len(set(experiment_list)),
        "budget_exceeded": max_experiments is not None and len(experiment_list) > max_experiments,
        "final_confidence": confidence,
    }
