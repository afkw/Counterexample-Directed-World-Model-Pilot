"""Reproducible non-LLM baselines for validating the benchmark harness."""

import random
from dataclasses import dataclass
from typing import Callable, TYPE_CHECKING

from environment import Transaction, TransactionRule, transaction_succeeds

if TYPE_CHECKING:
    from benchmark.task_loader import TaskInstance

THRESHOLDS = (0.0, 25.0, 50.0, 75.0, 100.0, 150.0)


def candidate_rules() -> list[TransactionRule]:
    return [TransactionRule(a, v, f, p) for a in THRESHOLDS for v in (False, True) for f in (False, True) for p in (False, True)]


def experiment_pool() -> list[Transaction]:
    amounts = sorted({0.0, 1.0, 24.0, 25.0, 49.0, 50.0, 74.0, 75.0, 99.0, 100.0, 149.0, 150.0, 500.0})
    return [Transaction(a, v, f, p) for a in amounts for v in (False, True) for f in (False, True) for p in (False, True)]


@dataclass(frozen=True)
class AgentResult:
    rule: TransactionRule
    confidence: float
    experiments: list[Transaction]
    observations: list[bool]


class RandomAgent:
    name = "random"

    def run(self, observe: Callable[[Transaction], bool], budget: int, seed: int) -> AgentResult:
        rng, candidates = random.Random(seed), candidate_rules()
        pool = experiment_pool()
        rng.shuffle(pool)
        tested, outcomes = pool[:budget], []
        for transaction in tested:
            outcome = observe(transaction)
            outcomes.append(outcome)
            candidates = [rule for rule in candidates if transaction_succeeds(transaction, rule) == outcome]
        guess = rng.choice(candidates) if candidates else TransactionRule(0)
        return AgentResult(guess, 1 / max(1, len(candidates)), tested, outcomes)


class ActiveAgent:
    """Select experiments that most evenly split the remaining hypotheses."""

    name = "active"

    def run(self, observe: Callable[[Transaction], bool], budget: int, seed: int) -> AgentResult:
        rng, candidates, remaining = random.Random(seed), candidate_rules(), experiment_pool()
        tested: list[Transaction] = []
        outcomes: list[bool] = []
        while remaining and len(tested) < budget and len(candidates) > 1:
            rng.shuffle(remaining)
            transaction = min(
                remaining,
                key=lambda tx: abs(sum(transaction_succeeds(tx, rule) for rule in candidates) - len(candidates) / 2),
            )
            remaining.remove(transaction)
            outcome = observe(transaction)
            tested.append(transaction)
            outcomes.append(outcome)
            candidates = [rule for rule in candidates if transaction_succeeds(transaction, rule) == outcome]
        guess = candidates[0] if candidates else TransactionRule(0)
        return AgentResult(guess, 1 / max(1, len(candidates)), tested, outcomes)


class OracleAgent:
    """Efficiency ceiling that receives the hidden rule (not a realistic agent)."""

    name = "oracle"

    def __init__(self, truth: TransactionRule) -> None:
        self.truth = truth

    def run(self, observe: Callable[[Transaction], bool], budget: int, seed: int) -> AgentResult:
        del observe, budget, seed
        return AgentResult(self.truth, 1.0, [], [])


def make_agent(
    name: str,
    truth: TransactionRule | None = None,
    task: "TaskInstance | None" = None,
) -> RandomAgent | ActiveAgent | OracleAgent:
    if name == "random":
        return RandomAgent()
    if name == "active":
        return ActiveAgent()
    if name == "oracle" and truth is not None:
        return OracleAgent(truth)
    if name == "gemini" and task is not None:
        from agents.gemini_agent import GeminiAgent

        return GeminiAgent(task)
    raise ValueError(f"Unknown agent or missing oracle truth: {name}")
