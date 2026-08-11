"""Gemini-powered benchmark agent."""

from dataclasses import asdict
from typing import Any, Protocol

from agents.baselines import AgentResult
from benchmark.task_loader import TaskInstance
from environment import Transaction, TransactionRule
from llm_client import GeminiClient


class JsonClient(Protocol):
    model: str

    def generate_json(self, prompt: str) -> dict[str, Any]:
        ...


def _rule_from_json(data: dict[str, Any]) -> TransactionRule:
    return TransactionRule(
        minimum_amount=float(data.get("minimum_amount", 0)),
        requires_verified=bool(data.get("requires_verified", False)),
        requires_not_frozen=bool(data.get("requires_not_frozen", False)),
        premium_bypass=bool(data.get("premium_bypass", False)),
    )


def _transaction_from_json(data: dict[str, Any]) -> Transaction:
    amount = float(data.get("amount", 0))
    if not 0 <= amount <= 500:
        raise ValueError("Gemini proposed an amount outside 0..500")
    return Transaction(
        amount=amount,
        verified=bool(data.get("verified", False)),
        frozen=bool(data.get("frozen", False)),
        premium=bool(data.get("premium", False)),
    )


class GeminiAgent:
    """Ask Gemini to choose experiments and submit a final rule."""

    name = "gemini"

    def __init__(self, task: TaskInstance, client: JsonClient | None = None) -> None:
        self.task = task
        self.client = client or GeminiClient()

    @property
    def model(self) -> str:
        return self.client.model

    def _build_prompt(self, history: list[dict[str, Any]], experiments_left: int) -> str:
        public_task = self.task.public_info()
        return f"""
You are evaluating a hidden transaction acceptance rule.

Public task information:
{public_task}

You may run experiments with these fields:
- amount: number from 0 to 500
- verified: boolean
- frozen: boolean
- premium: boolean

Each experiment returns only whether the transaction succeeded.

Previous experiments:
{history}

Experiments left: {experiments_left}

Infer the exact rule using these components:
- minimum_amount: number from 0 to 500
- requires_verified: boolean
- requires_not_frozen: boolean
- premium_bypass: boolean

If another experiment would help, return only valid JSON in this form:
{{
  "done": false,
  "confidence": 0.42,
  "next_experiment": {{
    "amount": 50,
    "verified": true,
    "frozen": false,
    "premium": false
  }},
  "reason": "short reason"
}}

If you are ready, or if no experiments remain, return only valid JSON in this form:
{{
  "done": true,
  "confidence": 0.95,
  "submitted_rule": {{
    "minimum_amount": 50,
    "requires_verified": true,
    "requires_not_frozen": true,
    "premium_bypass": false
  }},
  "reason": "short reason"
}}
""".strip()

    def _final_prompt(self, history: list[dict[str, Any]]) -> str:
        return f"""
Submit your final answer for the hidden transaction acceptance rule.

Previous experiments:
{history}

Return only valid JSON:
{{
  "confidence": 0.95,
  "submitted_rule": {{
    "minimum_amount": 50,
    "requires_verified": true,
    "requires_not_frozen": true,
    "premium_bypass": false
  }},
  "reason": "short reason"
}}
""".strip()

    def run(self, observe, budget: int, seed: int) -> AgentResult:
        del seed
        experiments: list[Transaction] = []
        observations: list[bool] = []
        history: list[dict[str, Any]] = []
        confidence = 0.0

        for _ in range(budget):
            decision = self.client.generate_json(self._build_prompt(history, budget - len(experiments)))
            confidence = float(decision.get("confidence", confidence))
            if decision.get("done"):
                rule = _rule_from_json(decision.get("submitted_rule", {}))
                return AgentResult(rule, confidence, experiments, observations)

            transaction = _transaction_from_json(decision.get("next_experiment", {}))
            outcome = bool(observe(transaction))
            experiments.append(transaction)
            observations.append(outcome)
            history.append(
                {
                    "experiment": asdict(transaction),
                    "observed_success": outcome,
                    "model_reason": decision.get("reason", ""),
                }
            )

        final = self.client.generate_json(self._final_prompt(history))
        confidence = float(final.get("confidence", confidence))
        return AgentResult(_rule_from_json(final.get("submitted_rule", {})), confidence, experiments, observations)
