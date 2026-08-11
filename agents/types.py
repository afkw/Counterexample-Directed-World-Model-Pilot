"""Shared agent result types."""

from dataclasses import dataclass

from environment import Transaction, TransactionRule


@dataclass(frozen=True)
class AgentResult:
    rule: TransactionRule
    confidence: float
    experiments: list[Transaction]
    observations: list[bool]
