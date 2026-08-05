from dataclasses import dataclass


@dataclass(frozen=True)
class Transaction:
    amount: float
    verified: bool
    frozen: bool


def transaction_succeeds(transaction: Transaction) -> bool:
    return (
        transaction.amount >= 50
        and transaction.verified
        and not transaction.frozen
    )