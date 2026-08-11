"""Domain model for the configurable hidden transaction environment."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Transaction:
    amount: float
    verified: bool
    frozen: bool
    premium: bool = False


@dataclass(frozen=True)
class TransactionRule:
    minimum_amount: float
    requires_verified: bool = False
    requires_not_frozen: bool = False
    premium_bypass: bool = False


def transaction_succeeds(
    transaction: Transaction,
    rule: TransactionRule | None = None,
) -> bool:
    """Apply a rule. The default preserves the original pilot behavior."""
    rule = rule or TransactionRule(50, True, True)

    # Premium bypasses the amount and verification checks, but a required
    # non-frozen condition remains a safety constraint.
    if rule.premium_bypass and transaction.premium:
        return not (rule.requires_not_frozen and transaction.frozen)
    if transaction.amount < rule.minimum_amount:
        return False
    if rule.requires_verified and not transaction.verified:
        return False
    if rule.requires_not_frozen and transaction.frozen:
        return False
    return True
