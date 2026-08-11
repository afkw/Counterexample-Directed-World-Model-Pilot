from environment import Transaction, TransactionRule, transaction_succeeds


def test_default_preserves_original_rule() -> None:
    assert transaction_succeeds(Transaction(50, True, False))
    assert not transaction_succeeds(Transaction(49, True, False))


def test_premium_bypass_keeps_freeze_safety_condition() -> None:
    rule = TransactionRule(100, True, True, True)
    assert transaction_succeeds(Transaction(1, False, False, True), rule)
    assert not transaction_succeeds(Transaction(500, True, True, True), rule)
