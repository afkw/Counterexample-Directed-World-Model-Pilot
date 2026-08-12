"""Express the original four-field TransactionRule in the rulebook DSL.

This keeps the nine shipped tasks working unchanged while letting the scorer
speak one language. `tests/test_legacy_equivalence.py` proves the conversion
agrees with `environment.transaction_succeeds` on every state of the grid, so
the generalised engine is a strict superset of the original behaviour.
"""

from __future__ import annotations

from typing import Any

from environment import TransactionRule

LEGACY_FIELD_NAMES = ("amount", "verified", "frozen", "premium")


def legacy_field_specs(rule: TransactionRule) -> list[dict[str, Any]]:
    """Field declarations matching the original console, with a grid dense
    enough to catch off-by-one threshold errors."""
    threshold = float(rule.minimum_amount)
    include = [v for v in (threshold - 1, threshold, threshold + 1) if 0 <= v <= 500]
    return [
        {"name": "amount", "type": "number", "minimum": 0, "maximum": 500,
         "step": 10, "include": include},
        {"name": "verified", "type": "boolean"},
        {"name": "frozen", "type": "boolean"},
        {"name": "premium", "type": "boolean"},
    ]


def legacy_base_rule(rule: TransactionRule) -> dict[str, Any]:
    conditions: list[dict[str, Any]] = [
        {"field": "amount", "op": ">=", "value": rule.minimum_amount}
    ]
    if rule.requires_verified:
        conditions.append({"field": "verified", "op": "==", "value": True})
    if rule.requires_not_frozen:
        conditions.append({"field": "frozen", "op": "==", "value": False})
    return {"rules": [{"if": conditions, "then": "success"}], "default": "fail"}


def legacy_carveouts(rule: TransactionRule) -> list[dict[str, Any]]:
    """`premium_bypass` is the original benchmark's only exception.

    It is *permitting* (it accepts payments the base conjunction rejects) and
    prior-violating (it contradicts the amount threshold the agent infers
    first) -- exactly the direction CarveOut-1 found agents never probe. Naming
    it as a carve-out rather than a boolean makes its recall measurable over
    the states it actually covers instead of a single true/false comparison.
    """
    if not rule.premium_bypass:
        return []
    rules: list[dict[str, Any]] = []
    if rule.requires_not_frozen:
        rules.append({
            "if": [{"field": "premium", "op": "==", "value": True},
                   {"field": "frozen", "op": "==", "value": True}],
            "then": "fail",
        })
    rules.append({
        "if": [{"field": "premium", "op": "==", "value": True}],
        "then": "success",
    })
    return [{
        "name": "premium_bypass",
        "polarity": "permitting",
        "prior": "violating",
        "rules": rules,
    }]
