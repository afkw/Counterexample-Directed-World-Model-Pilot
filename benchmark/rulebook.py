"""Constrained rulebook DSL and deterministic compiler.

Ground truth and submitted hypotheses are written in the *same* language, so
scoring is a predicate comparison over an enumerated grid -- no LLM judge, and
two syntactically different rulebooks that carve the same region score
identically.

Format:
{
  "rules": [
    {"if": [{"field": "channel", "op": "==", "value": "api"},
            {"field": "amount",  "op": ">",  "value": 300}],
     "then": "fail"},
    {"if": [{"field": "amount", "op": ">=", "value": 50}], "then": "success"}
  ],
  "default": "fail"
}

Rules are checked in order and the first match wins. Each rule's "if" is a
conjunction; disjunction is expressed as multiple rules. Field names are
validated against the task's declared schema, so a rulebook that references a
field the console does not expose is rejected as a syntax error rather than
silently scoring zero.
"""

from __future__ import annotations

from typing import Any, Callable

from benchmark.fields import FieldSchema, State

OPS: dict[str, Callable[[Any, Any], bool]] = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "in": lambda a, b: a in b,
    "not in": lambda a, b: a not in b,
}

_TRUTHY: set[Any] = {"success", "succeed", "succeeds", "accept", "true", "pass", True, 1}


class RulebookError(ValueError):
    """Raised for a rulebook that cannot be compiled. Never for a wrong one."""


def _norm(value: Any) -> Any:
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "yes"):
            return True
        if low in ("false", "no"):
            return False
        return low
    return value


def _outcome(value: Any) -> bool:
    normalised = value.strip().lower() if isinstance(value, str) else value
    return normalised in _TRUTHY


Condition = tuple[str, str, Any]


def compile_rulebook(book: Any, schema: FieldSchema) -> Callable[[State], bool]:
    if not isinstance(book, dict):
        raise RulebookError("rulebook must be a JSON object")
    rules = book.get("rules")
    if not isinstance(rules, list) or not rules:
        raise RulebookError("rulebook.rules must be a non-empty list")

    compiled: list[tuple[list[Condition], bool]] = []
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict):
            raise RulebookError(f"rule {index}: must be an object")
        raw_conditions = rule.get("if", [])
        if isinstance(raw_conditions, dict):
            raw_conditions = [raw_conditions]
        if not isinstance(raw_conditions, list):
            raise RulebookError(f"rule {index}: 'if' must be an object or list")
        conditions: list[Condition] = []
        for condition in raw_conditions:
            if not isinstance(condition, dict):
                raise RulebookError(f"rule {index}: each condition must be an object")
            field = condition.get("field")
            op = str(condition.get("op", "==")).strip()
            if field not in schema:
                raise RulebookError(
                    f"rule {index}: unknown field {field!r}; allowed {list(schema.names)}"
                )
            if op not in OPS:
                raise RulebookError(f"rule {index}: unknown op {op!r}")
            value = condition.get("value")
            if op in ("in", "not in"):
                if not isinstance(value, (list, tuple)):
                    raise RulebookError(f"rule {index}: op {op!r} needs a list value")
                conditions.append((field, op, [_norm(v) for v in value]))
            else:
                conditions.append((field, op, _norm(value)))
        compiled.append((conditions, _outcome(rule.get("then", "fail"))))

    default = _outcome(book.get("default", "fail"))

    def predicate(state: State) -> bool:
        for conditions, outcome in compiled:
            try:
                if all(OPS[op](_norm(state[name]), value) for name, op, value in conditions):
                    return outcome
            except TypeError:
                # e.g. comparing a category to a number: that rule cannot fire
                continue
        return default

    return predicate


def validate_rulebook(book: Any, schema: FieldSchema) -> None:
    """Raise RulebookError if the book will not compile. Says nothing about correctness."""
    compile_rulebook(book, schema)


def conjunction(**conditions: Any) -> list[dict[str, Any]]:
    """Small helper for writing rulebooks in Python (tests, baselines)."""
    return [{"field": name, "op": "==", "value": value} for name, value in conditions.items()]
