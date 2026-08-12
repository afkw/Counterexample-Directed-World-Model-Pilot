"""Per-task input schema.

Karthik's original benchmark hard-codes four inputs (amount, verified, frozen,
premium) in `environment.Transaction`. A carve-out task needs inputs whose
relevance is not signalled -- channel, region -- and future tasks will need
others. So the input schema becomes per-task data instead of a dataclass:
each task declares its fields, and the experiment form, the rulebook DSL's
allowed fields, and the scoring grid are all derived from that declaration.

A `State` is a plain dict keyed by field name. `state_key` gives a hashable
form for set membership and de-duplication.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Iterator, Literal, Sequence

FieldType = Literal["number", "boolean", "categorical"]

State = dict[str, Any]


@dataclass(frozen=True)
class FieldSpec:
    """One console input, plus the values the scorer enumerates for it."""

    name: str
    type: FieldType
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    include: tuple[float, ...] = ()
    values: tuple[Any, ...] = ()

    def grid_values(self) -> tuple[Any, ...]:
        if self.type == "boolean":
            return (False, True)
        if self.type == "categorical":
            return self.values
        assert self.minimum is not None and self.maximum is not None
        step = self.step or 1
        points: list[float] = []
        current = self.minimum
        while current <= self.maximum + 1e-9:
            points.append(round(current, 6))
            current += step
        for extra in self.include:
            if self.minimum <= extra <= self.maximum:
                points.append(float(extra))
        # int-normalise so 50.0 and 50 do not both appear in the grid
        normalised = {int(p) if float(p).is_integer() else float(p) for p in points}
        return tuple(sorted(normalised))

    def coerce(self, raw: Any) -> Any:
        """Turn a form value / JSON value into the field's canonical type."""
        if self.type == "boolean":
            if isinstance(raw, str):
                return raw.strip().lower() in {"on", "true", "yes", "1"}
            return bool(raw)
        if self.type == "number":
            value = float(raw)
            if self.minimum is not None:
                value = max(self.minimum, value)
            if self.maximum is not None:
                value = min(self.maximum, value)
            return int(value) if value.is_integer() else value
        text = str(raw).strip().lower()
        return text if text in {str(v).lower() for v in self.values} else self.values[0]

    def default(self) -> Any:
        if self.type == "boolean":
            return False
        if self.type == "number":
            return self.minimum if self.minimum is not None else 0
        return self.values[0]

    def public(self) -> dict[str, Any]:
        """Agent-visible description. Never reveals which fields matter."""
        info: dict[str, Any] = {"name": self.name, "type": self.type}
        if self.type == "number":
            info["minimum"], info["maximum"] = self.minimum, self.maximum
        if self.type == "categorical":
            info["values"] = list(self.values)
        return info


def parse_field(data: dict[str, Any]) -> FieldSpec:
    name = str(data["name"])
    kind = data.get("type", "boolean")
    if kind not in {"number", "boolean", "categorical"}:
        raise ValueError(f"field {name!r}: unknown type {kind!r}")
    if kind == "categorical":
        values = tuple(str(v).lower() for v in data.get("values", ()))
        if len(values) < 2:
            raise ValueError(f"field {name!r}: categorical needs >= 2 values")
        return FieldSpec(name=name, type=kind, values=values)
    if kind == "number":
        minimum, maximum = float(data.get("minimum", 0)), float(data.get("maximum", 500))
        if maximum <= minimum:
            raise ValueError(f"field {name!r}: maximum must exceed minimum")
        step = float(data.get("step", 10))
        if step <= 0:
            raise ValueError(f"field {name!r}: step must be positive")
        include = tuple(float(v) for v in data.get("include", ()))
        return FieldSpec(name, kind, minimum, maximum, step, include)
    return FieldSpec(name=name, type=kind)


class FieldSchema:
    """Ordered collection of FieldSpecs with grid enumeration."""

    def __init__(self, fields: Sequence[FieldSpec]) -> None:
        if not fields:
            raise ValueError("a task needs at least one field")
        names = [f.name for f in fields]
        if len(set(names)) != len(names):
            raise ValueError("duplicate field names")
        self.fields = tuple(fields)
        self.names = tuple(names)
        self._by_name = {f.name: f for f in fields}

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __getitem__(self, name: str) -> FieldSpec:
        return self._by_name[name]

    def enumerate(self) -> Iterator[State]:
        axes = [f.grid_values() for f in self.fields]
        for combination in product(*axes):
            yield dict(zip(self.names, combination, strict=True))

    def grid(self) -> tuple[State, ...]:
        return tuple(self.enumerate())

    def grid_size(self) -> int:
        size = 1
        for field in self.fields:
            size *= len(field.grid_values())
        return size

    def coerce_state(self, raw: dict[str, Any]) -> State:
        """Build a full, validated state from partial/untyped input."""
        state: State = {}
        for field in self.fields:
            if field.name in raw and raw[field.name] is not None:
                try:
                    state[field.name] = field.coerce(raw[field.name])
                except (TypeError, ValueError):
                    state[field.name] = field.default()
            else:
                state[field.name] = field.default()
        return state

    def public(self) -> list[dict[str, Any]]:
        return [f.public() for f in self.fields]


def state_key(state: State) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(state.items()))
