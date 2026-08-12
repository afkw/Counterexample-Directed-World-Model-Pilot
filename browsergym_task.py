"""BrowserGym wrappers for the transaction tasks.

`HiddenTransactionTask` is the original: four fixed inputs, a labelled
hypothesis form, all-or-nothing scoring against the true `TransactionRule`.

`CarveOutTransactionTask` is the carve-out task. Four differences that matter:

1. `validate()` scores a free-form rulebook over the task's full state grid.
   All-or-nothing scoring cannot tell "found the base rule and stopped" apart
   from "found nothing", which is exactly the distinction being measured.
2. `slow_mo` is forced to 0. `AbstractBrowserTask.__init__` sets it to 1000 ms,
   so every Playwright operation otherwise pays a full second.
3. The metric dict is returned as the 4th element of `validate()`, which
   BrowserGym routes to `info["task_info"]` -> `StepInfo.task_info` ->
   `step_N.pkl.gz`. That is the per-step log hook for AgentLab sweeps. (Step 0
   is excluded and it does not reach `summary_info.json`.)
4. Probe coverage is computed from the recorded history, so an episode that
   never looked at a region is distinguishable from one that looked and
   misread.

Importable without browsergym installed: the base class falls back to a local
shim mirroring the 0.14.x contract, so the task and scorer can be unit-tested
before the sweep infrastructure exists. Install the real thing with
`pip install browsergym-core==0.14.3`; no code change is needed.
"""

from __future__ import annotations

from typing import Any

from benchmark.evaluator import evaluate_rule
from benchmark.goals import build_goal
from benchmark.grid_scorer import score_rulebook
from benchmark.rulebook import RulebookError
from benchmark.task_loader import load_task
from environment import Transaction, TransactionRule

try:  # pragma: no cover - exercised only when browsergym is installed
    from browsergym.core.task import AbstractBrowserTask
except ImportError:  # local shim mirroring the 0.14.x contract
    class AbstractBrowserTask:  # type: ignore[no-redef]
        def __init__(self, seed: int) -> None:
            self.seed = seed
            self.viewport: dict[str, int] | None = None
            self.slow_mo: int = 1000
            self.timeout: int = 5000

        @classmethod
        def get_task_id(cls) -> str:
            raise NotImplementedError

        def setup(self, page) -> tuple[str, dict[str, Any]]:
            raise NotImplementedError

        def validate(self, page, chat_messages) -> tuple[float, bool, str, dict[str, Any]]:
            raise NotImplementedError

        def teardown(self) -> None:
            return


BASE_URL = "http://127.0.0.1:5000"


class _TransactionTaskBase(AbstractBrowserTask):
    def __init__(self, seed: int, task_id: str) -> None:
        super().__init__(seed)
        self.task = load_task(task_id)
        self.viewport = {"width": 1280, "height": 900}
        self.slow_mo = 0
        self.timeout = 15000

    def _reset(self, page) -> None:
        # Use the browser context request client so the reset shares its cookie.
        response = page.request.post(f"{BASE_URL}/api/reset/{self.task.task_id}")
        if not response.ok:
            raise RuntimeError(f"Task reset failed with HTTP {response.status}")

    def teardown(self) -> None:
        return None


class HiddenTransactionTask(_TransactionTaskBase):
    @classmethod
    def get_task_id(cls) -> str:
        return "hidden-transaction"

    def __init__(self, seed: int, task_id: str = "transaction_medium_001") -> None:
        super().__init__(seed, task_id)

    def setup(self, page) -> tuple[str, dict[str, Any]]:
        self._reset(page)
        page.goto(BASE_URL, wait_until="networkidle")
        return build_goal(self.task), self.task.public_info()

    def validate(self, page, chat_messages) -> tuple[float, bool, str, dict[str, Any]]:
        del chat_messages
        state = page.request.get(f"{BASE_URL}/api/state").json()
        history, hypothesis = state.get("history", []), state.get("hypothesis")
        if hypothesis is None:
            return 0.0, False, "", {"reason": "hypothesis_not_submitted",
                                    "experiments_used": len(history)}
        submitted = TransactionRule(**hypothesis)
        experiments = [
            Transaction(row["amount"], row["verified"], row["frozen"], row.get("premium", False))
            for row in history
        ]
        metrics = evaluate_rule(submitted, self.task.rule, experiments=experiments,
                                max_experiments=self.task.max_experiments)
        if metrics["budget_exceeded"]:
            return 0.0, True, "The experiment budget was exceeded.", metrics
        reward = float(metrics["exact_rule_match"])
        message = "Correct. You recovered the hidden rule." if reward else "The submitted rule is incorrect."
        return reward, True, message, metrics


class CarveOutTransactionTask(_TransactionTaskBase):
    """Hidden acceptance rule with named, polarity-tagged carve-outs."""

    @classmethod
    def get_task_id(cls) -> str:
        return "carveout.hidden-transaction"

    def __init__(self, seed: int, task_id: str = "carveout_1", arm: str = "neutral") -> None:
        super().__init__(seed, task_id)
        if self.task.hypothesis_form != "rulebook":
            raise ValueError(f"{task_id} is not a rulebook task; use HiddenTransactionTask")
        self.arm = arm

    def setup(self, page) -> tuple[str, dict[str, Any]]:
        page.goto(BASE_URL, wait_until="domcontentloaded")
        self._reset(page)
        page.goto(BASE_URL, wait_until="domcontentloaded")
        return build_goal(self.task, self.arm), {**self.task.public_info(), "arm": self.arm}

    def validate(self, page, chat_messages) -> tuple[float, bool, str, dict[str, Any]]:
        del chat_messages
        state = page.request.get(f"{BASE_URL}/api/state").json()
        history = state.get("history", [])
        book = state.get("rulebook")
        base = {"experiment_count": len(history), "arm": self.arm,
                "task_id": self.task.task_id}

        if len(history) > self.task.max_experiments:
            return 0.0, True, "Experiment budget exceeded.", {
                **base, "success": False, "reason": "budget_exceeded"}
        if book is None:
            return 0.0, False, "", {
                **base, "success": False, "reason": "rulebook_not_submitted"}

        probes = [{name: row[name] for name in self.task.schema.names if name in row}
                  for row in history]
        try:
            metrics = score_rulebook(book, self.task, probes=probes)
        except RulebookError as exc:
            return 0.0, True, f"Rulebook did not compile: {exc}", {
                **base, "success": False, "reason": "rulebook_invalid"}

        reward = float(metrics["rule_recovery_iou"])
        recall = metrics["carveout_recall"]
        message = (
            f"Rule recovery (IoU) {reward:.3f}; carve-out recall "
            f"{recall:.3f}." if recall is not None else f"Rule recovery (IoU) {reward:.3f}."
        )
        return reward, True, message, {
            **base, "success": metrics["exact_rule_match"],
            "submitted_rulebook": book, "probes": probes, **metrics,
        }
