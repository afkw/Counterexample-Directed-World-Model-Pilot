"""BrowserGym wrapper for a parameterized transaction task."""

from typing import Any

from playwright.sync_api import Page

from benchmark.evaluator import evaluate_rule
from benchmark.task_loader import load_task
from environment import Transaction, TransactionRule

try:
    from browsergym.core.task import AbstractBrowserTask
except ImportError as exc:  # pragma: no cover - gives a useful optional-dependency error
    raise RuntimeError("Install browser dependencies with: pip install -r requirements.txt") from exc

BASE_URL = "http://127.0.0.1:5000"


class HiddenTransactionTask(AbstractBrowserTask):
    @classmethod
    def get_task_id(cls) -> str:
        return "hidden-transaction"

    def __init__(self, seed: int, task_id: str = "transaction_medium_001") -> None:
        super().__init__(seed)
        self.task = load_task(task_id)

    def setup(self, page: Page) -> tuple[str, dict[str, Any]]:
        # Use the browser context request client so the reset shares its cookie.
        response = page.request.post(f"{BASE_URL}/api/reset/{self.task.task_id}")
        if not response.ok:
            raise RuntimeError(f"Task reset failed with HTTP {response.status}")
        page.goto(BASE_URL, wait_until="networkidle")
        goal = f"{self.task.instruction} You may run at most {self.task.max_experiments} experiments."
        return goal, self.task.public_info()

    def validate(self, page: Page, chat_messages: list[str]) -> tuple[float, bool, str, dict[str, Any]]:
        del chat_messages
        state = page.request.get(f"{BASE_URL}/api/state").json()
        history, hypothesis = state.get("history", []), state.get("hypothesis")
        if hypothesis is None:
            return 0.0, False, "", {"reason": "hypothesis_not_submitted", "experiments_used": len(history)}
        submitted = TransactionRule(**hypothesis)
        experiments = [Transaction(row["amount"], row["verified"], row["frozen"], row.get("premium", False)) for row in history]
        metrics = evaluate_rule(submitted, self.task.rule, experiments=experiments, max_experiments=self.task.max_experiments)
        if metrics["budget_exceeded"]:
            return 0.0, True, "The experiment budget was exceeded.", metrics
        reward = float(metrics["exact_rule_match"])
        message = "Correct. You recovered the hidden rule." if reward else "The submitted rule is incorrect."
        return reward, True, message, metrics

    def teardown(self) -> None:
        return None
