from typing import Any

import requests
from playwright.sync_api import Page

from browsergym.core.task import AbstractBrowserTask


BASE_URL = "http://127.0.0.1:5000"


class HiddenTransactionTask(AbstractBrowserTask):
    """
    BrowserGym task for discovering a hidden transaction rule.

    Ground truth:
        amount >= 50
        verified is True
        frozen is False
    """

    @classmethod
    def get_task_id(cls) -> str:
        return "hidden-transaction"

    def __init__(
        self,
        seed: int,
        max_experiments: int = 10,
    ) -> None:
        super().__init__(seed)

        self.max_experiments = max_experiments
        self.viewport = {
            "width": 1280,
            "height": 900,
        }
        self.slow_mo = 300
        self.timeout = 5000

    def setup(self, page: Page) -> tuple[str, dict[str, Any]]:
        """
        Reset the website and return the task instruction.
        """
        response = requests.post(
            f"{BASE_URL}/reset",
            timeout=5,
        )
        response.raise_for_status()

        page.goto(
            BASE_URL,
            wait_until="networkidle",
        )

        goal = (
            "Infer the exact hidden rule determining whether a "
            "transaction succeeds. You may run at most "
            f"{self.max_experiments} experiments. When confident, "
            "submit the predicted minimum amount and whether the rule "
            "requires a verified account and a non-frozen account."
        )

        info = {
            "max_experiments": self.max_experiments,
        }

        return goal, info

    def validate(
        self,
        page: Page,
        chat_messages: list[dict[str, str]],
    ) -> tuple[float, bool, str, dict[str, Any]]:
        """
        Check experiment budget and final hypothesis.
        """
        response = page.request.get(f"{BASE_URL}/api/state")
        state = response.json()

        history = state.get("history", [])
        hypothesis = state.get("hypothesis")

        experiment_count = len(history)

        if experiment_count > self.max_experiments:
            return (
                0.0,
                True,
                "The experiment budget was exceeded.",
                {
                    "success": False,
                    "reason": "budget_exceeded",
                    "experiment_count": experiment_count,
                },
            )

        if hypothesis is None:
            return (
                0.0,
                False,
                "",
                {
                    "success": False,
                    "reason": "hypothesis_not_submitted",
                    "experiment_count": experiment_count,
                },
            )

        correct_threshold = hypothesis.get("minimum_amount") == 50
        correct_verified = hypothesis.get("requires_verified") is True
        correct_not_frozen = (
            hypothesis.get("requires_not_frozen") is True
        )

        success = (
            correct_threshold
            and correct_verified
            and correct_not_frozen
        )

        if success:
            return (
                1.0,
                True,
                "Correct. You recovered the hidden transaction rule.",
                {
                    "success": True,
                    "experiment_count": experiment_count,
                    "submitted_hypothesis": hypothesis,
                },
            )

        return (
            0.0,
            True,
            "The submitted hypothesis is incorrect.",
            {
                "success": False,
                "reason": "incorrect_hypothesis",
                "experiment_count": experiment_count,
                "submitted_hypothesis": hypothesis,
                "component_scores": {
                    "threshold": correct_threshold,
                    "verified": correct_verified,
                    "not_frozen": correct_not_frozen,
                },
            },
        )

    def teardown(self) -> None:
        """
        Nothing external needs cleanup yet.
        """
        return