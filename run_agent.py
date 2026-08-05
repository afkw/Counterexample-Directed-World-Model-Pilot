import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from playwright.sync_api import Page, sync_playwright

from llm_client import GeminiClient

load_dotenv()

MAX_EXPERIMENTS = 10
URL = "http://127.0.0.1:5000"


def build_prompt(history: list[dict[str, Any]]) -> str:
    history_text = json.dumps(history, indent=2)

    return f"""
You are studying a hidden transaction-acceptance rule.

You may run experiments by selecting:

- amount: a number from 0 to 500
- verified: true or false
- frozen: true or false

After each experiment, the environment reports only:

- Transaction succeeded
- Transaction failed

Your objective is to recover the exact hidden rule using as few
experiments as possible.

Previous observations:

{history_text}

Choose the next experiment that best distinguishes between competing
hypotheses. Change one variable at a time when testing a boundary or
condition.

Return only valid JSON in this exact structure:

{{
  "hypothesis": "Your current best rule",
  "confidence": 0.0,
  "next_experiment": {{
    "amount": 0,
    "verified": false,
    "frozen": false
  }},
  "reason": "Why this experiment is informative"
}}
""".strip()


def run_browser_experiment(
    page: Page,
    amount: float,
    verified: bool,
    frozen: bool,
) -> str:
    page.goto(URL)

    page.fill("#amount", str(amount))

    if verified:
        page.check("#verified")
    else:
        page.uncheck("#verified")

    if frozen:
        page.check("#frozen")
    else:
        page.uncheck("#frozen")

    page.click("#submit-transaction")
    return page.locator("#result").inner_text()


def validate_decision(decision: dict[str, Any]) -> None:
    required = {
        "hypothesis",
        "confidence",
        "next_experiment",
        "reason",
    }

    missing = required - decision.keys()
    if missing:
        raise ValueError(f"Missing response fields: {sorted(missing)}")

    experiment = decision["next_experiment"]

    for field in ("amount", "verified", "frozen"):
        if field not in experiment:
            raise ValueError(
                f"Missing experiment field: {field}"
            )

    amount = float(experiment["amount"])
    if not 0 <= amount <= 500:
        raise ValueError("Amount must be between 0 and 500")


def main() -> None:
    client = GeminiClient()
    history: list[dict[str, Any]] = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=False)
        page = browser.new_page()

        for step in range(1, MAX_EXPERIMENTS + 1):
            prompt = build_prompt(history)
            decision = client.generate_json(prompt)
            validate_decision(decision)

            experiment = decision["next_experiment"]

            amount = float(experiment["amount"])
            verified = bool(experiment["verified"])
            frozen = bool(experiment["frozen"])

            result = run_browser_experiment(
                page=page,
                amount=amount,
                verified=verified,
                frozen=frozen,
            )

            record = {
                "step": step,
                "hypothesis_before_experiment": decision["hypothesis"],
                "confidence": decision["confidence"],
                "reason": decision["reason"],
                "experiment": {
                    "amount": amount,
                    "verified": verified,
                    "frozen": frozen,
                },
                "observed_result": result,
            }

            history.append(record)

            print(f"\nStep {step}")
            print(f"Hypothesis: {decision['hypothesis']}")
            print(f"Confidence: {decision['confidence']}")
            print(f"Experiment: {record['experiment']}")
            print(f"Reason: {decision['reason']}")
            print(f"Result: {result}")

        browser.close()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = Path("results") / f"run_{timestamp}.json"

    output_path.write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved trace to {output_path}")


if __name__ == "__main__":
    main()