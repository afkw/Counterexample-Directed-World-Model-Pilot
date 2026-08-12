"""Browser smoke test for the carve-out task. Requires a running Flask server.

    python app.py &
    python test_carveout_browsergym.py

Submits the oracle rulebook, so reward must be 1.0. If it is not, the page,
the session, or the scorer is broken -- not the agent.
"""

from browsergym.core.env import BrowserEnv

from benchmark.grid_scorer import baseline_0_rulebook, oracle_rulebook
from benchmark.task_loader import load_task
from browsergym_task import CarveOutTransactionTask
from run_carveout import apply_probe, submit_rulebook

TASK_ID = "carveout_1"


def main() -> None:
    task = load_task(TASK_ID)
    env = BrowserEnv(
        task_entrypoint=CarveOutTransactionTask,
        task_kwargs={"task_id": TASK_ID, "arm": "hinted"},
        headless=True,
    )
    try:
        observation, info = env.reset(seed=42)
        print("Goal:\n", observation["goal"])
        print("Info:", info)
        page = env.page

        # One probe in each carve-out, so probe_coverage has something to show.
        for probe in (
            {"amount": 100, "verified": True, "frozen": False, "channel": "web", "region": "domestic"},
            {"amount": 20, "verified": True, "frozen": False, "channel": "mobile", "region": "domestic"},
            {"amount": 400, "verified": True, "frozen": False, "channel": "api", "region": "domestic"},
        ):
            apply_probe(page, task, probe)
            page.click("#run-experiment")
            page.wait_for_selector("#result")
            print(f"  {probe} -> {page.locator('#result').inner_text().strip()}")

        error = submit_rulebook(page, oracle_rulebook(task))
        assert error is None, error

        reward, done, message, validation = env.task.validate(
            page=page, chat_messages=env.chat.messages
        )
        print("\nReward:", reward, "Done:", done)
        print("Message:", message)
        print("Carve-out recall:", validation["carveout_recall"])
        print("Probe coverage:", validation["probe_coverage"])
        assert reward == 1.0, "the oracle rulebook must score 1.0"

        # For contrast: what zero interaction would have scored.
        baseline = baseline_0_rulebook(task)
        print("\nBaseline 0 (zero interaction) is the floor to beat:", baseline)
    finally:
        env.close()


if __name__ == "__main__":
    main()
