from browsergym.core.env import BrowserEnv

from browsergym_task import HiddenTransactionTask


def main() -> None:
    env = BrowserEnv(
        task_entrypoint=HiddenTransactionTask,
        task_kwargs={
            "max_experiments": 10,
        },
        headless=False,
        slow_mo=300,
    )

    try:
        observation, info = env.reset(seed=42)

        print("Environment started.")
        print("Goal:", observation["goal"])
        print("Info:", info)

        # Use Playwright directly for this smoke test.
        page = env.page

        # Experiment 1: known successful case.
        page.fill("#amount", "100")
        page.check("#verified")
        page.uncheck("#frozen")
        page.click("#run-experiment")
        page.wait_for_load_state("networkidle")

        result = page.locator("#result").inner_text()
        print("Experiment result:", result)

        # Submit the correct final hypothesis.
        page.fill("#minimum-amount", "50")
        page.check("#requires-verified")
        page.check("#requires-not-frozen")
        page.click("#submit-hypothesis")
        page.wait_for_load_state("networkidle")

        reward, done, message, validation_info = env.task.validate(
            page=page,
            chat_messages=env.chat.messages,
        )

        print("Reward:", reward)
        print("Done:", done)
        print("Message:", message)
        print("Validation:", validation_info)

    finally:
        env.close()


if __name__ == "__main__":
    main()