from agents import make_agent
from agents.gemini_agent import GeminiAgent
from benchmark.task_loader import load_task
from environment import transaction_succeeds


class FakeGeminiClient:
    model = "fake-gemini"

    def __init__(self) -> None:
        self.calls = 0

    def generate_json(self, prompt: str) -> dict:
        self.calls += 1
        if self.calls == 1:
            return {
                "done": False,
                "confidence": 0.5,
                "next_experiment": {
                    "amount": 50,
                    "verified": True,
                    "frozen": False,
                    "premium": False,
                },
                "reason": "probe the default successful case",
            }
        return {
            "confidence": 1.0,
            "submitted_rule": {
                "minimum_amount": 50,
                "requires_verified": True,
                "requires_not_frozen": True,
                "premium_bypass": False,
            },
            "reason": "matches observations",
        }


def test_active_agent_is_reproducible_and_recovers_medium_rule() -> None:
    task = load_task("transaction_medium_001")
    agent = make_agent("active", task.rule)
    first = agent.run(lambda tx: transaction_succeeds(tx, task.rule), task.max_experiments, 7)
    second = agent.run(lambda tx: transaction_succeeds(tx, task.rule), task.max_experiments, 7)
    assert first == second
    assert first.rule == task.rule


def test_oracle_is_explicit_zero_experiment_ceiling() -> None:
    task = load_task("transaction_hard_001")
    result = make_agent("oracle", task.rule).run(lambda tx: False, task.max_experiments, 0)
    assert result.rule == task.rule
    assert result.experiments == []


def test_gemini_agent_uses_json_client_and_records_experiments() -> None:
    task = load_task("transaction_medium_001")
    client = FakeGeminiClient()
    result = GeminiAgent(task, client).run(lambda tx: transaction_succeeds(tx, task.rule), 1, 0)
    assert client.calls == 2
    assert result.rule == task.rule
    assert len(result.experiments) == 1
    assert result.observations == [True]
