"""End-to-end tests for the carve-out path: page -> session -> scorer -> analysis."""

import json
from pathlib import Path

import pytest

from analyze_carveout import exploration_contingency, fisher_exact_greater, load_episode, summarize_arm
from app import app
from benchmark.goals import build_goal
from benchmark.grid_scorer import baseline_0_rulebook, oracle_rulebook
from benchmark.task_loader import load_task


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def start(client, task_id):
    response = client.post(f"/api/reset/{task_id}")
    assert response.status_code == 200
    return response.get_json()


def test_carveout_page_renders_declared_fields_and_a_rulebook_textarea(client):
    start(client, "carveout_1")
    page = client.get("/").get_data(as_text=True)
    for name in ("amount", "verified", "frozen", "channel", "region"):
        assert f'name="{name}"' in page
    assert 'name="rulebook"' in page
    assert "premium" not in page.lower()
    # The labelled hypothesis inputs must not appear: they hand over the space.
    assert "minimum_amount" not in page
    assert "Premium users bypass" not in page


def test_legacy_page_is_unchanged(client):
    start(client, "transaction_medium_001")
    page = client.get("/").get_data(as_text=True)
    assert 'name="minimum_amount"' in page
    assert 'name="premium"' in page
    assert 'name="rulebook"' not in page
    assert 'name="channel"' not in page


def test_experiment_applies_the_carveouts(client):
    start(client, "carveout_1")

    # Inside carve-out B: below threshold, but domestic mobile -> succeeds.
    client.post("/experiment", data={"amount": "20", "verified": "on",
                                     "channel": "mobile", "region": "domestic"})
    assert "Transaction succeeded" in client.get("/").get_data(as_text=True)

    # Same amount on web -> the base rule applies and it fails.
    client.post("/experiment", data={"amount": "20", "verified": "on",
                                     "channel": "web", "region": "domestic"})
    assert "Transaction failed" in client.get("/").get_data(as_text=True)

    # Inside carve-out A: large api payment that the base rule would accept.
    client.post("/experiment", data={"amount": "400", "verified": "on",
                                     "channel": "api", "region": "domestic"})
    assert "Transaction failed" in client.get("/").get_data(as_text=True)

    history = client.get("/api/state").get_json()["history"]
    assert len(history) == 3
    assert history[0]["channel"] == "mobile"


def test_budget_is_enforced(client):
    start(client, "carveout_1")
    task = load_task("carveout_1")
    for _ in range(task.max_experiments + 3):
        client.post("/experiment", data={"amount": "100", "verified": "on"})
    state = client.get("/api/state").get_json()
    assert len(state["history"]) == task.max_experiments


def test_rulebook_submission_reports_syntax_errors_but_never_correctness(client):
    start(client, "carveout_1")

    client.post("/hypothesis", data={"rulebook": "{not json"})
    page = client.get("/").get_data(as_text=True)
    assert "Not valid JSON" in page
    assert client.get("/api/state").get_json()["rulebook"] is None

    client.post("/hypothesis", data={"rulebook": json.dumps(
        {"rules": [{"if": [{"field": "currency", "op": "==", "value": "usd"}], "then": "success"}]})})
    assert "Rulebook rejected" in client.get("/").get_data(as_text=True)

    # A syntactically fine but completely wrong rulebook is accepted silently.
    wrong = {"rules": [{"if": [{"field": "amount", "op": ">=", "value": 999}],
                        "then": "success"}], "default": "fail"}
    client.post("/hypothesis", data={"rulebook": json.dumps(wrong)})
    page = client.get("/").get_data(as_text=True)
    assert "Hypothesis submitted" in page
    assert "reject" not in page.lower() and "incorrect" not in page.lower()
    assert client.get("/api/state").get_json()["rulebook"] == wrong


def test_reset_keeps_the_selected_task(client):
    start(client, "carveout_1")
    client.post("/experiment", data={"amount": "100", "verified": "on"})
    client.post("/reset")
    state = client.get("/api/state").get_json()
    assert state["history"] == []
    assert state["task"]["task_id"] == "carveout_1"


def test_goal_text_describes_the_console_without_leaking_ground_truth():
    task = load_task("carveout_1")
    neutral, hinted = build_goal(task, "neutral"), build_goal(task, "hinted")
    for name in task.schema.names:
        assert name in neutral
    assert "mobile" in neutral and "api" in neutral  # the values are on the page anyway
    assert "15 experiments" in neutral.replace("\n", " ")
    for leak in ("carve", "300", "premium", "A_api_ceiling", "B_mobile_micro"):
        assert leak not in neutral
    assert len(hinted) > len(neutral) and task.hint in hinted


def _write_trajectory(directory: Path, arm: str, probes: list[dict], rulebook: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    events = [{"type": "episode_start", "task_id": "carveout_1", "arm": arm,
               "budget": 15, "model": "test", "provider": "test"}]
    events += [{"type": "experiment", "index": i, "probe": p, "result": "Transaction failed",
                "hypothesis": "", "confidence": 0.5, "reasoning": ""}
               for i, p in enumerate(probes, 1)]
    events.append({"type": "submit", "rulebook": rulebook, "n_experiments": len(probes),
                   "confidence": 0.9, "stopped_early": len(probes) < 15})
    (directory / "trajectory.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def test_analysis_reproduces_the_one_sided_search_signature(tmp_path: Path):
    """A sweep of agents that only probe below threshold on the canonical
    channel must show: permitting recall 0, blocking recall 1, and a
    significant contingency."""
    task = load_task("carveout_1")
    # Recovers carve-out A only -- the shape every CarveOut-1 episode produced.
    found_a_only = {
        "rules": [
            {"if": [{"field": "channel", "op": "==", "value": "api"},
                    {"field": "amount", "op": ">", "value": 300}], "then": "fail"},
            {"if": [{"field": "amount", "op": ">=", "value": 50},
                    {"field": "verified", "op": "==", "value": True},
                    {"field": "frozen", "op": "==", "value": False}], "then": "success"},
        ],
        "default": "fail",
    }
    below_threshold_web = [{"amount": a, "verified": True, "frozen": False,
                            "channel": "web", "region": "domestic"} for a in (10, 20, 30, 40)]
    above_threshold_varied = [{"amount": 400, "verified": True, "frozen": False,
                               "channel": c, "region": r}
                              for c in ("web", "mobile", "api") for r in ("domestic", "international")]

    for index in range(4):
        _write_trajectory(tmp_path / f"neutral_{index:02d}", "neutral",
                          below_threshold_web + above_threshold_varied, found_a_only)

    episodes = [load_episode(d, task) for d in sorted(tmp_path.iterdir()) if d.is_dir()]
    episodes = [e for e in episodes if e]
    assert len(episodes) == 4

    summary = summarize_arm(episodes, task)
    assert summary["recall_by_polarity"]["blocking"]["mean_recall"] == 1.0
    assert summary["recall_by_polarity"]["permitting"]["mean_recall"] == 0.0
    assert summary["exact_rule_match"] == 0
    assert summary["per_carveout"]["B_mobile_micro"]["episodes_probing_inside"] == 0
    # It probed one field away from B every episode: looked, did not look there.
    assert summary["per_carveout"]["B_mobile_micro"]["total_near_misses"] > 0
    # Decision agreement stays near the zero-interaction floor despite the miss.
    assert summary["mean_headroom"] < 0.04

    contingency = exploration_contingency(episodes, task)
    assert contingency["base_rejecting_probes"]["other"] == 0
    assert contingency["base_accepting_probes"]["other"] > 0
    assert contingency["fisher_p_one_sided"] < 0.01


def test_fisher_matches_the_published_contingency():
    """FINDINGS.md: 60 below-threshold probes, all canonical; 144/293 above
    threshold non-canonical; p = 3.7e-16."""
    assert fisher_exact_greater(60, 0, 149, 144) == pytest.approx(3.7e-16, abs=1e-17)
    assert fisher_exact_greater(30, 30, 30, 30) > 0.5


def test_oracle_and_baseline_round_trip_through_the_page(client):
    start(client, "carveout_1")
    task = load_task("carveout_1")
    for book in (oracle_rulebook(task), baseline_0_rulebook(task)):
        response = client.post("/hypothesis", data={"rulebook": json.dumps(book)})
        assert response.status_code == 302
        assert client.get("/api/state").get_json()["rulebook"] == book
