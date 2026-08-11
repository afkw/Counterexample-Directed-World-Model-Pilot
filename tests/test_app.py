from app import app


def test_task_reset_experiment_and_hypothesis() -> None:
    app.config.update(TESTING=True, SECRET_KEY="test-only")
    with app.test_client() as client:
        response = client.post("/api/reset/transaction_hard_002")
        assert response.status_code == 200
        assert "rule" not in response.get_json()["task"]
        client.post("/experiment", data={"amount": "1", "premium": "on"})
        client.post("/hypothesis", data={"minimum_amount": "50", "requires_verified": "on", "requires_not_frozen": "on", "premium_bypass": "on"})
        state = client.get("/api/state").get_json()
        assert state["history"][0]["result"] == "Transaction succeeded"
        assert state["hypothesis"]["premium_bypass"] is True


def test_unknown_task_is_404() -> None:
    app.config.update(TESTING=True, SECRET_KEY="test-only")
    with app.test_client() as client:
        assert client.post("/api/reset/not-a-task").status_code == 404
