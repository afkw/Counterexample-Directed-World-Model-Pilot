"""Flask website used by human, Playwright, and BrowserGym episodes."""

import os
import secrets
from typing import Any

from flask import Flask, abort, redirect, render_template, request, session, url_for

from benchmark.task_loader import list_tasks, load_task
from environment import Transaction, transaction_succeeds

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
DEFAULT_TASK_ID = "transaction_medium_001"


def get_history() -> list[dict[str, Any]]:
    history = session.get("history", [])
    return history if isinstance(history, list) else []


def active_task():
    task_id = session.get("task_id", DEFAULT_TASK_ID)
    try:
        return load_task(task_id)
    except (FileNotFoundError, ValueError):
        session.clear()
        return load_task(DEFAULT_TASK_ID)


@app.get("/")
def index():
    task = active_task()
    return render_template("index.html", result=session.pop("last_result", None), hypothesis_submitted=session.get("hypothesis") is not None, history=get_history(), task=task.public_info())


@app.post("/experiment")
def experiment():
    task, history = active_task(), get_history()
    if len(history) >= task.max_experiments:
        session["last_result"] = "Experiment budget exhausted"
        return redirect(url_for("index"))
    try:
        amount = float(request.form["amount"])
    except (KeyError, ValueError):
        amount = 0.0
    transaction = Transaction(amount, request.form.get("verified") == "on", request.form.get("frozen") == "on", request.form.get("premium") == "on")
    success = transaction_succeeds(transaction, task.rule)
    result = "Transaction succeeded" if success else "Transaction failed"
    history.append({**transaction.__dict__, "result": result})
    session["history"], session["last_result"] = history, result
    return redirect(url_for("index"))


@app.post("/hypothesis")
def hypothesis():
    try:
        minimum_amount = float(request.form["minimum_amount"])
    except (KeyError, ValueError):
        minimum_amount = -1.0
    session["hypothesis"] = {
        "minimum_amount": minimum_amount,
        "requires_verified": request.form.get("requires_verified") == "on",
        "requires_not_frozen": request.form.get("requires_not_frozen") == "on",
        "premium_bypass": request.form.get("premium_bypass") == "on",
    }
    return redirect(url_for("index"))


@app.get("/api/state")
def state():
    """Evaluator-only state. Agents must not be directed to this endpoint."""
    return {"task": active_task().public_info(), "history": get_history(), "hypothesis": session.get("hypothesis")}


@app.post("/api/reset/<task_id>")
def reset_task(task_id: str):
    if task_id not in list_tasks():
        abort(404)
    session.clear()
    session["task_id"] = task_id
    return {"status": "reset", "task": load_task(task_id).public_info()}


@app.post("/reset")
def reset():
    return reset_task(DEFAULT_TASK_ID)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
