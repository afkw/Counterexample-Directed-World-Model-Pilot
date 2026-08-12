"""Flask website used by human, Playwright, and BrowserGym episodes.

The experiment form is rendered from the active task's declared field schema,
so adding an input to a task is a JSON edit rather than a template edit.

Two hypothesis interfaces exist, chosen per task by `hypothesis_form`:

* `fields` -- the original labelled inputs (minimum amount, requires verified,
  ...). Kept so the nine shipped tasks and the Gemini agent are unchanged.
* `rulebook` -- a free-form JSON textarea. Carve-out tasks use this because
  labelled inputs hand the agent the entire hypothesis space: an agent can tick
  "premium users bypass the amount check" without ever running an experiment
  that touches a premium account. The rulebook form is validated for *syntax*
  only; the agent never learns anything about correctness from the page.
"""

import json
import os
import secrets
from typing import Any

from flask import Flask, abort, redirect, render_template, request, session, url_for

from benchmark.rulebook import RulebookError, validate_rulebook
from benchmark.task_loader import TaskInstance, list_tasks, load_task
from environment import Transaction, transaction_succeeds

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
DEFAULT_TASK_ID = "transaction_medium_001"


def get_history() -> list[dict[str, Any]]:
    history = session.get("history", [])
    return history if isinstance(history, list) else []


def active_task() -> TaskInstance:
    task_id = session.get("task_id", DEFAULT_TASK_ID)
    try:
        return load_task(task_id)
    except (FileNotFoundError, ValueError):
        session.clear()
        return load_task(DEFAULT_TASK_ID)


def submitted_hypothesis() -> Any:
    return session.get("rulebook") if session.get("rulebook") is not None else session.get("hypothesis")


@app.get("/")
def index():
    task = active_task()
    return render_template(
        "index.html",
        result=session.pop("last_result", None),
        hypothesis_submitted=submitted_hypothesis() is not None,
        rulebook_error=session.pop("rulebook_error", None),
        history=get_history(),
        task=task.public_info(),
        fields=task.schema.fields,
    )


@app.post("/experiment")
def experiment():
    task, history = active_task(), get_history()
    if len(history) >= task.max_experiments:
        session["last_result"] = "Experiment budget exhausted"
        return redirect(url_for("index"))

    raw = {
        field.name: request.form.get(field.name)
        for field in task.schema.fields
        if request.form.get(field.name) is not None
    }
    state = task.schema.coerce_state(raw)

    if task.is_legacy():
        # Preserve the original engine's behaviour bit-for-bit on legacy tasks.
        success = transaction_succeeds(
            Transaction(state["amount"], state["verified"], state["frozen"], state["premium"]),
            task.rule,
        )
    else:
        from benchmark.rulebook import compile_rulebook

        success = compile_rulebook(task.ground_truth_rulebook(), task.schema)(state)

    result = "Transaction succeeded" if success else "Transaction failed"
    history.append({**state, "result": result})
    session["history"], session["last_result"] = history, result
    return redirect(url_for("index"))


@app.post("/hypothesis")
def hypothesis():
    task = active_task()
    if task.hypothesis_form == "rulebook":
        return _submit_rulebook(task)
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


def _submit_rulebook(task: TaskInstance):
    try:
        book = json.loads(request.form.get("rulebook", ""))
    except json.JSONDecodeError as exc:
        session["rulebook_error"] = f"Not valid JSON: {exc}"
        return redirect(url_for("index"))
    try:
        # Syntax feedback only. Never say anything about correctness here.
        validate_rulebook(book, task.schema)
    except RulebookError as exc:
        session["rulebook_error"] = f"Rulebook rejected: {exc}"
        return redirect(url_for("index"))
    session["rulebook"] = book
    return redirect(url_for("index"))


@app.get("/api/state")
def state():
    """Evaluator-only state. Agents must not be directed to this endpoint."""
    return {
        "task": active_task().public_info(),
        "history": get_history(),
        "hypothesis": session.get("hypothesis"),
        "rulebook": session.get("rulebook"),
    }


@app.post("/api/reset/<task_id>")
def reset_task(task_id: str):
    if task_id not in list_tasks():
        abort(404)
    session.clear()
    session["task_id"] = task_id
    return {"status": "reset", "task": load_task(task_id).public_info()}


@app.post("/reset")
def reset():
    return reset_task(session.get("task_id", DEFAULT_TASK_ID))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
