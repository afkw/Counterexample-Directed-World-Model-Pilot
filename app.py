from typing import Any

from flask import Flask, redirect, render_template, request, session, url_for

from environment import Transaction, transaction_succeeds

app = Flask(__name__)
app.secret_key = "local-research-pilot-key"


def get_history() -> list[dict[str, Any]]:
    history = session.get("history", [])
    return history if isinstance(history, list) else []


@app.get("/")
def index():
    return render_template(
        "index.html",
        result=session.pop("last_result", None),
        hypothesis_submitted=session.get("hypothesis") is not None,
        history=get_history(),
    )


@app.post("/experiment")
def experiment():
    try:
        amount = float(request.form["amount"])
    except (KeyError, ValueError):
        amount = 0.0

    verified = request.form.get("verified") == "on"
    frozen = request.form.get("frozen") == "on"

    transaction = Transaction(
        amount=amount,
        verified=verified,
        frozen=frozen,
    )

    success = transaction_succeeds(transaction)
    result = "Transaction succeeded" if success else "Transaction failed"

    history = get_history()
    history.append(
        {
            "amount": amount,
            "verified": verified,
            "frozen": frozen,
            "result": result,
        }
    )

    session["history"] = history
    session["last_result"] = result

    return redirect(url_for("index"))


@app.post("/hypothesis")
def hypothesis():
    try:
        minimum_amount = float(request.form["minimum_amount"])
    except (KeyError, ValueError):
        minimum_amount = -1.0

    session["hypothesis"] = {
        "minimum_amount": minimum_amount,
        "requires_verified": (
            request.form.get("requires_verified") == "on"
        ),
        "requires_not_frozen": (
            request.form.get("requires_not_frozen") == "on"
        ),
    }

    return redirect(url_for("index"))


@app.get("/api/state")
def state():
    """
    Evaluator-only endpoint.

    The agent should not be told to visit this endpoint.
    """
    return {
        "history": get_history(),
        "hypothesis": session.get("hypothesis"),
    }


@app.post("/reset")
def reset():
    session.clear()
    return {"status": "reset"}


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )