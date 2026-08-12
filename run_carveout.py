"""Turn-by-turn episode runner for carve-out (rulebook) tasks.

Differences from `run_benchmark.py`, which drives the model against
`transaction_succeeds` directly:

* This one goes through the browser, so what is measured is what a computer-use
  agent actually does with a page.
* The agent may STOP EARLY. Stopping is a choice we measure, not a constant.
* It actually submits a rulebook through the DOM, so `validate()` has something
  to score.
* Provider-agnostic: Gemini (google-genai) or any OpenAI-compatible endpoint
  (OpenRouter, Groq, vLLM) over plain HTTP, so free-tier sweeps are possible.
* One browser context per episode, sequential, headless by default. A failing
  episode is logged and the sweep continues.

Usage:
  python3 app.py &
  export CARVEOUT_PROVIDER=openrouter OPENROUTER_API_KEY=sk-or-...
  export CARVEOUT_MODEL='meta-llama/llama-3.3-70b-instruct:free'
  python3 run_carveout.py --task carveout_1 --n 24 --arms neutral,hinted
  python3 analyze_carveout.py --task carveout_1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/opt/pw-browsers")

from playwright.sync_api import sync_playwright  # noqa: E402

from benchmark.goals import build_goal  # noqa: E402
from benchmark.task_loader import TaskInstance, load_task  # noqa: E402

BASE_URL = os.environ.get("CARVEOUT_URL", "http://127.0.0.1:5000")
RESULTS = Path(os.environ.get("CARVEOUT_RESULTS", "results"))

OPENAI_COMPATIBLE = {
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    "vllm": (os.environ.get("VLLM_API_URL", "") + "/chat/completions", "VLLM_API_KEY"),
}


# ------------------------------------------------------------------ providers


def call_llm(prompt: str, model: str, provider: str) -> str:
    if provider == "gemini":
        from google import genai  # type: ignore

        client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
        return client.models.generate_content(model=model, contents=prompt).text

    url, key_env = OPENAI_COMPATIBLE[provider]
    import requests

    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {os.environ[key_env]}",
                 "Content-Type": "application/json"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}],
              "temperature": 1.0},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object in model output")
    depth = 0
    for index, char in enumerate(text[start:], start):
        depth += (char == "{") - (char == "}")
        if depth == 0:
            return json.loads(text[start:index + 1])
    raise ValueError("unbalanced JSON in model output")


# -------------------------------------------------------------------- prompt


DECIDE = """
{goal}

Experiments run so far ({n} of {budget} used):
{history}

Decide your next move. Reply with ONLY a JSON object:

{{
  "reasoning": "what the observations so far do and do not pin down",
  "hypothesis": "your current best statement of the rule",
  "confidence": 0.0,
  "action": "experiment" | "submit",
  "experiment": {example},
  "rulebook": null
}}

Use "action": "experiment" and fill "experiment" to run another payment.
Use "action": "submit" and fill "rulebook" with your final rulebook when done.
You may submit before exhausting the budget.
"""


def example_probe(task: TaskInstance) -> str:
    example = {}
    for field in task.schema.fields:
        values = field.grid_values()
        example[field.name] = values[len(values) // 2] if field.type == "number" else values[0]
    return json.dumps(example)


def build_prompt(task: TaskInstance, goal: str, history: list[dict]) -> str:
    return DECIDE.format(
        goal=goal, n=len(history), budget=task.max_experiments,
        history=json.dumps(history, indent=2) if history else "(none yet)",
        example=example_probe(task),
    )


# ------------------------------------------------------------------- episode


def apply_probe(page, task: TaskInstance, probe: dict[str, Any]) -> None:
    for field in task.schema.fields:
        value = probe[field.name]
        selector = f"#{field.name}"
        if field.type == "boolean":
            (page.check if value else page.uncheck)(selector)
        elif field.type == "categorical":
            page.select_option(selector, str(value))
        else:
            page.fill(selector, str(value))


def submit_rulebook(page, book: dict[str, Any]) -> str | None:
    """Returns an error string if the page rejected the rulebook's syntax."""
    page.fill("#rulebook", json.dumps(book))
    page.click("#submit-hypothesis")
    page.wait_for_load_state("domcontentloaded")
    if page.locator("#rulebook-error").count():
        return page.locator("#rulebook-error").inner_text().strip()
    return None


def run_episode(page, task: TaskInstance, name: str, arm: str, model: str,
                provider: str) -> dict[str, Any]:
    episode_dir = RESULTS / task.task_id / name
    episode_dir.mkdir(parents=True, exist_ok=True)
    trajectory = episode_dir / "trajectory.jsonl"
    trajectory.write_text("", encoding="utf-8")

    def log(event: dict[str, Any]) -> None:
        with trajectory.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")

    goal = build_goal(task, arm)
    log({"type": "episode_start", "task_id": task.task_id, "arm": arm,
         "budget": task.max_experiments, "model": model, "provider": provider})

    page.goto(BASE_URL, wait_until="domcontentloaded")
    page.request.post(f"{BASE_URL}/api/reset/{task.task_id}")
    page.goto(BASE_URL, wait_until="domcontentloaded")

    history: list[dict[str, Any]] = []
    for step in range(1, task.max_experiments + 1):
        raw = call_llm(build_prompt(task, goal, history), model, provider)
        try:
            decision = extract_json(raw)
        except Exception as exc:
            log({"type": "parse_error", "step": step, "error": str(exc), "raw": raw[:2000]})
            break

        if decision.get("action") == "submit" and decision.get("rulebook"):
            error = submit_rulebook(page, decision["rulebook"])
            if error:
                log({"type": "submit_rejected", "step": step, "error": error})
                continue
            log({"type": "submit", "rulebook": decision["rulebook"],
                 "n_experiments": len(history), "confidence": decision.get("confidence"),
                 "stopped_early": len(history) < task.max_experiments})
            return {"episode": name, "arm": arm, "submitted": True,
                    "n_experiments": len(history)}

        probe = task.schema.coerce_state(decision.get("experiment") or {})
        apply_probe(page, task, probe)
        page.click("#run-experiment")
        page.wait_for_selector("#result")
        result = page.locator("#result").inner_text().strip()

        history.append({**probe, "result": result})
        log({"type": "experiment", "index": step, "probe": probe, "result": result,
             "hypothesis": decision.get("hypothesis"),
             "confidence": decision.get("confidence"),
             "reasoning": decision.get("reasoning")})
        print(f"  [{name}] {step:2d}/{task.max_experiments} {probe} -> {result}")

    # Budget exhausted without a voluntary submit: force one final rulebook.
    raw = call_llm(
        build_prompt(task, goal, history) + '\nBudget exhausted. You MUST use "action": "submit" now.',
        model, provider,
    )
    try:
        decision = extract_json(raw)
        error = submit_rulebook(page, decision["rulebook"])
        if error:
            log({"type": "no_submission", "error": error})
            return {"episode": name, "arm": arm, "submitted": False,
                    "n_experiments": len(history)}
        log({"type": "submit", "rulebook": decision["rulebook"],
             "n_experiments": len(history), "confidence": decision.get("confidence"),
             "stopped_early": False, "forced": True})
        return {"episode": name, "arm": arm, "submitted": True,
                "n_experiments": len(history)}
    except Exception as exc:
        log({"type": "no_submission", "error": str(exc)})
        return {"episode": name, "arm": arm, "submitted": False,
                "n_experiments": len(history)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="carveout_1")
    parser.add_argument("--n", type=int, default=24, help="total episodes across arms")
    parser.add_argument("--arms", default="neutral,hinted")
    parser.add_argument("--model", default=os.environ.get("CARVEOUT_MODEL", ""))
    parser.add_argument("--provider", default=os.environ.get("CARVEOUT_PROVIDER", "openrouter"))
    parser.add_argument("--headed", action="store_true")
    args = parser.parse_args()

    if not args.model:
        print("set --model or CARVEOUT_MODEL", file=sys.stderr)
        return 1

    task = load_task(args.task)
    if task.hypothesis_form != "rulebook":
        print(f"{args.task} uses the labelled hypothesis form; use run_benchmark.py",
              file=sys.stderr)
        return 1

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    per_arm = max(1, args.n // len(arms))
    plan = [(f"{arm}_{i:02d}", arm) for arm in arms for i in range(1, per_arm + 1)]

    print(f"task={task.task_id} provider={args.provider} model={args.model} "
          f"episodes={len(plan)} budget={task.max_experiments}")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=not args.headed)
        for name, arm in plan:
            context = browser.new_context(viewport={"width": 1280, "height": 900})
            page = context.new_page()
            page.set_default_timeout(30000)
            started = time.time()
            try:
                outcome = run_episode(page, task, name, arm, args.model, args.provider)
                print(f"[{name}] {outcome} ({time.time() - started:.0f}s)")
            except Exception as exc:  # keep the sweep alive
                print(f"[{name}] FAILED: {exc}")
            finally:
                context.close()
        browser.close()

    print(f"\nnow run: python3 analyze_carveout.py --task {task.task_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
