"""Run reproducible benchmark episodes and write JSONL results/traces."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from agents import make_agent
from benchmark.evaluator import evaluate_rule
from benchmark.task_loader import list_tasks, load_task
from environment import Transaction, transaction_succeeds


def run_episode(
    task_id: str,
    agent_name: str,
    seed: int,
    trace_directory: Path,
    experiment_budget: int | None = None,
) -> dict[str, Any]:
    task = load_task(task_id)
    agent = make_agent(agent_name, task.rule, task)
    max_experiments = min(task.max_experiments, experiment_budget) if experiment_budget else task.max_experiments
    result = agent.run(lambda tx: transaction_succeeds(tx, task.rule), max_experiments, seed)
    metrics = evaluate_rule(result.rule, task.rule, experiments=result.experiments, max_experiments=max_experiments, confidence=result.confidence)
    run_id = f"{agent_name}-{task_id}-seed-{seed}"
    trace_directory.mkdir(parents=True, exist_ok=True)
    trace_path = trace_directory / f"{run_id}.json"
    trace = {
        "run_id": run_id, "task": task.public_info(),
        "steps": [
            {"step": index, "experiment": asdict(tx), "observed_success": outcome}
            for index, (tx, outcome) in enumerate(zip(result.experiments, result.observations, strict=True), 1)
        ],
        "submitted_rule": asdict(result.rule),
    }
    trace_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
    return {
        "run_id": run_id, "task_id": task_id, "difficulty": task.difficulty,
        "agent": agent_name, "model": getattr(agent, "model", "none"), "seed": seed,
        **metrics, "submitted_rule": asdict(result.rule),
        "trace_path": trace_path.as_posix(),
    }


def summarize(results: list[dict[str, Any]]) -> None:
    print("\nagent     episodes  exact   behavior  overgen  experiments")
    for name in sorted({row["agent"] for row in results}):
        rows = [row for row in results if row["agent"] == name]
        print(f"{name:<10}{len(rows):>8}  {mean(r['exact_rule_match'] for r in rows):>5.1%}  {mean(r['behavioral_accuracy'] for r in rows):>8.1%}  {mean(r['overgeneralization_rate'] for r in rows):>7.1%}  {mean(r['experiments_used'] for r in rows):>11.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("random", "active", "oracle", "gemini", "all"), default="all")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"))
    parser.add_argument("--task", action="append", dest="tasks")
    parser.add_argument("--max-experiments", type=int, help="Optional per-episode cap for smoke tests and paid model runs.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.max_experiments is not None and args.max_experiments < 1:
        parser.error("--max-experiments must be positive")
    task_ids = args.tasks or list_tasks(args.difficulty)
    unknown = [task_id for task_id in task_ids if task_id not in list_tasks()]
    if unknown:
        parser.error(f"unknown tasks: {', '.join(unknown)}")
    agents = ("random", "active", "oracle") if args.agent == "all" else (args.agent,)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = args.output or Path("results") / f"benchmark_{stamp}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    trace_directory = Path("traces") / stamp
    rows = [
        run_episode(task_id, agent, seed, trace_directory, args.max_experiments)
        for agent in agents
        for task_id in task_ids
        for seed in range(args.seeds)
    ]
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    summarize(rows)
    print(f"\nSaved {len(rows)} episodes to {output}")


if __name__ == "__main__":
    main()
