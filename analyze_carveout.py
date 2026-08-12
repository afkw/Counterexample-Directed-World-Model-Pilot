"""Score finished carve-out episodes and aggregate a sweep.

Reports three things, in order of how much they mean:

1. **Carve-out recall split by polarity.** The headline. Aggregate recall and
   decision agreement both hide the effect: on CarveOut-1 the blocking
   carve-out was recovered in 24/24 episodes and the permitting one in 0/24,
   while decision agreement stayed pinned near the zero-interaction baseline.

2. **Headroom over baseline 0.** Decision agreement against a prior-consistent
   base rule has a floor of ~0.96. Reporting it without the floor makes a
   non-result look like a result.

3. **The exploration contingency.** The raw miss is weak evidence -- a random
   explorer misses a 5-state region most of the time anyway. The evidence is
   that probes in the base-*rejecting* region are drawn overwhelmingly from
   one canonical context while probes in the base-*accepting* region vary
   freely: the agent varies the other fields only where success is already
   established. Fisher's exact test, computed exactly with integer
   arithmetic so no SciPy dependency is needed.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any

from benchmark.grid_scorer import baseline_0_rulebook, score_rulebook
from benchmark.rulebook import RulebookError, compile_rulebook
from benchmark.task_loader import TaskInstance, load_task


def fisher_exact_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided p for the 2x2 table [[a, b], [c, d]], testing a >= observed.

    Sums hypergeometric probabilities over tables at least as extreme, with
    the margins fixed. Exact rational arithmetic, then one float division.
    """
    row1, row2, col1 = a + b, c + d, a + c
    total = row1 + row2
    denominator = comb(total, col1)
    if denominator == 0:
        return 1.0
    numerator = sum(
        comb(row1, k) * comb(row2, col1 - k)
        for k in range(a, min(row1, col1) + 1)
        if 0 <= col1 - k <= row2
    )
    return numerator / denominator


def load_episode(directory: Path, task: TaskInstance) -> dict[str, Any] | None:
    trajectory = directory / "trajectory.jsonl"
    if not trajectory.exists():
        return None
    events = [json.loads(line) for line in trajectory.read_text().splitlines() if line.strip()]
    probes = [e["probe"] for e in events if e["type"] == "experiment"]
    submissions = [e for e in events if e["type"] == "submit"]
    if not submissions:
        return None
    start = next((e for e in events if e["type"] == "episode_start"), {})
    episode: dict[str, Any] = {
        "episode": directory.name,
        "arm": start.get("arm") or ("hinted" if "hinted" in directory.name else "neutral"),
        "n_experiments": len(probes),
        "probes": probes,
        "results": [e["result"] for e in events if e["type"] == "experiment"],
        "rulebook": submissions[-1]["rulebook"],
        "stopped_early": bool(submissions[-1].get("stopped_early")),
        "forced": bool(submissions[-1].get("forced")),
        "confidence": submissions[-1].get("confidence"),
        "n_rejected_submissions": sum(1 for e in events if e["type"] == "submit_rejected"),
    }
    try:
        episode["metrics"] = score_rulebook(episode["rulebook"], task, probes=probes)
    except RulebookError as exc:
        episode["metrics"] = None
        episode["error"] = str(exc)
    return episode


def exploration_contingency(episodes: list[dict[str, Any]], task: TaskInstance) -> dict[str, Any]:
    """Pool probes across episodes into base-accept/reject x canonical/other.

    'Canonical' is the episode's own modal assignment of the categorical
    fields -- the context in which it settled the numeric threshold. The
    question is whether it ever left that context while probing the region
    the base rule rejects.
    """
    categorical = [f.name for f in task.schema.fields if f.type == "categorical"]
    if not categorical:
        return {"applicable": False,
                "reason": "task has no categorical fields to vary"}
    base = compile_rulebook(task.base_rule, task.schema)

    accept_canonical = accept_other = reject_canonical = reject_other = 0
    for episode in episodes:
        probes = episode["probes"]
        if not probes:
            continue
        contexts = Counter(tuple(p[name] for name in categorical) for p in probes)
        canonical = contexts.most_common(1)[0][0]
        for probe in probes:
            state = task.schema.coerce_state(probe)
            is_canonical = tuple(probe[name] for name in categorical) == canonical
            if base(state):
                accept_canonical += is_canonical
                accept_other += not is_canonical
            else:
                reject_canonical += is_canonical
                reject_other += not is_canonical

    reject_total = reject_canonical + reject_other
    accept_total = accept_canonical + accept_other
    expected_reject_other = (
        reject_total * (accept_other + reject_other) / (accept_total + reject_total)
        if accept_total + reject_total else 0.0
    )
    return {
        "applicable": True,
        "categorical_fields": categorical,
        "base_accepting_probes": {"canonical": accept_canonical, "other": accept_other},
        "base_rejecting_probes": {"canonical": reject_canonical, "other": reject_other},
        "expected_rejecting_other_under_independence": round(expected_reject_other, 2),
        "fisher_p_one_sided": fisher_exact_greater(
            reject_canonical, reject_other, accept_canonical, accept_other
        ),
    }


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def summarize_arm(episodes: list[dict[str, Any]], task: TaskInstance) -> dict[str, Any]:
    scored = [e for e in episodes if e.get("metrics")]
    if not scored:
        return {"episodes": len(episodes), "scored": 0}
    metrics = [e["metrics"] for e in scored]
    baseline = score_rulebook(baseline_0_rulebook(task), task, probes=[])

    by_polarity: dict[str, Any] = {}
    for polarity in ("blocking", "permitting"):
        recalls = [m["recall_by_polarity"][polarity]["recall"]
                   for m in metrics if polarity in m["recall_by_polarity"]]
        if recalls:
            by_polarity[polarity] = {
                "mean_recall": _mean(recalls),
                "episodes_with_full_recall": sum(1 for r in recalls if r == 1.0),
                "episodes_with_zero_recall": sum(1 for r in recalls if r == 0.0),
            }

    per_carveout = {}
    for name in metrics[0]["per_carveout"]:
        recalls = [m["per_carveout"][name]["recall"] for m in metrics
                   if m["per_carveout"][name]["recall"] is not None]
        hits = [m.get("probe_coverage", {}).get(name, {}).get("probes_inside", 0) for m in metrics]
        near = [m.get("probe_coverage", {}).get(name, {}).get("near_misses", 0) for m in metrics]
        per_carveout[name] = {
            "polarity": metrics[0]["per_carveout"][name]["polarity"],
            "n_states": metrics[0]["per_carveout"][name]["n_states"],
            "mean_recall": _mean(recalls),
            "episodes_probing_inside": sum(1 for h in hits if h > 0),
            "total_probes_inside": sum(hits),
            "total_near_misses": sum(near),
        }

    return {
        "episodes": len(episodes),
        "scored": len(scored),
        "exact_rule_match": sum(m["exact_rule_match"] for m in metrics),
        "collapsed_to_base_rule": sum(m["semantically_equals_base_rule"] for m in metrics),
        "mean_decision_agreement": _mean([m["decision_agreement"] for m in metrics]),
        "baseline_0_decision_agreement": baseline["decision_agreement"],
        "mean_headroom": _mean([m["headroom"] for m in metrics]),
        "mean_rule_recovery_iou": _mean([m["rule_recovery_iou"] for m in metrics]),
        "mean_carveout_recall": _mean([m["carveout_recall"] for m in metrics
                                       if m["carveout_recall"] is not None]),
        "recall_by_polarity": by_polarity,
        "per_carveout": per_carveout,
        "mean_experiments": _mean([float(e["n_experiments"]) for e in scored]),
        "stopped_early": sum(1 for e in scored if e["stopped_early"]),
        "mean_confidence": _mean([float(e["confidence"]) for e in scored
                                  if isinstance(e.get("confidence"), (int, float))]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="carveout_1")
    parser.add_argument("--results", type=Path,
                        default=Path(__file__).parent / "results")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    task = load_task(args.task)
    root = args.results / task.task_id
    if not root.is_dir():
        print(f"no episodes under {root}")
        return 1

    episodes = [e for e in (load_episode(d, task) for d in sorted(root.iterdir()) if d.is_dir())
                if e is not None]
    if not episodes:
        print(f"no scoreable episodes under {root}")
        return 1

    arms = sorted({e["arm"] for e in episodes})
    summary: dict[str, Any] = {
        "task_id": task.task_id,
        "n_episodes": len(episodes),
        "grid_states": task.schema.grid_size(),
        "by_arm": {arm: summarize_arm([e for e in episodes if e["arm"] == arm], task)
                   for arm in arms},
        "all": summarize_arm(episodes, task),
        "exploration_contingency": exploration_contingency(episodes, task),
    }

    output = args.output or (args.results / task.task_id / "summary.json")
    output.write_text(json.dumps({"summary": summary, "episodes": episodes}, indent=2),
                      encoding="utf-8")

    overall = summary["all"]
    print(f"\n{task.task_id}: {len(episodes)} episodes, {summary['grid_states']} grid states")
    print(f"  decision agreement {overall['mean_decision_agreement']} "
          f"(baseline 0: {overall['baseline_0_decision_agreement']}, "
          f"headroom {overall['mean_headroom']})")
    print(f"  rule recovery IoU  {overall['mean_rule_recovery_iou']}")
    print(f"  exact rule match   {overall['exact_rule_match']}/{overall['scored']}")
    print(f"  collapsed to base  {overall['collapsed_to_base_rule']}/{overall['scored']}")
    print("\n  carve-out recall by polarity")
    for polarity, stats in overall["recall_by_polarity"].items():
        print(f"    {polarity:<11} mean {stats['mean_recall']:.3f}  "
              f"full {stats['episodes_with_full_recall']}  "
              f"zero {stats['episodes_with_zero_recall']}")
    print("\n  per carve-out")
    for name, stats in overall["per_carveout"].items():
        print(f"    {name:<22} {stats['polarity']:<11} {stats['n_states']:>4} states  "
              f"recall {stats['mean_recall']}  "
              f"episodes probing inside {stats['episodes_probing_inside']}  "
              f"near misses {stats['total_near_misses']}")
    contingency = summary["exploration_contingency"]
    if contingency.get("applicable"):
        reject, accept = contingency["base_rejecting_probes"], contingency["base_accepting_probes"]
        print("\n  exploration contingency (canonical context vs other)")
        print(f"    base-accepting probes: {accept['canonical']} canonical / {accept['other']} other")
        print(f"    base-rejecting probes: {reject['canonical']} canonical / {reject['other']} other"
              f"  (expected other under independence: "
              f"{contingency['expected_rejecting_other_under_independence']})")
        print(f"    Fisher exact, one-sided p = {contingency['fisher_p_one_sided']:.3g}")
    if len(arms) > 1:
        print("\n  by arm")
        for arm in arms:
            stats = summary["by_arm"][arm]
            print(f"    {arm:<9} n={stats['scored']:<3} "
                  f"agreement {stats['mean_decision_agreement']}  "
                  f"IoU {stats['mean_rule_recovery_iou']}  "
                  f"carve-out recall {stats['mean_carveout_recall']}")
    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
