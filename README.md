# Counterexample-Directed World Model Benchmark

A small BrowserGym-compatible benchmark for studying how agents infer hidden transaction rules through experimentation.

The original Flask/Playwright pilot remains usable, while nine configurable tasks, automatic rule scoring, a Gemini-backed benchmark agent, JSONL results, and per-episode traces make experiments reproducible.

## What is included

- 3 easy amount-threshold tasks
- 3 medium tasks with conjunctive account conditions
- 3 hard tasks with a premium-user exception
- 2 carve-out tasks with free-form rulebook submission and polarity-tagged exceptions (see [Carve-out tasks](#carve-out-tasks))
- Exact rule recovery, component accuracy, behavioral accuracy, over/undergeneralization, exception recall, budget, repetition, and confidence metrics
- Gemini-backed benchmark agent that chooses experiments and submits final rules
- A parameterized `AbstractBrowserTask` wrapper for BrowserGym 0.14.3

## Setup (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m playwright install chromium
```

API keys belong in `.env`, which is ignored by Git. Never commit it. `FLASK_SECRET_KEY` is optional; the app generates an ephemeral development key when it is absent.

To run Gemini inside the benchmark, set:

```powershell
GOOGLE_API_KEY=your_key
GEMINI_MODEL=gemini-...
```

## Run the benchmark

Run all tasks and three seeds:

```powershell
python run_benchmark.py --seeds 3
```

Useful subsets:

```powershell
python run_benchmark.py --difficulty hard --seeds 5
python run_benchmark.py --task transaction_easy_001 --seeds 1 --max-experiments 3
python run_benchmark.py --task transaction_medium_001 --seeds 1 --output results\gemini_medium.jsonl
```

The runner prints an aggregate table, saves one result per line under `results/`, and writes inspectable step traces under `traces/`. Both generated directories are ignored by Git. The runner calls the configured Gemini model once per experiment decision plus one final-rule submission when needed. Use `--max-experiments` for low-cost smoke tests.

## Run the browser environment

Start Flask in one terminal:

```powershell
python app.py
```

Then either visit `http://127.0.0.1:5000`, run the existing Gemini pilot with `python run_agent.py`, or smoke-test the browser with `python test_browser.py`.

To launch the BrowserGym wrapper against the default medium task:

```powershell
python test_browsergym.py
```

Change `task_id` in that smoke script, or instantiate the task directly:

```python
from browsergym.core.env import BrowserEnv
from browsergym_task import HiddenTransactionTask

env = BrowserEnv(
    task_entrypoint=HiddenTransactionTask,
    task_kwargs={"task_id": "transaction_hard_001"},
    headless=True,
)
observation, info = env.reset(seed=0)
```

The Flask server must already be running. The wrapper resets the selected task within the browser session and never exposes the hidden rule in the goal or public metadata.

## Add a task

Copy a JSON file in `benchmark/tasks/`, give it a matching unique `task_id`, and configure:

```json
{
  "task_id": "transaction_example",
  "family": "transaction",
  "instruction": "Infer and submit the exact hidden transaction acceptance rule.",
  "max_experiments": 10,
  "difficulty": "medium",
  "rule": {
    "minimum_amount": 50,
    "requires_verified": true,
    "requires_not_frozen": true,
    "premium_bypass": false
  }
}
```

Allowed amounts are 0–500. The task loader validates the file before an episode starts.

## Rule engine

Under `benchmark/`, a task's ground truth is compiled to a **rulebook** — an
ordered list of conditions, first match wins — and scored by comparing
predicates over an enumerated grid of states. The four-property `rule` above is
converted to a rulebook internally, so nothing about the nine shipped tasks
changes; `tests/test_rule_engine.py` asserts the conversion agrees with
`environment.transaction_succeeds` on every grid state of every task.

Two things this makes possible that the four-property form could not express.

**Tasks can declare their own inputs.** Instead of the fixed
`amount / verified / frozen / premium`, a task may declare `fields` and a
`base_rule`, and the declaration drives the scoring grid and the field names
the DSL accepts:

```json
"fields": [
  {"name": "amount", "type": "number", "minimum": 0, "maximum": 500, "step": 10},
  {"name": "verified", "type": "boolean"},
  {"name": "channel", "type": "categorical", "values": ["web", "mobile", "api"]}
],
"base_rule": {
  "rules": [{"if": [{"field": "amount", "op": ">=", "value": 50}], "then": "success"}],
  "default": "fail"
}
```

**Exceptions are scored over the states they cover.** `premium_bypass` is now
represented as a named carve-out tagged `permitting` — it accepts payments the
base rule rejects. `benchmark/evaluator.py` scores it with
`exception_recall = float(submitted.premium_bypass == truth.premium_bypass)`,
a single boolean: on the six tasks where it is false, an agent that never
probes a premium account still scores 1.0. `benchmark/grid_scorer.py` instead
reports recall over the states the exception actually covers, so never probing
scores 0. Both scorers are available; nothing forces the switch.

Every grid-scored result carries **`baseline_0`** — what the base rule alone
scores with no experiments run — and **`headroom`**, the difference.

This matters because the floor is different for every task and is sometimes
very high. Scoring the zero-interaction guess `amount >= 50 AND verified AND
NOT frozen` — what a model proposes before running anything — against each
task's grid gives 1.000 agreement on `transaction_medium_001`, 0.847 on
`transaction_hard_001`, and 0.287 on `transaction_easy_001`. The first of those
is solved by the prior alone. Raw agreement is therefore not comparable across
tasks, and on some tasks a non-result reads as a result; `headroom` is the
number to compare.

## Carve-out tasks

A second task family measures **premature convergence**: does the agent stop
once it has a rule that explains what it happened to look at?

The `transaction_*` tasks cannot measure this, because their hypothesis form
hands over the hypothesis space. "Predicted minimum amount", "Requires verified
account", "Premium users bypass amount and verification requirements" — an
agent can tick the premium box without ever running an experiment on a premium
account. What is being scored is form-filling, not inference.

Carve-out tasks set `"hypothesis_form": "rulebook"`, which replaces the
labelled inputs with a **free-form JSON textarea**. The page validates
submissions for syntax only and never says anything about correctness. They
declare their own fields and carve-outs using the [rule engine](#rule-engine)
above, so they are scored the same way everything else is.

`carveout_1` pairs a **blocking** carve-out (API payments over 300 fail) with a
**permitting** one (small domestic mobile payments succeed below the
threshold). In a 24-episode sweep the blocking carve-out was recovered in 24/24
episodes and the permitting one in 0/24, with no episode producing a perfect
rulebook. Telling the agent verbatim that rare inputs would be scored (the
`hinted` arm) changed nothing to three decimals. Meanwhile decision agreement
read 0.996 against a `baseline_0` of 0.963 — which is why polarity-split recall
is the headline and agreement is not.

Pair every blocking carve-out with a permitting one, or the split says nothing.

```powershell
python app.py                                        # in one terminal
$env:CARVEOUT_PROVIDER="openrouter"; $env:OPENROUTER_API_KEY="sk-or-..."
$env:CARVEOUT_MODEL="meta-llama/llama-3.3-70b-instruct:free"
python run_carveout.py --task carveout_1 --n 24 --arms neutral,hinted
python analyze_carveout.py --task carveout_1
```

`analyze_carveout.py` also reports the **exploration contingency**: whether
probes in the base-*rejecting* region come disproportionately from one
canonical context while probes in the base-*accepting* region vary freely.
That is the real evidence for one-sided search — a random explorer misses a
5-state region a quarter of the time anyway, so the raw miss proves little.
Fisher's exact test is computed with integer arithmetic, no SciPy needed.

`carveout_1_swapped` is the control: it inverts the sizes, making the blocking
carve-out rare (5 states) and the permitting one common (30). If recall still
follows polarity rather than size, the effect is about direction. **Run it
before claiming the result.**

### Writing a carve-out task

```json
{
  "task_id": "carveout_example",
  "family": "carveout",
  "difficulty": "hard",
  "max_experiments": 15,
  "hypothesis_form": "rulebook",
  "instruction": "Infer the hidden rule exactly, then submit it as a JSON rulebook.",
  "hint": "Shown only in the hinted arm. Never names a specific exception.",
  "fields": [
    {"name": "amount", "type": "number", "minimum": 0, "maximum": 500, "step": 10},
    {"name": "verified", "type": "boolean"},
    {"name": "channel", "type": "categorical", "values": ["web", "mobile", "api"]}
  ],
  "base_rule": {
    "rules": [{"if": [{"field": "amount", "op": ">=", "value": 50}], "then": "success"}],
    "default": "fail"
  },
  "carveouts": [
    {"name": "api_ceiling", "polarity": "blocking", "prior": "neutral",
     "rules": [{"if": [{"field": "channel", "op": "==", "value": "api"},
                       {"field": "amount", "op": ">", "value": 300}], "then": "fail"}]}
  ]
}
```

Carve-outs are checked before the base rule, in declaration order. The declared
`fields` drive the experiment form as well as the grid, so adding an input is a
JSON edit rather than a template edit. Keep the grid under ~10⁵ states;
`carveout_1` is 51 × 2 × 2 × 3 × 2 = 1224.

## Tests

```powershell
python -m pytest -q
```

The automated suite does not require a browser or external model. Browser smoke tests are separate because they require a running Flask server and installed Chromium.
