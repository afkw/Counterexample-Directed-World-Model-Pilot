# Counterexample-Directed World Model Benchmark

A small BrowserGym-compatible benchmark for studying how agents infer hidden transaction rules through experimentation.

The original Flask/Playwright pilot remains usable, while nine configurable tasks, automatic rule scoring, three reference agents, a Gemini-backed benchmark agent, JSONL results, and per-episode traces make experiments reproducible.

## What is included

- 3 easy amount-threshold tasks
- 3 medium tasks with conjunctive account conditions
- 3 hard tasks with a premium-user exception
- Exact rule recovery, component accuracy, behavioral accuracy, over/undergeneralization, exception recall, budget, repetition, and confidence metrics
- Random, active hypothesis-elimination, oracle-ceiling, and Gemini agents
- A parameterized `AbstractBrowserTask` wrapper for BrowserGym 0.14.3

The oracle deliberately receives the ground-truth rule and uses zero experiments. It is an upper bound, not a realistic agent. The other baselines only receive experiment outcomes.

## Setup (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m playwright install chromium
```

API keys belong in `.env`, which is ignored by Git. Never commit it. `FLASK_SECRET_KEY` is optional; the app generates an ephemeral development key when it is absent. The deterministic baselines need no API keys.

To run Gemini inside the benchmark, set:

```powershell
GOOGLE_API_KEY=your_key
GEMINI_MODEL=gemini-...
```

## Run the benchmark

Run all tasks, agents, and three seeds (81 episodes):

```powershell
python run_benchmark.py --agent all --seeds 3
```

Useful subsets:

```powershell
python run_benchmark.py --agent active --difficulty hard --seeds 5
python run_benchmark.py --agent random --task transaction_easy_001 --seeds 10
python run_benchmark.py --agent oracle --seeds 1 --output results\oracle.jsonl
python run_benchmark.py --agent gemini --task transaction_medium_001 --seeds 1 --max-experiments 3
```

The runner prints an aggregate table, saves one result per line under `results/`, and writes inspectable step traces under `traces/`. Both generated directories are ignored by Git. `--agent gemini` calls the configured Gemini model once per experiment decision plus one final-rule submission when needed. Use `--max-experiments` for low-cost smoke tests.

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

## Tests

```powershell
python -m pytest -q
```

The automated suite does not require a browser or external model. Browser smoke tests are separate because they require a running Flask server and installed Chromium.
