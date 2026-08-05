# Counterexample-Directed World Model Pilot

Toy environment for testing whether LLM agents can infer hidden interface rules through interaction.

## Setup

Clone

```bash
git clone <repo>
cd counterexample-world-model
```

Create virtual environment

```bash
python -m venv .venv
```

Activate

Windows

```powershell
.venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Install Playwright browser

```bash
playwright install chromium
```

## Running

Start Flask

```bash
python app.py
```

In another terminal

```bash
python run_agent.py
```
