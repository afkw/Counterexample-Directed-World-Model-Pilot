# Counterexample-Directed World Model Pilot

A toy environment for testing whether LLM agents can infer hidden interface rules through interaction.

## Setup

Clone the repository:

```bash
git clone https://github.com/klakoji/Counterexample-Directed-World-Model-Pilot.git
cd Counterexample-Directed-World-Model-Pilot
```

Create a Python 3.12 virtual environment:

```powershell
py -3.12 -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Install the Playwright Chromium browser:

```powershell
python -m playwright install chromium
```

## Running the Pilot

Start the Flask application:

```powershell
python app.py
```

In another terminal, activate the virtual environment again:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then run the agent:

```powershell
python run_agent.py
```

The Flask application should be available at:

```text
http://127.0.0.1:5000
```
