# BamboAI

BamboAI is a **local-first AI project** built step by step: first the agent infrastructure, then a small neural language model trained locally.

## Principles

- No external AI APIs.
- No cloud dependency for the core system.
- No prebuilt agent framework.
- Local data, memory, training and inference.
- Every milestone should be runnable and testable.

## Current milestone

**Milestone 0 — Local foundation**

- A command-line interface.
- Local conversation input storage in `data/memory.jsonl`.
- Basic commands: `/help`, `/status`, `/history`, `/clear`, `/exit`.
- Python standard library only; no model has been added or trained yet.

## Hardware target

Current detected hardware: NVIDIA GeForce MX130 with 2 GB dedicated VRAM and approximately 20 GB system RAM.

The first model experiments will be deliberately small and CPU-first. We will benchmark before choosing a neural-network size or relying on GPU acceleration.

## Requirements

- Windows 10 or 11
- Python 3.10+
- Git

## Setup (PowerShell)

```powershell
git clone https://github.com/mohamadimani/BamboAI.git
cd BamboAI

py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

python main.py
```

No package installation is required for the current milestone.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

## Project structure

```text
BamboAI/
├── bamboai/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   └── memory.py
├── tests/
│   └── test_memory.py
├── data/                 # Created locally; ignored by Git
├── main.py
├── requirements.txt
└── README.md
```

## Roadmap

1. Local CLI and persistent memory.
2. Text dataset preparation and a tokenizer built by us.
3. A tiny neural language model in PyTorch, trained locally.
4. Evaluation, model checkpoints and local inference.
5. Agent planning and local tools, built without hosted agent services.

The goal is to understand and own each core component. BamboAI is not expected to match large commercial language models on this hardware.
