# BamboAI

BamboAI is a **local-first AI project** built step by step: first the agent infrastructure, then a small neural language model trained locally.

## Principles
- No external AI APIs.
- No cloud dependency for the core system.
- No prebuilt agent framework.
- Local data, memory, training and inference.
- Every milestone should be runnable and testable.

## Current milestone

**Milestone 1 — Persian dataset preparation**
- A dependency-free Unicode character tokenizer.
- Persian text normalization (Arabic Yeh/Kaf variants and whitespace).
- A small original Persian starter corpus for testing the data pipeline.
- Local .txt ingestion and train/validation split.
- Output statistics saved as UTF-8 JSON.
- The starter corpus is only for pipeline verification, not enough to train a useful language model.

## Hardware target

Current detected hardware: Intel Core i5-10210U (4 cores / 8 threads), NVIDIA GeForce MX130 with 2 GB dedicated VRAM, and approximately 20 GB system RAM.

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

No package installation is required for this data-preparation milestone.

## Prepare the Persian dataset

Place additional UTF-8 .txt files in datasets/raw/fa/. Then run:

```powershell
python -m bamboai.prepare_data
```

The script combines those files with corpus/fa_seed.txt, normalizes the text, removes duplicate paragraphs, and creates:
- datasets/processed/fa/train.txt
- datasets/processed/fa/validation.txt
- datasets/processed/fa/stats.json

The datasets/ directory is ignored by Git so private or large local corpora are not uploaded accidentally.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

## Project structure

```text
BamboAI/
├── bamboai/
│   ├── __init__.py
│   ├── cli.py
│   ├── dataset.py
│   ├── memory.py
│   ├── prepare_data.py
│   ├── tokenizer.py
│   └── web.py
├── corpus/
│   └── fa_seed.txt
├── tests/
│   ├── test_dataset.py
│   ├── test_memory.py
│   └── test_tokenizer.py
├── datasets/              # Local raw and processed data; ignored by Git
├── main.py
└── requirements.txt
```

## Roadmap
1. Persian dataset preparation and tokenizer.
2. A tiny neural language model in PyTorch, trained locally.
3. Evaluation, model checkpoints and local inference.
4. Connect the local model to the chat interface.
5. Agent planning and local tools, built without hosted agent services.

The goal is to understand and own each core component. BamboAI is not expected to match large commercial language models on this hardware.
