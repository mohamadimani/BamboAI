# BamboAI

BamboAI is a **local-first AI project** built step by step: first the agent infrastructure, then a small neural language model trained locally.

## Principles
- No external AI APIs.
- No cloud dependency for the core system.
- No prebuilt agent framework.
- Local data, memory, training and inference.
- Every milestone should be runnable and testable.

## Current milestone

**Milestone 2 — First tiny Persian language model**
- Character-level tokenizer and Persian text preparation.
- A small GRU neural language model implemented in PyTorch.
- CPU-first training script with train/validation loss reporting.
- Local checkpoints and tokenizer files (kept out of Git).
- This first model is an educational next-character prediction experiment, not yet a conversational assistant.

## Hardware target

Current detected hardware: Intel Core i5-10210U (4 cores / 8 threads), NVIDIA GeForce MX130 with 2 GB dedicated VRAM, and approximately 20 GB system RAM.

The first model experiments are deliberately small and CPU-first.

## Requirements
- Windows 10
- Python 3.10+
- Git
- PyTorch and NumPy

Install the CPU build of PyTorch and NumPy:

```powershell
python -m pip install numpy
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Prepare the Persian dataset

Place additional UTF-8 .txt files in `datasets/raw/fa/`, then run:

```powershell
python -m bamboai.prepare_data
```

This creates `datasets/processed/fa/train.txt` and `validation.txt`.

## Train the first model

```powershell
python -m bamboai.train
```

The training script saves local artifacts under `models/fa_char_gru/`:
- `model.pt` — model weights and configuration
- `tokenizer.json` — character vocabulary
- `training_history.json` — training and validation loss by epoch

The `datasets/` and `models/` directories are ignored by Git. Training data and model checkpoints remain on your computer.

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
│   ├── model.py
│   ├── prepare_data.py
│   ├── tokenizer.py
│   ├── train.py
│   └── web.py
├── corpus/
│   └── fa_seed.txt
├── tests/
│   ├── test_dataset.py
│   ├── test_memory.py
│   ├── test_model.py
│   └── test_tokenizer.py
├── datasets/              # Local raw and processed data; ignored by Git
├── models/                # Local checkpoints; ignored by Git
├── main.py
└── requirements.txt
```

## Roadmap
1. Persian dataset preparation and tokenizer.
2. Train and evaluate the tiny local language model.
3. Improve the dataset and model architecture.
4. Connect local inference to the chat interface.
5. Build agent planning and local tools without hosted services.

The goal is to understand and own each core component. BamboAI is not expected to match large commercial language models on this hardware.
