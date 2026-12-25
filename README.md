# BamboAI

BamboAI is a **local-first AI project** built step by step: first the agent infrastructure, then a small neural language model trained locally.

## Principles
- No external AI APIs.
- No cloud dependency for the core system.
- No prebuilt agent framework.
- Local data, memory, training and inference.
- Every milestone should be runnable and testable.

## Current milestone

**Milestone 3 — Small Persian Transformer from scratch**
- Character-level tokenizer and Persian text preparation.
- A compact decoder-only Transformer with causal self-attention.
- CPU-first pretraining on local Persian text.
- Best-validation checkpoint selection and local inference.
- The Transformer is still a next-character language model, not yet a question-answering assistant. Supervised Persian instruction fine-tuning is a separate next milestone.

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

## Train the small Transformer

```powershell
python -m bamboai.train_transformer
```

The new decoder-only Transformer is trained from random initialization on the local Persian corpus. It uses causal self-attention to predict the next character. The GRU experiment remains available as a baseline through `python -m bamboai.train`.

Transformer artifacts are saved under `models/fa_transformer/`:
- `model.pt` — model weights and configuration
- `tokenizer.json` — character vocabulary
- `training_history.json` — training and validation loss

To test generation in the terminal:

```powershell
python -m bamboai.generate_transformer
```

To use the Transformer in the Persian browser chat:

```powershell
python -m bamboai.web
```

The first Transformer is still a text-continuation model. It does not yet understand instructions or reliably answer questions. The next development phase is to build a reviewed Persian question/answer dataset and add supervised fine-tuning, without using external AI APIs.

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
│   ├── model.py                 # GRU baseline
│   ├── transformer.py           # Decoder-only Transformer
│   ├── transformer_runtime.py
│   ├── prepare_data.py
│   ├── tokenizer.py
│   ├── train.py                  # GRU baseline training
│   ├── train_transformer.py
│   ├── generate_transformer.py
│   └── web.py                    # Browser chat uses Transformer
├── corpus/
│   └── fa_seed.txt
├── tests/
│   ├── test_dataset.py
│   ├── test_memory.py
│   ├── test_model.py
│   ├── test_transformer.py
│   └── test_tokenizer.py
├── datasets/              # Local raw and processed data; ignored by Git
├── models/                # Local checkpoints; ignored by Git
├── main.py
└── requirements.txt
```

## Roadmap
1. Persian text corpus and tokenizer.
2. Small Transformer pretraining on local text.
3. Build a reviewed Persian instruction/question-answer dataset.
4. Supervised fine-tuning and evaluation for instruction following.
5. Improve memory, tools and local agent behavior without hosted services.

The goal is to understand and own each core component. BamboAI is not expected to match large commercial language models on this hardware.
