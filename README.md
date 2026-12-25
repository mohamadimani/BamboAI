# BamboAI

BamboAI is a **local-first AI project** built step by step: first the agent infrastructure, then a small neural language model trained locally.

## Principles
- No external AI APIs.
- No cloud dependency for the core system.
- No prebuilt agent framework.
- Local data, memory, training and inference.
- Every milestone should be runnable and testable.

## Current milestone

**Milestone 4 — Subword-tokenized Persian Transformer**
- Persian text preparation and a character-level tokenizer baseline.
- A locally trained BPE tokenizer that learns frequent character sequences from training text.
- A compact decoder-only Transformer with causal self-attention.
- CPU-first pretraining on local Persian text.
- The model still learns text continuation, not instruction following or question answering.

## Hardware target

Current detected hardware: Intel Core i5-10210U (4 cores / 8 threads), NVIDIA GeForce MX130 with 2 GB dedicated VRAM, and approximately 20 GB system RAM.

The first model experiments are deliberately small and CPU-first.

## Requirements
- Windows 10
- Python 3.10+
- Git
- PyTorch and NumPy

Install the CPU build of PyTorch and NumPy:

\`\`\`powershell
python -m pip install numpy
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
\`\`\`

## Prepare the Persian dataset

The initial Wikipedia sample is limited to 10,000 documents to keep the first experiment manageable. Download it with \`python -m bamboai.download_corpus\` (use \`--resume\` to continue an interrupted run). The older partial 100k sample is preserved but excluded when the 10k sample exists.

Place additional UTF-8 .txt files in \`datasets/raw/fa/\`, then run:

\`\`\`powershell
python -m bamboai.prepare_data
\`\`\`

This creates \`datasets/processed/fa/train.txt\` and \`validation.txt\`. Documents are shuffled before splitting, using a fixed seed of 42 for reproducibility. Pass \`--split-seed N\` to choose another seed.

## Train the BPE Transformer

\`\`\`powershell
python -m bamboai.train_transformer
\`\`\`

The tokenizer learns 256 BPE merge rules from a deterministic sample of up to 2 million characters, selected across the full training split. Its base alphabet still includes characters from the complete training and validation splits. The Transformer itself is then trained on the full training split, not just the tokenizer sample. Progress is printed periodically during BPE construction.

The training command then trains a small decoder-only Transformer from random initialization. It uses causal self-attention to predict the next subword token. The GRU and character-tokenized Transformer experiments remain available as baselines.

The BPE Transformer artifacts are saved under \`models/fa_transformer_bpe/\`:
- \`model.pt\` — model weights and configuration
- \`tokenizer.json\` — BPE vocabulary and merge rules
- \`training_history.json\` — training and validation loss

To run a deterministic evaluation over the full validation split and save loss, perplexity and next-token accuracy:

\`\`\`powershell
python -m bamboai.evaluate_transformer
\`\`\`

The report is saved to \`models/fa_transformer_bpe/evaluation.json\`. This is a more repeatable language-model metric than judging a few generated samples.

To compare the neural model with a simple statistical baseline using the same BPE vocabulary and validation split, run:

\`\`\`powershell
python -m bamboai.evaluate_bigram
\`\`\`

The bigram baseline report is saved to \`models/fa_transformer_bpe/bigram_baseline.json\`. The Transformer should be compared against this score before increasing model size.

To test generation in the terminal:

\`\`\`powershell
python -m bamboai.generate_transformer
\`\`\`

To use the BPE Transformer in the Persian browser chat:

\`\`\`powershell
python -m bamboai.web
\`\`\`

The BPE Transformer is still a text-continuation model. It does not yet understand instructions or reliably answer questions. A separate, reviewed Persian question/answer dataset and supervised fine-tuning stage are required for instruction following.

## Run tests

Install the test runner once:

\`\`\`powershell
python -m pip install pytest
\`\`\`

Run the test suite:

\`\`\`powershell
python -m pytest
\`\`\`

## Project structure

\`\`\`text
BamboAI/
├── bamboai/
│   ├── __init__.py
│   ├── bpe_tokenizer.py
│   ├── cli.py
│   ├── dataset.py
│   ├── download_corpus.py
│   ├── memory.py
│   ├── model.py
│   ├── transformer.py
│   ├── transformer_runtime.py
│   ├── prepare_data.py
│   ├── tokenizer.py
│   ├── train.py
│   ├── train_transformer.py
│   ├── generate_transformer.py
│   └── web.py
├── corpus/
│   ├── fa_seed.txt
│   └── SOURCES.md
├── tests/
│   ├── test_bpe_tokenizer.py
│   ├── test_dataset.py
│   ├── test_download_corpus.py
│   ├── test_memory.py
│   ├── test_model.py
│   ├── test_transformer.py
│   └── test_tokenizer.py
├── datasets/              # Local raw and processed data; ignored by Git
├── models/                # Local checkpoints; ignored by Git
├── main.py
└── requirements.txt
\`\`\`

## Roadmap
1. Improve the Persian text corpus and tokenizer.
2. Pretrain and evaluate the small BPE Transformer.
3. Build a reviewed Persian instruction/question-answer dataset.
4. Add supervised fine-tuning and evaluate instruction following.
5. Improve memory, tools and local agent behavior without hosted services.

The goal is to understand and own each core component. BamboAI is not expected to match large commercial language models on this hardware.
