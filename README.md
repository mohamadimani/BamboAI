# BamboAI

BamboAI is a **local-first AI project** built step by step: first the agent infrastructure, then a small neural language model trained locally.

## Principles
- No external AI APIs.
- No cloud dependency for the core system.
- No prebuilt agent framework.
- Local data, memory, training and inference.
- Every milestone should be runnable and testable.

## Current milestone

**V2 legacy pilot:** The original V2 checkpoint (10.89M parameters, 512-BPE pilot vocabulary, Epoch 16) is preserved for historical comparison. It was trained on a technology/news-only Digiato sample and must not be presented as a general-purpose assistant. Its final full-validation baseline is Loss 3.0992, PPL 22.18, Top-1 26.55% over 3,007,740 next-token targets.

**V2.1 — isolated corrected pipeline:** New tokenizer, corpus outputs, checkpoints and SFT outputs use separate `processed_v2_1` and `models/fa_transformer_v2_1*` paths. Do not resume a legacy V2 checkpoint with V2.1. The V2.1 pretraining pipeline adds explicit document EOS markers, train/validation/test splits, conservative near-duplicate filtering, deterministic validation windows, RNG-aware mid-epoch resume, optimizer/scheduler restoration, periodic checkpoints, and separate `last.pt` / `best.pt` files.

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

## V2 data policy (non-Wikipedia)

The next corpus and chat-training milestone is tracked in [corpus/DATA_PLAN_V2.md](corpus/DATA_PLAN_V2.md). **No Wikipedia-derived records are permitted in V2.** The V1 Wikipedia sample is retained only for historical comparison and must not be mixed into V2.

V2 keeps three datasets separate: (1) monolingual pretraining text, (2) structured instruction/chat records, and (3) held-out evaluation examples. Every source is recorded with its license and provenance, and is sample-audited before training. Do not download the full 130 GB Naab aggregate: its documented source mixture includes Persian Wikipedia.

### V2 non-Wikipedia pilot download

The first pretraining pilot is one shard of the cleaned Digiato Persian news corpus. Its published license is CC BY-NC-SA 4.0, so it is limited to non-commercial research under the declared terms and must retain attribution. Do not use it for a commercial product without separate rights. The downloader fetches only one approximately 99 MB shard and writes a local audit and SHA-256 manifest; it does not add the data to training automatically.

\`\`\`powershell
python -m bamboai.download_v2_corpus
\`\`\`

Download and audit the separate Persian ChatML instruction pilot (about 5.9k conversations):

\`\`\`powershell
python -m bamboai.download_v2_instructions
\`\`\`

To audit files already downloaded without accessing the network:

\`\`\`powershell
python -m bamboai.download_v2_corpus --audit-only
python -m bamboai.download_v2_instructions --audit-only
\`\`\`

Both tools save original/local data and provenance reports only. They do not update train/validation files and do not start training. Manually inspect the reports and samples before building any V2 training split. The ChatML source declares CC BY 4.0; retain attribution and verify source-level rights before redistribution or commercial use.

## Prepare the V1 legacy dataset (Wikipedia; do not use for V2)

The initial Wikipedia sample is limited to 10,000 documents to keep the first experiment manageable. Download it with \`python -m bamboai.download_corpus\` (use \`--resume\` to continue an interrupted run). The older partial 100k sample is preserved but excluded when the 10k sample exists.

Clean a previously downloaded flattened Wikipedia sample without downloading it again:

\`\`\`powershell
python -m bamboai.clean_corpus
\`\`\`

This writes \`datasets/raw/fa/wiki_general_10k_clean.txt\` and preserves the original raw file. When the cleaned file exists, dataset preparation prefers it and excludes the uncleaned 10k and old partial 100k files. The cleaner removes category footers and navigation/reference tails.

Place additional UTF-8 .txt files in \`datasets/raw/fa/\`, then run:

\`\`\`powershell
python -m bamboai.prepare_data
\`\`\`

This creates \`datasets/processed/fa/train.txt\` and \`validation.txt\`. Documents are shuffled before splitting, using a fixed seed of 42 for reproducibility. Pass \`--split-seed N\` to choose another seed.

## Train the BPE Transformer

Start a fresh run:

\`\`\`powershell
python -m bamboai.train_transformer
\`\`\`

The tokenizer learns 256 BPE merge rules from a deterministic sample of up to 2 million characters, selected across the full training split. Its base alphabet still includes characters from the complete training and validation splits. The Transformer itself is trained on the full training split. Token IDs are cached locally under \`models/fa_transformer_bpe/token_cache/\` and reused when the source text and tokenizer are unchanged.

Training uses random batches. A configured epoch is a fixed number of optimizer steps, **not** a full pass through the corpus. The default is 400 steps per epoch, batch size 8 and context length 128. Progress is printed every 100 steps. Validation is sampled during training; the final evaluation command scores the complete validation split.

To continue training from the existing checkpoint without starting from random weights:

\`\`\`powershell
python -m bamboai.train_transformer --resume
\`\`\`

Resume loads the exact tokenizer saved with the checkpoint; it does not retrain BPE or create a new vocabulary. This is required because the embedding rows are tied to the checkpoint's token IDs. It verifies tokenizer and model compatibility before loading the saved weights. Resume uses a lower default learning rate (0.0005), preserves the previous best checkpoint if validation does not improve, and stops after four consecutive epochs without improvement. When resuming after changing the corpus, use `--reset-validation-baseline`: it preserves a backup of the old model/tokenizer/history, continues from the old model weights, and starts a fresh validation baseline/history for the refreshed corpus. Use \`--epochs\`, \`--steps-per-epoch\`, \`--learning-rate\` or \`--patience\` to tune the continuation. A run without \`--resume\` starts from scratch and may replace the existing checkpoint.

The BPE Transformer artifacts are saved under \`models/fa_transformer_bpe/\`:
- \`model.pt\` — model weights and configuration
- \`tokenizer.json\` — BPE vocabulary and merge rules
- \`training_history.json\` — training and validation loss
- \`token_cache/\` — cached train and validation token IDs

To run a deterministic evaluation over the full validation split and save loss, perplexity and next-token accuracy:

\`\`\`powershell
python -m bamboai.evaluate_transformer
\`\`\`

The report is saved to \`models/fa_transformer_bpe/evaluation.json\`.

To compare the neural model with a simple statistical baseline using the same cached BPE token IDs, run:

\`\`\`powershell
python -m bamboai.evaluate_bigram
\`\`\`

The bigram baseline report is saved to \`models/fa_transformer_bpe/bigram_baseline.json\`. Compare Loss and Perplexity as well as top-1 accuracy before increasing model size.

To test generation in the terminal:

\`\`\`powershell
python -m bamboai.generate_transformer
\`\`\`

To use the BPE Transformer in the Persian browser chat:

\`\`\`powershell
python -m bamboai.web
\`\`\`

The original BPE Transformer is a text-continuation model. The local browser chat now prefers a validated V2.1 SFT checkpoint when one exists; until that checkpoint is trained, it falls back to the legacy V1 continuation model. V2.1 does not become an instruction-following assistant until the supervised fine-tuning stage is completed.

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
│   ├── clean_corpus.py
│   ├── token_cache.py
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
│   ├── test_evaluate_bigram.py
│   ├── test_train_transformer.py
│   ├── test_memory.py
│   ├── test_model.py
│   └── test_transformer.py
├── datasets/              # Local raw and processed data; ignored by Git
├── models/                # Local checkpoints and token cache; ignored by Git
├── main.py
└── requirements.txt
\`\`\`

## Roadmap
1. Build a clean, audited, non-Wikipedia Persian pretraining corpus with source-level provenance and topic balance.
2. Train a separately versioned V2 language model; benchmark capacity, context length and training budgets locally while preserving V1.
3. Prepare a reviewed Persian instruction/chat dataset and train it with supervised fine-tuning.
4. Evaluate text continuation and conversational behavior with separate held-out tests.
5. Improve local memory, tools and agent behavior.

The goal is to understand and own each core component. BamboAI is not expected to match large commercial language models on this hardware.


## V2.1 local pipeline (separate from the legacy V2 pilot)

Prepare the new pretraining splits from the previously audited raw Digiato shard:

```powershell
python -m bamboai.prepare_v2_pretraining
```

This creates `datasets/processed_v2_1/fa/pretraining/{train,validation,test}.txt` and JSONL files, adds a literal `<eos>` document boundary, records exact and conservative near-duplicate removals, and writes a source/hash report. The output is separate: the existing `processed_v2` data and `models/fa_transformer_v2` checkpoint are not modified.

Prepare the reviewed conversational pilot into grouped train/validation/test splits:

```powershell
python -m bamboai.prepare_v2_sft
```

The V2.1 tokenizer reserves atomic `<user>`, `<assistant>`, `<end>`, and `<eos>` markers. Its BPE merge ceiling is 16,384; the V2.1 trainer defaults to 8,192 merges (the resulting vocabulary depends on the corpus and is not guaranteed to reach 8k).

Start a new V2.1 CPU pilot:

```powershell
python -m bamboai.train_v2_pretraining --profile cpu_pilot --epochs 1 --steps-per-epoch 500 --batch-size 1
```

Continue the same run (keep the original `--steps-per-epoch` value):

```powershell
python -m bamboai.train_v2_pretraining --profile cpu_pilot --resume --epochs 1 --steps-per-epoch 500 --batch-size 1
```

Resume verifies the model config, tokenizer SHA-256, train/validation/test data hashes, and restores optimizer and RNG states. It preserves the saved LR schedule unless an explicit `--learning-rate`, `--warmup-steps`, or `--schedule-total-steps` override is supplied. `last.pt` is saved every 250 steps by default; `best.pt` is updated only when fixed-window validation improves. Epochs are still configured optimizer-step groups, **not full passes through the corpus**.

Evaluate every token of the new validation or held-out test split:

```powershell
python -m bamboai.evaluate_v2_pretraining --split validation --max-tokens 0 --batch-size 4
python -m bamboai.evaluate_v2_pretraining --split test --max-tokens 0 --batch-size 4
```

The report includes token-weighted Loss, Perplexity, Top-1 accuracy, and bits-per-character computed from the decoded character lengths of BPE tokens (special markers are excluded). For a sampled evaluation BPC is labeled estimated; a full split evaluation provides the full-split measure. Keep the test split untouched until model selection is complete.

After V2.1 pretraining is trained and selected, start assistant-only SFT (fresh optimizer; loss only on assistant response tokens and assistant `<end>`):

```powershell
python -m bamboai.train_v2_sft
```

The SFT trainer reads its test split only to record a SHA-256 fingerprint; it does not use test examples for training or checkpoint selection. The local web chat automatically switches to `best_sft.pt` after that checkpoint and its matching V2.1 tokenizer are present; otherwise it safely retains the V1 fallback. After selecting the SFT checkpoint, evaluate the held-out conversation test split and generate the same fixed 100-prompt Persian benchmark responses:

```powershell
python -m bamboai.evaluate_v2_sft
python -m bamboai.evaluate_v2_prompts
```

Score benchmark responses manually using `evaluation/SCORING.md`. The prompt file hash and generation settings are saved beside the responses so comparisons remain reproducible.

**Important source limitation:** Digiato is heavily technology/news weighted and its declared CC BY-NC-SA 4.0 terms are non-commercial. It is a pilot source, not a sufficient general-purpose corpus and not a basis for a commercial release without separate rights. The Persian-GK SFT dataset is also provisional; heuristic filtering is not factual verification. Add broader sources only after source-level rights, provenance and quality review.

## Compare V2 and V2.1 text generation

Generate continuations from both preserved pretraining checkpoints using the same Persian prompts. The default sampling settings are temperature 0.8, top-k 40, and 100 new tokens:

```powershell
python -m bamboai.evaluate_shared_generation
```

The UTF-8 output is written to `models/shared_generation_samples_sampled.txt`, with a reproducibility manifest alongside it. Sampling settings can be changed without editing source code:

```powershell
python -m bamboai.evaluate_shared_generation --temperature 0.8 --top-k 40 --max-new-tokens 100
```

Use repeated `--prompt "متن آغازین"` arguments to provide a custom prompt set. This is a qualitative text-continuation check, not an instruction-following or factuality benchmark.

