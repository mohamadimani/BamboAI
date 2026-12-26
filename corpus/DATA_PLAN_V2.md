# BamboAI V2 data plan — no Wikipedia

This plan governs the next corpus generation. **No Wikipedia-derived data is allowed in V2.** The current Wikipedia-based files and checkpoints are legacy V1 artifacts and must be preserved for comparison, but must not be mixed into V2 training.

## Selection rules

1. Source must be non-Wikipedia and its origin must be identifiable.
2. A dataset must have a stated license or explicit permission covering the intended use. A Hugging Face card's license label is a useful starting point, not proof that every upstream source has been relicensed.
3. Keep source metadata (URL, license, author/provider, retrieval date, checksums) beside every downloaded file.
4. Inspect samples before training: Persian-language ratio, broken encoding, HTML/boilerplate, duplicates, document length, topic mix, and personal data.
5. Keep pretraining text, instruction/chat examples, and held-out evaluation data in separate directories. Never mix validation/test records into training.
6. No external AI APIs, generated model answers, or cloud inference are used to clean, label, or expand the corpus.

## V2 candidate sources

### Monolingual pretraining / domain text

| Source | What it provides | Declared terms | V2 decision |
|---|---|---|---|
| [ParsiAI Persian-News](https://huggingface.co/datasets/ParsiAI/Persian-News) | 16,438 scraped news articles, 8 topic classes, with content and labels | Dataset card says Apache-2.0 | **First news pilot**, after sample and attribution/source checks. Use as news text, not as the whole language corpus. |
| [Persian VOA Corpus 2003–2008](https://mozilladatacollective.com/datasets/cmm27p8oy00auo3073kg3f1gj) | Persian news text with date and headline metadata; about 17 MB | Unlicense on the dataset release | **Small supplementary pilot**; old news, so retain dates and do not treat as current factual knowledge. |
| [A Corpus of Persian Literary Text](https://zenodo.org/records/7923612) | About 85.3 MB; Persian literary/poetic texts, 9th–21st centuries, with style/century annotations | MIT on Zenodo record | **Supplement only** after inspecting rights of included modern works and removing annotation/metadata from LM text. Poetry must not dominate prose training. |
| [OpenITI Persian texts](https://openiti.org/documentation/) | Historical Persian texts with metadata; files are available by author/time repository | CC BY-NC-SA 4.0 for OpenITI releases; historical corpus is described as texts dated 1900 or earlier | **Optional, non-commercial supplement only**. Filter Persian records, preserve attribution, and inspect OCR/transcription quality; text quality varies. |

### Conversational / instruction tuning

| Source | What it provides | Declared terms | V2 decision |
|---|---|---|---|
| [Persian General Knowledge — cleaned](https://huggingface.co/datasets/mshojaei77/persian-gk-cleaned) | About 5,897 Persian multi-turn ChatML conversations (2–10 messages), covering programming, heritage, architecture, tourism and general Q&A | CC BY 4.0 | **First SFT pilot**, after manual sample review, deduplication, and splitting by conversation. Keep as a separate instruction dataset. |

## Sources explicitly not used

- **SLPL/naab as a single merged corpus:** despite its cleaning and MIT label, its documented source mixture includes a 787 MB Persian Wikipedia component, Common Crawl, Telegram and other corpora; it also notes possible personal information. It therefore fails the no-Wikipedia rule and will not be ingested as one combined file.
- **PersianQuAD / PQuAD / ParSQuAD:** these are based on Wikipedia-derived passages or the SQuAD/Wikipedia source; excluded.
- **RFE/RL Persian News Text Corpus:** its dataset page explicitly forbids using RFE/RL content to train AI systems; excluded even though it is large and carefully structured.
- **MirasText full corpus:** the public repository describes articles crawled from 250+ Persian news sites and a 1,000-document sample, but the full corpus is password-gated and its data-use license is not stated clearly in the repository. Do not train on it until the provider confirms permission in writing.
- **Hamshahri v2:** the University of Tehran page describes 318,000 preprocessed and labeled news documents, but access requires a password by email and the page does not clearly state a training license. Do not train on it until permission and terms are confirmed.
- **Mixed Persian corpus uploads with unclear per-source provenance:** not accepted solely because a repository labels the aggregate MIT or “cleaned”; inspect source-level licenses and samples first.
- **LLM-generated synthetic instruction data:** not a first-choice source. Build the first conversational set from traceable, reviewed human-authored material.

## Dataset layout

- `datasets/raw_v2/fa/pretraining/` — approved non-Wikipedia prose and supplementary literary sources.
- `datasets/raw_v2/fa/instructions/` — conversation/instruction datasets, stored as structured JSON/JSONL.
- `datasets/processed_v2/fa/` — normalized, deduplicated and audited splits.
- `datasets/manifests/v2_sources.json` — source URL, license, retrieval date, checksum, record counts and audit results.

V1 files under `datasets/raw/fa/`, V1 processed files, and V1 model checkpoints must not be overwritten.

## Work sequence (run all three priorities as one project)

1. **Corpus expansion:** download small pilots from approved sources, audit them, balance subject categories, and create a reproducible manifest. Do not start with the 130 GB Naab download.
2. **Language-model improvement:** create a separately versioned V2 model/checkpoint and compare a modest capacity increase and longer context on the audited corpus. Keep V1 weights untouched; do not resume V1 weights with a changed tokenizer or vocabulary.
3. **Conversation training:** convert the reviewed ChatML records to a local supervised fine-tuning format, split by conversation (not by individual message), and train/evaluate separately from pretraining.

Every source needs a sample-quality report before it is admitted to training. A low validation loss alone is not sufficient; include fixed continuation samples and a small manually reviewed Persian prompt/answer test set.
