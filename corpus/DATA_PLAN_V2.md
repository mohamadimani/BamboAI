# BamboAI V2 data plan — no Wikipedia

**Absolute rule:** no Wikipedia-derived records are allowed in V2, directly or through mixed corpora. V1 Wikipedia files and checkpoints remain preserved only for historical comparison. Never mix them into V2.

## Selection and audit rules

1. Use a named, identifiable publisher/source; do not accept opaque web scrapes or mixed corpora with unclear origin.
2. Record the dataset card, source owner, license, attribution, retrieval date, file hash, record count, and audit results.
3. A repository's license label is not legal advice and does not automatically prove that every upstream work is relicensed. Preserve source attribution and do not redistribute material unless its rights permit it.
4. Inspect the actual downloaded sample locally before admission: Persian-script ratio, encoding, malformed JSON, HTML/boilerplate, exact duplicates, document length, source domains, topic mix, and personal data.
5. Keep pretraining text, instruction/chat examples, and held-out evaluation conversations separate. Split at the article or conversation level, never at arbitrary lines/messages.
6. No external AI APIs, generated model answers, cloud inference, or AI-assisted labeling are used in cleaning or training. Downloading source files is the only internet-dependent data step; processing and model execution are local.
7. Do not mix V1 data, old checkpoints, or validation/test records into V2. V2 tokenizer, model, checkpoints, and reports receive new paths.

## Selected V2 sources

### Pretraining text

| Source | Reported contents | Declared terms | Decision |
|---|---|---|---|
| [Digiato Persian Pretraining Dataset](https://huggingface.co/datasets/AIgenius1/digiato-persian-pretraining-dataset) | 157,194 Persian technology/news articles; about 401M characters; 61 topic categories; eight JSONL shards, each about 88–99 MB. The dataset card describes HTML/ad/widget removal, duplicate filtering, language checks, live-site spot checks, and 12 audit/fix passes. | CC BY-NC-SA 4.0; the card states the underlying article content belongs to Digiato and the dataset is published for research purposes. | **First pilot.** Download only shard 0001 (about 99 MB), audit it independently, inspect random samples and topic distribution, and keep it for non-commercial research only unless separate permission is obtained. Preserve attribution. Do not download all shards before the pilot passes. |
| [Persian VOA Corpus 2003–2008](https://mozilladatacollective.com/datasets/cmm27p8oy00auo3073kg3f1gj) | About 17.16 MB of dated Persian news text with original URL and headline metadata. | Unlicense as declared on Mozilla Data Collective. | **Secondary candidate.** Historical news only; verify provenance and sample quality before use. Keep dates and source URLs as metadata, not language-model text. |
| [A Corpus of Persian Literary Text](https://zenodo.org/records/7923612) | About 85.3 MB, mainly poetry/literary text from the 9th–21st centuries, with style/century annotations. | MIT on the Zenodo record. | **Small style supplement only.** Inspect work-level rights, exclude uncertain modern copyrighted works and annotation columns, and never let poetry dominate general prose. |
| [OpenITI](https://openiti.org/documentation/) | Historical Arabic/Persian texts and metadata. | OpenITI documentation describes historical works dated 1900 or earlier as public domain; releases also carry project terms/attribution. | **Later optional supplement.** Do not ingest until we have a specific Persian subcollection, documented license/terms, and an OCR quality report. |

### Conversational / instruction tuning

| Source | Reported contents | Declared terms | Decision |
|---|---|---|---|
| [Persian General Knowledge — cleaned](https://huggingface.co/datasets/mshojaei77/persian-gk-cleaned) | About 5,897 Persian multi-turn ChatML conversations; 2–10 messages; topics include programming, heritage, architecture, tourism and general Q&A. | CC BY 4.0 as declared by its dataset card. | **First SFT pilot.** Download separately from pretraining. Manually inspect examples, verify source/attribution terms, remove personal or low-quality records, deduplicate, and split by full conversation into train/validation/test. |

## Sources explicitly excluded

- **Wikipedia and every Wikipedia-derived set:** prohibited for V2, including Persian Wikipedia dumps and SQuAD/PersianQuAD/PQuAD/ParSQuAD-style Wikipedia-based QA.
- **SLPL/naab as a single merged corpus:** its documented mixture includes Wikipedia, Common Crawl, Telegram and other sources; it fails the no-Wikipedia rule.
- **DIVAN:** its card explicitly lists Wikipedia among sources and access is restricted to companies/academic research; excluded.
- **ParsiAI/Persian-News:** the current Hugging Face page reports a dataset-viewer/config error and its README/card is not sufficiently populated to validate the claimed schema and terms; excluded until the owner publishes inspectable files and provenance.
- **RFE/RL Persian news corpus:** excluded because the dataset page prohibits using the publisher's content to train AI systems.
- **MirasText and Hamshahri:** do not use until source-level licenses and permission for model training are explicit and verifiable.
- **Opaque mixed Persian corpora:** a top-level MIT/Apache label is not enough when source components and rights are unclear.
- **LLM-generated synthetic instruction data:** not used as the initial instruction source; use traceable and reviewable human-authored records first.

## Local V2 layout

- \`datasets/raw_v2/fa/pretraining/\` — approved non-Wikipedia source files (retain original JSONL/TXT).
- \`datasets/raw_v2/fa/instructions/\` — structured ChatML/JSONL conversations.
- \`datasets/processed_v2/fa/pretraining/\` — normalized, deduplicated article-level train/validation splits.
- \`datasets/processed_v2/fa/instructions/\` — validated conversation-level train/validation/test splits.
- \`datasets/manifests/v2_sources.json\` — source URL, license, attribution, retrieval date, SHA-256, record counts and audit output.
- \`models/fa_transformer_bpe_v2/\` — V2 tokenizer, checkpoints, token cache, and reports. V1 stays untouched.

## Integrated three-priority plan

1. **Corpus expansion:** run the 99 MB Digiato shard-1 pilot, review the independent audit and random records, then add VOA/literary only if their specific rights and quality pass. Separately import and audit Persian-GK conversations. No raw source enters training automatically.
2. **Language-model improvement:** build a clean, topic-balanced V2 pretraining text, train a new tokenizer and a separately versioned model. Benchmark controlled parameter/context sizes suitable for the local CPU. Never resume V1 weights with a changed vocabulary or training corpus.
3. **Conversation training:** create a supervised fine-tuning pipeline for the reviewed ChatML set. Fine-tune a V2 model copy, evaluate exact held-out conversations, and compare with the pretraining-only V2 model.

Each phase is gated by a sample-quality report. A low validation loss alone is insufficient; every checkpoint is tested with fixed Persian continuation prompts and a manually reviewed instruction set.


## V2.1 engineering corrections (2026-12-26)

V2.1 is an isolated pipeline revision. The original `processed_v2` files, V2 tokenizer, and V2 checkpoint are preserved; never resume the old checkpoint with the V2.1 tokenizer.

- **Pretraining split:** article-level train/validation/test splits; exact duplicate removal plus conservative 32-bit SimHash candidate filtering; literal atomic `<eos>` marker after each article.
- **SFT split:** exact duplicate conversations are removed, and records sharing the same normalized first user prompt are grouped into a single split so alternative answers to the same exact prompt do not leak across train/validation/test.
- **Tokenizer:** V2.1 reserves atomic `<user>`, `<assistant>`, `<end>` and `<eos>`; default 8,192 BPE merges, maximum supported 16,384. Actual vocabulary size depends on training text and must be measured.
- **Training:** deterministic model initialization and batch RNG, RNG-aware mid-epoch resume, optimizer-state restoration, verified data/tokenizer fingerprints, warmup + cosine schedule, periodic `last.pt` checkpoints and validation-selected `best.pt`.
- **Evaluation:** fixed validation windows; complete validation and test evaluation; Loss, Perplexity, Top-1 and estimated BPC. BPC is an approximation when evaluated on a sample and must be reported as such.
- **Architecture:** residual-output initialization is scaled for deeper residual stacks; KV caching accelerates autoregressive generation. RoPE and SwiGLU remain future experiments, not silently mixed into this baseline.
- **SFT:** a dedicated trainer initializes from the selected V2.1 pretraining weights, creates a fresh AdamW optimizer, and masks loss to assistant response tokens plus the assistant `<end>` marker.

### V2.1 data and model paths

- `datasets/processed_v2_1/fa/pretraining/` — train, validation, test text/JSONL and stats.
- `datasets/processed_v2_1/fa/instructions/` — grouped train, validation, test, quarantine and quality report.
- `models/fa_transformer_v2_1/` — new tokenizer, caches, last/best checkpoints and history.
- `models/fa_transformer_v2_1_sft/` — SFT checkpoints and history.
- `evaluation/fa_prompts_v2.jsonl` and `evaluation/SCORING.md` — 100 fixed manual prompts and human scoring guide.

The current Digiato sample is intentionally only a technical/news pilot. It is not representative of general Persian language use. Expand data diversity only after checking the rights and provenance of each source; the Digiato terms remain non-commercial under the declared CC BY-NC-SA 4.0 license.
