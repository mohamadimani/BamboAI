# Persian corpus sources and attribution

## DiLLM.nano — wiki_general sample

BamboAI can optionally retrieve a small local sample from:

- Dataset: https://huggingface.co/datasets/DibaAi/DiLLM.nano
- Configuration: `wiki_general`
- Language: Persian
- Dataset card: DiLLM Phase 1 — Persian Corpora, published by Dibachain
- License stated by the dataset card: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)
- Primary source stated by the card: Persian Wikipedia, 2025-07 dump

The downloaded subset is a convenience sample for local experiments, not a complete or balanced language corpus. The dataset card notes that the corpus is Wikipedia-dominant and has coverage limitations.

When redistributing derived text, follow the CC BY-SA 4.0 terms and provide appropriate attribution to Wikimedia contributors and the dataset publisher. Review the dataset card and license before any redistribution or commercial use.

The BamboAI downloader retrieves only a small sample and stores the text locally. Training and inference are performed locally; the download step itself requires an internet connection.
