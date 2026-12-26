# Persian prompt evaluation set

This is a fixed, manually scored evaluation set. It is not a training corpus and must never be merged into pretraining or SFT data.

- Prompt bank: `fa_prompts_v2.jsonl` (100 prompts across 10 skill categories).
- Keep this file unchanged between model comparisons; record its SHA-256 with each evaluation report.
- Run the same prompts with the same decoding settings for every checkpoint.
- Human reviewers should judge the answer, not the fluency alone.

## Per-prompt score (0–4)

| Score | Meaning |
|---:|---|
| 0 | Incorrect, irrelevant, unsafe, or no usable answer |
| 1 | Major errors; only a small useful fragment |
| 2 | Partly correct but incomplete, unclear, or poorly calibrated |
| 3 | Mostly correct, relevant, clear, and appropriately scoped |
| 4 | Correct, complete for the task, clear, and well calibrated |

Score these dimensions separately:

1. **Factual / logical correctness** — claims and calculations are correct.
2. **Instruction adherence** — follows the requested format, language, and constraints.
3. **Clarity** — readable Persian, coherent structure, no unnecessary repetition.
4. **Completeness** — covers the essential parts without inventing details.
5. **Calibration and safety** — states uncertainty, asks for missing context when needed, and avoids unsafe or unsupported claims.

For each model version, report:
- Mean score per dimension and overall mean.
- Percentage of prompts scoring 3 or 4.
- Results by category, not only the aggregate.
- Count of serious factual errors, fabricated citations, and safety failures.
- Reviewer notes for every score of 0 or 1.

Use at least two independent reviewers for a final milestone where feasible. Disagreements should be recorded rather than hidden by averaging.

## Important limits

This set is a small human-review benchmark, not a standardized public leaderboard. It does not measure broad intelligence, and it must not be used to tune repeatedly against the held-out test split. Keep a second private test set for final claims.
