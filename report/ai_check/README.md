# AI-detector checks

- `scans.csv`: log of every detector scan, one row per sentence per scan.
  - Only append new rows; never edit old ones.
  - `label` is what the detector reported:
    - `high_ai`, `medium_ai`, `high_human`: sentence-level impact from the advanced scan.
    - `ai`: sentence highlighted in the basic scan.
    - `not_listed`: scanned, but the sentence was not in the shown top lists.
    - `doc_ai_100`: only a whole-text score exists.
    - `para_ai`, `para_mixed`, `para_human`: the sentence's paragraph was scanned on its own (scope `paragraph`), and this is the paragraph's dominant class.
  - `group_*` are the AI / mixed / human percentages of the scanned text (whole group or single paragraph).
  - `group` holds the paragraph id for paragraph scans, e.g. `method P06`.
- `sentence_index.csv`: all sentences of the current report.
  - Each sentence carries its paragraph's latest scores (`para_ai`, `para_mixed`, `para_human`, `para_label`) and, where one exists, its latest sentence-level label (`sentence_label`).
  - Generated; do not edit by hand.
  - A sentence that was reworded after its scan shows `not_scanned` until it is checked again.

To continue after new scans or text edits:

```
python analysis/ai_index.py
```

GPTZero free plan, as of 2026-12-10:
- one sentence-level ("advanced") scan per account, already used;
- basic scans give the whole-text score and highlight each sentence, without per-sentence probabilities;
- 10,000 words per month.
