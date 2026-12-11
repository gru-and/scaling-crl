# Paragraphs to rewrite in your own words

All 12 scored 100% AI on GPTZero (basic scan, paragraph alone), in three
different styles written by Claude. Tick a box once your own version is in.

| Done | Para | Location | Starts with |
|---|---|---|---|
| [ ] | P06 | `sections/method.tex:11` | The positive goal for a state--action pair … |
| [ ] | P08 | `sections/method.tex:40` | The LeJEPA paper scales the two-view loss … |
| [ ] | P09 | `sections/implementation.tex:4` | I used the humanoid environment … |
| [ ] | P10 | `sections/implementation.tex:6` | Each run lasted 100 million environment steps … |
| [ ] | P11 | `sections/implementation.tex:8` | After each of the 100 training epochs … (plus the repository paragraph) |
| [ ] | P16 | `sections/results_sweep.tex:4` | Before tuning anything … |
| [ ] | P17 | `sections/results_sweep.tex:6` | For the two-view loss I tried … |
| [ ] | P19 | `sections/results_repr.tex:5` | A high rank says nothing … |
| [ ] | P21 | `sections/discussion.tex:4` | I think the main reason for the gap … |
| [ ] | P22 | `sections/discussion.tex:6` | Dropping the negatives did not make training faster … |
| [ ] | P23 | `sections/discussion.tex:8` | The study has some clear limits … |
| [ ] | P25 | `sections/conclusion.tex:6` | Three of my results help to explain this gap … |

Facts that must survive a rewrite (numbers are checked against the results):

- P06: geometric offset with gamma = 0.99; in-batch negatives; logsumexp penalty.
- P08: LeJEPA form (1-lambda) L_pair/4 + lambda R/2, i.e. twice the regulariser weight.
- P10: 100M steps; depths 4/8/16/32 x 256 units; batch 512; Adam 3e-4; CUDA 12 port; float16 replay.
- P11: 512 eval episodes per epoch; mean of last 10 evals; 5 seeds x 2 repeats; one InfoNCE depth-8 run missing.
- P17: lambda 0.01/0.05/0.2/0.5 at depth 16; 0.05 best (5.8 -> 16.6 steps); depth 32: 74% vs 38% success, 16.0 vs 647.8 steps; projector 68%, 14.9 steps.
- P19: 160 goals, 0.25-10 m; Spearman +0.16 (InfoNCE) vs -0.21 (SIGReg) on walking trajectories.
- P22: 3.8 h vs 3.5 h at depth 32.

## After rewriting

1. Rebuild: `& C:\dev\uni\scaling-crl-cuda12\report\build_report.ps1`
2. Regenerate the index: `python analysis/ai_index.py` - changed sentences show as `not_scanned`.
3. Ask Claude to re-scan the changed paragraphs and log the results in `scans.csv`.
