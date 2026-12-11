<p align="center"><a href="README.md"><img src="../../.github/assets/lang-zh-off.svg" alt="繁體中文"></a> <a href="README.en.md"><img src="../../.github/assets/lang-en-on.svg" alt="English"></a></p>

# Analysis code of the course report (Design and Analysis of Experiments)

← Back to [competition 1](../README.en.md)

This folder holds the analysis code of the final report for the NCKU course "Design and Analysis of Experiments": *Identifying players from sets of Go game records — a review and re-analysis of the AI CUP 2026 competition experiments*. The report re-analyses the per-question scores saved during competition 1 with the course methods (paired comparisons, analysis of variance, randomized complete block designs, factorial designs). Every number in the report comes from the JSON files these scripts write.

## Scripts

| Script | Content | Output |
|---|---|---|
| `tools/load_data.py` | Builds the long table of 19,200 questions × 14 saved recipes from the saved per-question scores and validation-episode settings, and checks the set means against the competition records (also prepares the competition 2 data) | `data/comp1_long.csv.gz` |
| `tools/a15_recompute.py` | Re-scores all 16 combinations of the four added evidence terms with the competition's own scoring; the 6 saved combinations are reproduced exactly | `data/a15_per_question.npz` |
| `tools/ch5_comp1.py` | Chapter 5: two-sample and paired *t* tests, sample size and power, *F* test on variances | `data/ch5_comp1.json`, Fig. 5.1 |
| `tools/ch67_comp1.py` | Chapters 6–7: one-way ANOVA, residual checks, multiple comparisons, orthogonal contrasts, nonparametric tests, RCBD, variance components, relative efficiency | `data/ch67_comp1.json`, Figs. 6.1, 7.1 |
| `tools/review_calc.py` | Supplementary tests for chapters 5–7 (error variances, Bonferroni paired comparisons, power, …) | `data/review_calc.json` |
| `tools/ch8f_comp1.py` | Initial observations (chapter 3) and the factorial designs of chapter 8 (four-, three- and two-factor) | `data/ch8f_comp1.json`, Figs. 3.1, 8.1–8.3 |
| `tools/supp_comp1.py` | Supplementary numbers for chapters 3, 5 and 7 | `data/supp_comp1.json` |
| `tools/report_fig_style.py` | Figure style (Times New Roman + DFKai-SB) | — |

`review_calc.py` also holds the supplementary calculations of the companion report (competition 2) and reads the outputs of `ch5_comp2.py` and `ch67_comp2.py`, so those two scripts are included as well.

## Running

Python 3.12 with NumPy, SciPy, pandas, statsmodels and matplotlib. The inputs are the results saved while the competition ran (`per_question.npz`, `RESULT.json`, each validation set's `EPISODES.json`, … under `runs/`); they are not in git. Point `AICUP_COMP1_DIR` (and `AICUP_COMP2_DIR` for competition 2) to the competition folders. `a15_recompute.py` also needs the competition's evaluation script `scripts/final_eval_20261123_v1.py` and should run in the competition environment.

Run in order (from `comp1/course_report/`):

```bash
python tools/load_data.py
python tools/a15_recompute.py
python tools/ch5_comp1.py
python tools/ch67_comp1.py
python tools/ch5_comp2.py      # needed by review_calc.py
python tools/ch67_comp2.py     # needed by review_calc.py
python tools/review_calc.py
python tools/ch8f_comp1.py
python tools/supp_comp1.py
```

Outputs go to `data/` (JSON and intermediate files) and `render/figs/` (figures); neither is committed.
