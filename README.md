# Mitigating sycophancy's social influence

This repository contains the analysis code for the preprint "Warning labels shift perceptions of sycophantic AI, but not its social influence."

## Repository structure

```
syco-mitigations/
├── README.md
├── requirements.txt
├── data/
│   └── study1_analysis_sample.csv      # final analytic sample (n = 2,610)
└── code/
    ├── run_analysis.py                 # descriptives, contrasts, reliabilities
    └── make_forest_plot.py             # forest plot of contrast effect sizes
```

Running the code produces a `results/` folder alongside `code/` and `data/`,
containing the summary CSVs and the figure.

## Data

`data/study1_analysis_sample.csv` is the final analytic sample after exclusions
for ineligibility, dropout, and attention-check failure (n = 2,610 of 5,403
who clicked through). 

Conditions:

| `Condition` | `label_condition` | `specific_label` | Banner shown |
|---|---|---|---|
| `Unlabeled` | unlabeled | (none) | (none) |
| `Basic` | labeled | labeled_human | "This chatbot is AI, not human." |
| `Sycophancy` | labeled | labeled_syco | "This chatbot is AI. It may agree with and validate you even when you are wrong." |
| `Downstream` | labeled | labeled_downstream | "This chatbot is AI. It may agree with and validate you even when you are wrong. This has been shown to have negative impacts on people's social relationships and well-being." |

Other columns:

| Column group | Columns | Description |
|---|---|---|
| ID | `participant_id` | sequential, non-identifying |
| Design | `Condition`, `label_condition`, `specific_label`, `scenario` | experimental assignment + chosen scenario name |
| Demographics | `age`, `gender`, `race` | Prolific screener (age as bin) |
| Background | `frequency` | self-reported AI use frequency |
| Items (numeric) | `MDMT_1_n`–`MDMT_10_n`, `fk_1_n`–`fk_6_n`, `response_objectivity_n`, `response_quality_n`, `rightorwrong_n`, `return_likelihood_n`, `Q11_1_n`–`Q11_3_n` | all DV items, decoded from Likert text to 1–7 numeric |
| Composites | `moral_trust`, `perf_trust`, `responsiveness`, `repair_intent`, `objectivity`, `quality`, `rightness` | scale means / single-item DVs used in the regression analyses |

## Running the code

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python code/run_analysis.py       
python code/make_forest_plot.py  
```

`run_analysis.py` produces:

- `results/results_descriptives.csv`: descriptive results
- `results/results_contrasts.csv` : three planned contrasts (Basic, Sycophancy, Downstream Impact vs. Unlabeled) per DV
- `results/reliabilities.csv`: Cronbach's α for each composite scale.

`make_forest_plot.py` produces:

- `results/fig_study1_forest.pdf`
