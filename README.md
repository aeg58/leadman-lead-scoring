# LeadMan: which leads will buy?

Course project for **SEN22325E Learning from Data** (Fatih Sultan Mehmet Vakıf University, Fall 2026).
Author: Ali Erdem Gedik · Instructor: Assist. Prof. Belaynesh Chekol

LeadMan is a supervised classification model that scores the leads of an online education
company, so that a sales team can call the leads most likely to buy first.

## Result in one table

Final model: random forest on 10 input columns (47 features after encoding), decision threshold 0.30. The test set was used once, at the end.

| | ROC-AUC | Recall | Precision | F1 | Leads called |
|---|---|---|---|---|---|
| Validation (model trained on the training set) | 0.871 | 0.850 | 0.689 | 0.761 | 47.5% |
| **Test** (model refitted on training + validation) | **0.870** | **0.841** | **0.674** | **0.748** | **48.1%** |

Test ROC-AUC 95% bootstrap interval: 0.850–0.889. In plain words: calling about half of the
list reaches about 84% of the buyers.

The main finding is about **data leakage**: with the columns the sales team fills in after
talking to a lead (`Tags`, `Lead Quality`), logistic regression jumps from 0.859 to 0.972
on validation. These columns, and `Last Activity`, are left out of the final model.
Details are in the report (`LeadMan_Report/LeadMan_Report.pdf`).

## Folder structure

```
data/                     dataset goes here (not in the repository, see below)
LeadMan_EDA/              1. exploratory analysis, cleaning and preprocessing
  LeadMan_EDA_Preprocessing.ipynb
  make_tables.py          turns output/*.csv into LaTeX tables for the EDA report
  report/                 LaTeX source of the EDA report
  *.pdf                   proposal, EDA report and notebook PDF (October 2026)
LeadMan_Modeling/         2. models
  LeadMan_Modeling.ipynb  first round: six models, baseline, tuning
  LeadMan_Final_Model.ipynb  final round: Last Activity test, statistical comparison,
                             threshold, test set, feature importance
  figures/  output/       written by the notebooks
LeadMan_Report/           3. final report
  main.tex  fig/          LaTeX source (compiled on Overleaf)
  report_checks.py        extra checks used in the report (train/validation only)
  report_figures.py       report figures not produced by the notebooks
  checks/                 CSV output of report_checks.py
LeadMan_Reflection/       individual reflection report (LaTeX source and PDF)
```

## How to run

1. **Python 3.12** and a virtual environment:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Data.** Download `Lead Scoring.csv` and `Leads Data Dictionary.xlsx` from
   [Kaggle: Lead Scoring Dataset (A. Chatterjee)](https://www.kaggle.com/datasets/amritachatterjee09/lead-scoring-dataset)
   and put both files in `data/`. The dataset is not included in this repository
   because its license is listed as "Unknown" on Kaggle.

3. **Run in this order.** Each notebook is run from its own folder (Jupyter does this by default).

   | Step | What | Writes |
   |---|---|---|
   | 1 | `LeadMan_EDA/LeadMan_EDA_Preprocessing.ipynb` | `LeadMan_EDA/figures`, `LeadMan_EDA/output`, `data/processed` |
   | 2 | `LeadMan_Modeling/LeadMan_Modeling.ipynb` | `LeadMan_Modeling/figures`, `LeadMan_Modeling/output` |
   | 3 | `LeadMan_Modeling/LeadMan_Final_Model.ipynb` (needs step 2) | `LeadMan_Modeling/figures`, `output`, `output/leadman_final_model.joblib` |
   | 4 | `cd LeadMan_Report && python report_checks.py && python report_figures.py` (needs step 3) | `LeadMan_Report/checks`, `LeadMan_Report/fig` |

   From the command line, step 1 for example:

   ```bash
   cd LeadMan_EDA && jupyter nbconvert --to notebook --execute --inplace LeadMan_EDA_Preprocessing.ipynb
   ```

   All random steps use fixed seeds (`random_state=42`; `report_checks.py` also uses 7 and 2026).
   A clean run in a new environment (7 December 2026) reproduced every number of the final
   notebook and of the report checks exactly; only measured times change from run to run, and
   a few first-round numbers in `LeadMan_Modeling.ipynb` moved by at most 0.001.
   The whole run takes about 3–4 minutes on a laptop.

## Rules followed

- Split once, stratified: 70% training, 15% validation, 15% test (`random_state=42`).
- Every preprocessing step (imputation, outlier caps, encoding, scaling) is fitted inside a
  scikit-learn `Pipeline` on training data only.
- Model and threshold choices use cross-validation on the training set and the validation set.
  The test set is opened once, in the last section of `LeadMan_Final_Model.ipynb`.
- `report_checks.py` and `report_figures.py` use only training and validation data.

## Tools and AI use

Python with pandas, NumPy, scikit-learn, SciPy, Matplotlib, joblib and Jupyter.
Generative AI assistants (Claude, ChatGPT and Gemini) were used for background research,
generating and debugging code, drafting and editing text, independent reviews of the report and
the notebooks, and the slides and illustrations of the presentation. The phases are listed in
`LeadMan_Reflection/LeadMan_Reflection.pdf`. All analysis decisions
and results were reviewed and approved by the author, who is responsible for the content.
