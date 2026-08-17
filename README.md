# Stroke Outcome Prediction on the International Stroke Trial

Code accompanying the paper:

> **Machine Learning for Stroke Outcome Prediction: Comparing Tabular Models to Clinical Scores on IST.**
> Jaime L. Kruger and Mkhuseli Ngxande. SWITCH+ 2026 (MICCAI 2026 Satellite Event), Strasbourg.

Four tabular models (logistic regression, random forest, SVM, gradient boosting) are trained on the
International Stroke Trial to predict death or dependence at six months, and compared against
reimplementations of the PLAN and iScore clinical scores.

## What's included

```
experiments/ml_training/
  datasets_outcome.py             IST loader, outcome mapping, feature construction, splits
  features_outcome.py             standardisation, PLAN and iScore reimplementations
  train_outcome.py                4 models, 5-fold grid search, bootstrap CIs, DeLong tests
  evaluate_outcome.py             AUROC/AUPRC/Brier/ECE, reliability diagrams
  feature_importance_outcome.py   permutation importance (per-column)
  grouped_importance_switch.py    permutation importance with one-hot columns permuted as a block
  reviewer_analyses_switch.py     feature correlation, bootstrap CIs on ECE, hyperparameter summary

experiments/figure_scripts/
  generate_switch_figures.py      the paper's figures

experiments/results/outcome/      all result files behind the reported numbers
```

## Data

The IST dataset is **not redistributed here**. It is openly available from Edinburgh DataShare:

<https://datashare.ed.ac.uk/handle/10283/128>

Download `IST_corrected.csv` and place it in `data/ist/`. The loader looks for that filename.

## Reproducing the paper

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python experiments/ml_training/train_outcome.py          # train and evaluate the four models
python experiments/ml_training/grouped_importance_switch.py   # grouped permutation importance
python experiments/ml_training/reviewer_analyses_switch.py    # correlation, ECE bootstrap
python experiments/figure_scripts/generate_switch_figures.py  # figures
```

`grouped_importance_switch.py` refits logistic regression and asserts that it reproduces the
published test AUROC (0.7856) before computing anything, so a mismatch fails loudly rather than
producing quietly wrong numbers.

## A note on permutation importance

`sklearn.inspection.permutation_importance` shuffles each column independently. For one-hot encoded
categoricals this produces impossible records — a patient simultaneously drowsy and unconscious, or
neither — and the resulting importances are not interpretable; in this dataset it gave the
`unconscious` indicator a large *negative* importance. `grouped_importance_switch.py` permutes each
categorical's columns together under one shared row permutation, which preserves mutual exclusivity.
The paper reports the grouped results.

## Citation

```bibtex
@inproceedings{Kruger2026Outcome,
  title     = {Machine Learning for Stroke Outcome Prediction: Comparing Tabular Models to Clinical Scores on IST},
  author    = {Kruger, Jaime L. and Ngxande, Mkhuseli},
  booktitle = {SWITCH+ 2026 (MICCAI 2026 Satellite Events)},
  year      = {2026}
}
```

## License

MIT (see `LICENSE`). Research and educational use only; not for clinical use.
