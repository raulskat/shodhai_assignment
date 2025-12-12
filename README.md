# Policy Optimization for LendingClub Loans

This repository contains an end-to-end workflow that compares a supervised deep learning classifier against an offline RL policy for approving or denying LendingClub loans.

## Project Layout
- `accepted_2007_to_2018Q4.csv` – raw dataset (place in repo root).
- `src/` – reusable helpers for preprocessing, supervised model training, and offline RL.
- `notebooks/` – exploratory notebooks (EDA, supervised model, offline RL).
- `reports/final_report.md` – write-up answering the analysis prompts.
- `requirements.txt` – Python dependencies.

## Environment Setup
```bash
python -m venv .venv
.\.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

> The dataset is large (~7GB). The notebooks load a subset of columns and optionally sample rows for faster iteration; adjust `n_rows` or `sample_frac` as your hardware allows.

## Running the Workflows
1. **EDA & preprocessing:** open `notebooks/01_eda_preprocessing.ipynb` and run all cells. This inspects distributions, missingness, and produces the cleaned feature set plus target labels.
2. **Supervised model:** open `notebooks/02_supervised_dl.ipynb` to train the PyTorch MLP and report AUC/F1 on a held-out test split.
3. **Offline RL:** open `notebooks/03_offline_rl.ipynb` to build the offline dataset, train a CQL agent with `d3rlpy`, and report the estimated policy value.

## Reproducing Key Metrics via Scripts
If you prefer scripts over notebooks, you can adapt the snippets in `src/`:
- Use `data_utils.load_lendingclub`, `label_status`, and `preprocess_features` to build `X, y`.
- Train the MLP with `supervised_model.train_model` and evaluate with `supervised_model.evaluate_model`.
- Build an offline dataset with `data_utils.build_offline_dataset` and train a CQL agent with `offline_rl.train_cql`.

## Reporting
Draft your answers to the comparison/analysis prompts in `reports/final_report.md` and export to PDF for submission. Update the metrics and examples in that report after running the notebooks on your chosen sample size.

