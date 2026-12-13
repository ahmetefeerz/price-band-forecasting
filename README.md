# Price-Band Forecasting from Daily Sales Data

An end-to-end machine learning pipeline that predicts which of **five price bands** a product's next-day price will fall into, and estimates net profit after a **15% platform commission**. It covers data generation, leakage-checked feature engineering, model comparison, profit analysis, an Excel data-entry template and a prediction CLI.

> Türkçe ayrıntılı dokümantasyon: [README.tr.md](README.tr.md)

> **Data note:** the bundled dataset is **synthetic**: 730 days generated from a causal pricing model. The results below show that the pipeline works; they do not predict accuracy on real business data (see [Limitations](#limitations)).

## Results

Synthetic data, `RANDOM_STATE = 42`, last 20% of days (145) held out in time order.

| Metric | Value |
|---|---|
| Test accuracy | **95.17%** (chance level for 5 classes: 20%) |
| Time-series CV (5 folds) | 92.1–92.3% depending on library versions |
| Top-2 accuracy / ±1 band tolerance | 100% / 100% |
| Best baseline without feature engineering | 33.1% |
| Daily profit MAPE | 11.4% |
| Best model | Ordinal HistGradientBoosting (regression → binning), 58 features |

The test-accuracy figure was reproduced with `run_all.py` on Python 3.14, pandas 3.0, scikit-learn 1.9, XGBoost 3.3. The original run used scikit-learn 1.8 and gave a CV mean of 92.08%.

## Key technical decisions

- **Leakage control.** `assert_no_leakage()` stops the run if a same-day price or quantity feature enters the feature set. Rolling windows are shifted before aggregation (`shift(1).rolling(n)`), and bin edges are learned from the training split only, with open `±inf` outer edges.
- **Ordinal formulation.** Price bands are ordered, so `OrdinalBinClassifier` regresses the continuous price and bins the prediction. Class probabilities are derived from the distance to bin edges under a normal assumption. On this data, this change took accuracy from about 70% to 95%.
- **Correct label order.** `sklearn.LabelEncoder` sorts labels alphabetically, which breaks ordinal metrics without any error. A custom `OrdinalLabelEncoder` enforces the semantic order.
- **Time-aware validation.** A chronological split plus `TimeSeriesSplit`; no random shuffling.
- **Measured accuracy ceiling.** The pricing formula was rebuilt with its known parameters to estimate the irreducible noise. The resulting ceiling (~92.5%) showed that further tuning would not help.
- **Domain feature.** A single rule-based price-estimate feature carries about 80% of total importance. Multiplicative interaction terms capture the `base × (1 − discount)` structure.

## Pipeline

```
01_data_generator.py  → sales_data_v2.csv
02_model_pipeline.py  → model_artifacts.joblib, model_report.json, model_comparison.csv,
                        feature_importance_v2.csv, model_predictions.csv
03_excel_template.py  → satis_veri_sablonu.xlsx   (independent)
04_visualization.py   → 4 PNG dashboards
05_predict.py         → predictions for new days (needs 02)
run_all.py            → dependency check, runs 01–04 in order, verifies the 11 outputs
```

Models compared (7 models × 2 feature sets = 14 runs): Logistic Regression, Random Forest, Gradient Boosting, XGBoost, and ordinal variants of Ridge, HistGradientBoosting and Random Forest. The best model is tuned with `RandomizedSearchCV` (40 iterations) over `TimeSeriesSplit`.

## Installation

Python 3.10+ is required.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Set an output directory first. If you don't, the scripts write to `/mnt/user-data/outputs`.

```bash
# Linux/macOS
export SALES_OUTPUT_DIR=./output
# Windows PowerShell
$env:SALES_OUTPUT_DIR = ".\output"

python run_all.py                # full pipeline, about 80 s on a laptop CPU
python 05_predict.py --demo      # sample prediction
```

`run_all.py` options: `--cikti DIR` (output directory), `--atla 01 03` (skip steps, for example when you bring your own data).

Single-day prediction:

```bash
python 05_predict.py --maliyet 63.5 --rakip 98.0 --stok 620 --kampanya 1 --indirim 0.12 --adet 30
```

| Flag | Meaning |
|---|---|
| `--maliyet` | Unit cost (required for single-day prediction) |
| `--rakip` | Competitor price (required) |
| `--stok` | Start-of-day stock (required) |
| `--kampanya`, `--indirim`, `--pazarlama`, `--tatil` | Promotion flag, planned discount, marketing spend, holiday flag |
| `--adet` | Expected units, enables profit estimation |
| `--csv FILE` | Batch prediction |
| `--gecmis FILE` | History used to build lag features (default: generated data) |

Inputs are validated before prediction: out-of-range values, missing columns, unparseable or duplicate dates and dates before the history all produce a one-line error.

## Using your own data

Fill in the generated Excel template (`satis_veri_sablonu.xlsx`), export the *Veri Girişi* sheet as CSV, point `INPUT_CSV` in `02_model_pipeline.py` to it, and run steps 02 and 04. Requirements:

- Consecutive days with no gaps; enter `Adet=0` for days without sales.
- `Stok_Baslangic` must be **start-of-day** stock.
- Fill `Indirim_Orani` only if the discount is known before the price is set; otherwise it leaks future information.
- About 40+ samples per class (365+ days for 5 bands).

## Limitations

- Accuracy on real data will be lower than on the synthetic set, especially when prices are negotiated rather than rule-based.
- The model predicts *which* band the price will fall in, not the *optimal* price. It is not a causal or elasticity model.
- Bin edges reflect the training distribution; retrain after major cost or market shifts.

## Project structure

```
01_data_generator.py   02_model_pipeline.py   03_excel_template.py
04_visualization.py    05_predict.py          run_all.py
requirements.txt       README.md              README.tr.md
```

Code identifiers, CLI flags and console output are in Turkish.

## License

No license file has been added yet. All rights are reserved until one is.
