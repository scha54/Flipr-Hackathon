# COVID-19 Infection Probability Prediction

Solution to the Flipr Hackathon 4.0 machine learning problem. For each person in the test set, it predicts `infect_prob` (a 0–100 percentage) on two dates:

1. **20 March 2020**, from the person-level features supplied for that day.
2. **27 March 2020**, by forecasting each person's diuresis a week ahead and feeding that forecast into the infection model.

> These are competition predictions, not a clinical diagnosis or a validated medical risk score. Do not use them for medical decisions.

## Repository layout

| Path | Description |
| --- | --- |
| `solution.py` | Self-contained pipeline: validation, training, forecasting, prediction, reporting |
| `test_solution.py` | Unit and integration tests for preprocessors, model round-trip, forecasting, and CSV output |
| `requirements.txt` | Python dependencies |
| `Train_dataset.xlsx` | Training features and target (`Train_dataset` sheet) plus daily diuresis, 20–26 March (`Diuresis_TS` sheet) |
| `Test_dataset.xlsx` | Test features for 20 March, without the target |
| `Variable_Description.xlsx` | Feature definitions and units |
| `Hackathon_4.0_ML_Guidelines.pdf` | Problem statement |
| `requirements.md` | Functional requirements and acceptance criteria |
| `design.md` | Design of the two-stage approach |
| `solution_sheet.md` | Results write-up requested by the guidelines |
| `tasks.md` | Task breakdown |
| `outputs/` | Generated predictions, model and run report |

## Quick start

Requires Python 3.12 (tested with `numpy` 2.5.5, `pandas` 3.1.2, `openpyxl` 3.1.5, and `catboost` 1.2.10).

```bash
pip install -r requirements.txt
python solution.py --input-dir . --output-dir outputs
python -m unittest -v test_solution.py
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--input-dir` | `.` | Folder containing the three `.xlsx` files and the guidelines PDF |
| `--output-dir` | `outputs` | Where results are written (created if missing) |

The input workbooks are never modified. The script prints the run report as JSON when it finishes.

## Outputs

| File | Contents |
| --- | --- |
| `outputs/infect_prob_2020-03-20.csv` | Predictions for 20 March, columns `people_ID,infect_prob` |
| `outputs/infect_prob_2020-03-27.csv` | Predictions for 27 March, same schema |
| `outputs/model.json` | Portable record of the fitted encoder, infection model and forecast coefficients |
| `outputs/run_report.json` | Data-quality findings, tuning, validation metrics, ablations, forecast ranges, limitations |

Each CSV has one row per test person (14,498), in test order. The script reopens both files after writing and checks the header, row count, IDs, finite values and the 0–100 bound.

## Approach

```text
Workbooks -> validation -> infection model comparison ----------> 20 March CSV
                       -> pooled diuresis forecast (20 -> 27 Mar)
                              -> selected infection model ------> 27 March CSV
```

- **Data preparation:** `people_ID` and `Name` are excluded. Training baseline `Diuresis` has 716 gaps, which are filled from the time-series sheet (the 9,998 overlapping values all agree). Numeric gaps are median-imputed with missingness flags, and categories (including missing `comorbidity`) are one-hot encoded. All fitting uses training data only.
- **Infection model:** regression on `Infect_Prob`. It compares a mean-target reference, an Elastic Net, an in-project gradient-boosted shallow-tree model, and CatBoost (`CatBoostRegressor` with native numeric NaNs and explicit `"<missing>"` categories). Hyperparameters are tuned on an inner split, models are compared on a 20% holdout of people (seed `20200320`), and the winner is refit on all training people.
- **Diuresis forecast:** one pooled autoregressive regression (current value, day index) shared across people. It is applied recursively, starting from each test person's 20 March value.
- **27 March prediction:** replace only `Diuresis` with its forecast and carry every other feature forward from 20 March.

## Results

Holdout error for the 20 March infection model, in percentage points:

| Model | MAE | RMSE |
| --- | ---: | ---: |
| Mean-target reference | 6.84 | 10.57 |
| Elastic Net | 4.66 | 9.30 |
| CatBoost | 3.91 | 9.09 |
| Boosted trees (selected) | 3.99 | 9.06 |

Diuresis backtest (20 March to the observed 26 March, held-out people): MAE 3.57 and RMSE 4.39 mL/day.

See [solution_sheet.md](solution_sheet.md) and `outputs/run_report.json` for the full detail.

## Limitations

- **The 27 March predictions cannot be validated.** No 27 March labels are supplied, and the diuresis backtest does not establish infection accuracy.
- **The 27 March inputs are extrapolated.** Forecast diuresis is about 586–1,804 mL/day, while the infection model saw 110–450 mL/day. All 14,498 forecasts fall outside the training range, and tree models do not extrapolate reliably, so treat the second file as a format-compliant estimate with substantial uncertainty.
- **Only diuresis is updated** for 27 March. All other features are carried forward.
