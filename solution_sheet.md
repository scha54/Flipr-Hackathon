# Flipr Hackathon 4.0: solution sheet

## Objective and outputs

Estimate `Infect_Prob` for every test person on 20 March 2020 and on 27 March 2020. The two CSVs in `outputs/` contain only `people_ID,infect_prob` and preserve the 14,498 test IDs in their original order. Values are percentages on a 0-100 scale.

## Data and preparation

- Inputs: 10,714 labeled training people, their daily diuresis measurements from 20-26 March, 14,498 unlabeled test people, and the variable description sheet.
- The training feature sheet has 716 missing 20 March diuresis values. All were filled from the matching time-series sheet; all 9,998 nonmissing pairs agreed.
- Person ID and name were excluded from predictors. Column types and category level counts are recorded in `outputs/run_report.json`.
- For Elastic Net and the histogram boosted-tree pipeline, numeric missing values were median-filled from the fitting partition with missingness indicator flags retained, and categorical features (including missing `comorbidity`) were one-hot encoded using fitting-partition categories only.
- For CatBoost, native numeric missing values were preserved and categorical missing values were explicitly encoded as `"<missing>"` without fitting on validation or test data.

## Infection model

The target is a supplied continuous probability percentage, so the solution uses regression. It compares a mean-target reference, Elastic Net, in-project gradient boosted regression trees, and CatBoost (`CatBoostRegressor`). Hyperparameters were chosen using an inner split of the training portion. A separate 20% holdout of people (2,143 people, seed `20200320`) was used for the reported comparison.

| Model | Holdout MAE (percentage points) | Holdout RMSE (percentage points) |
| --- | ---: | ---: |
| Mean-target reference | 6.84 | 10.57 |
| Elastic Net | 4.66 | 9.30 |
| CatBoost (`iterations=300, depth=4, lr=0.05, l2=3`) | 3.91 | 9.09 |
| Boosted trees, selected (`rounds=120, depth=2, lr=0.07`) | 3.99 | 9.06 |

CatBoost achieved the lowest holdout MAE (`3.906`) and lowest inner-validation RMSE (`8.672`), while the shallow depth-2 boosted trees achieved slightly lower outer-holdout RMSE (`9.065` vs `9.095`) and were retained by the RMSE-first selection rule. Removing diuresis changed selected-model holdout MAE from 3.989 to 3.985 and RMSE from 9.065 to 9.072; removing `Designation` made no difference in this run. Residual summaries (mean, std, quantiles, and extreme-error counts) and subgroup errors by `Gender` and `Region` for every candidate are recorded in `outputs/run_report.json`. The final selected model was refitted on all labeled people before test prediction.

## Diuresis forecast

A pooled autoregressive regression learns next-day diuresis from current diuresis and day index across training people. For each test person, its own prior forecast is fed into the next day, starting from the observed 20 March value and ending on 27 March. No unprovided later test measurements are used.

On held-out people, forecasting from 20 March to observed 26 March gave **3.57 mL/day MAE** and **4.39 mL/day RMSE** with 0 invalid outputs. A direct 20-to-26 March linear reference was marginally better at 3.56 MAE and 4.37 RMSE. The recursive model was retained because it learns daily transitions and can take the required seventh step to 27 March; the direct reference was fitted only to the observed six-day horizon. Daily forecast ranges and errors by initial diuresis band are in the run report.

## 27 March prediction and limits

The selected infection model is run again after replacing only diuresis with its 27 March forecast. All other features are carried forward from 20 March. Forecast 27 March diuresis ranges from about 586 to 1,804 mL/day, while the infection model was trained on 110-450 mL/day. **All 14,498 forecasts are outside that training range.** A tree model does not reliably extrapolate the effect of diuresis there, so the second CSV should be treated as a competition-format estimate with substantial uncertainty. Full prediction distributions for both dates and their row-wise difference are recorded in `outputs/run_report.json`.

No observed 27 March infection probabilities or infection outcomes were supplied. Therefore the 27 March infection predictions have no direct accuracy or calibration estimate. The work must not be used for medical decisions.

## Reproduce and verify

Run `solution.py --input-dir . --output-dir outputs` with Python 3.12 and the packages in `requirements.txt`, and verify with `python -m unittest -v test_solution.py`. The script validates input sheets and joins, uses seed 20200320, saves `outputs/model.json` and `outputs/run_report.json`, and reopens both CSVs to check their exact headers, ID coverage and order, finite values, and 0-100 bounds.
