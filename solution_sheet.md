# Flipr Hackathon 4.0: solution sheet

## Objective and outputs

Estimate `Infect_Prob` for every test person on 20 March 2020 and on 27 March 2020. The two CSVs in `outputs/` contain only `people_ID,infect_prob` and preserve the 14,498 test IDs in their original order. Values are percentages on a 0-100 scale.

## Data and preparation

- Inputs: 10,714 labeled training people, their daily diuresis measurements from 20-26 March, 14,498 unlabeled test people, and the variable description sheet.
- The training feature sheet has 716 missing 20 March diuresis values. All were filled from the matching time-series sheet; all 9,998 nonmissing pairs agreed.
- Person ID and name were excluded from predictors. Other numeric missing values were median-filled from the fitting partition; missing numeric flags were retained. Missing categories, including `comorbidity`, were represented explicitly.
- Categorical features were encoded using fitting-partition categories only. The same preparation was applied to validation and test records.

## Infection model

The target is a supplied continuous probability percentage, so the solution uses regression. It compares a mean-target reference, Elastic Net, and in-project gradient boosted regression trees. Hyperparameters were chosen using an inner split of the training portion. A separate 20% holdout of people was used for the reported comparison.

| Model | Holdout MAE (percentage points) | Holdout RMSE (percentage points) |
| --- | ---: | ---: |
| Mean-target reference | 6.84 | 10.57 |
| Elastic Net | 4.66 | 9.30 |
| Boosted trees, selected | 3.99 | 9.06 |

The selected model uses 120 boosting rounds, learning rate 0.07, and depth-2 trees. Removing diuresis changed holdout MAE from 3.989 to 3.985 and RMSE from 9.065 to 9.072; this is a small and mixed difference. Removing `Designation` made no difference in this run. The final selected model was refitted on all labeled people before test prediction.

CatBoost was specified in the design, but package installation failed from both available package indexes. The supplied solution uses a self-contained shallow-tree booster and records this substitution in `outputs/run_report.json`.

## Diuresis forecast

A pooled autoregressive regression learns next-day diuresis from current diuresis and day index across training people. For each test person, its own prior forecast is fed into the next day, starting from the observed 20 March value and ending on 27 March. No unprovided later test measurements are used.

On held-out people, forecasting from 20 March to observed 26 March gave **3.57 mL/day MAE** and **4.39 mL/day RMSE**. A direct 20-to-26 March linear reference was marginally better at 3.56 MAE and 4.37 RMSE. The recursive model was retained because it learns daily transitions and can take the required seventh step to 27 March; the direct reference was fitted only to the observed six-day horizon. Daily forecast ranges and errors by initial diuresis band are in the run report.

## 27 March prediction and limits

The selected infection model is run again after replacing only diuresis with its 27 March forecast. All other features are carried forward from 20 March. Forecast 27 March diuresis ranges from about 586 to 1,804 mL/day, while the infection model was trained on 110-450 mL/day. **All 14,498 forecasts are outside that training range.** A tree model does not reliably extrapolate the effect of diuresis there, so the second CSV should be treated as a competition-format estimate with substantial uncertainty.

No observed 27 March infection probabilities or infection outcomes were supplied. Therefore the 27 March infection predictions have no direct accuracy or calibration estimate. The work must not be used for medical decisions.

## Reproduce and verify

Run `solution.py --input-dir . --output-dir outputs` with Python 3.12 and the packages in `requirements.txt`. The script validates input sheets and joins, uses seed 20200320, saves `outputs/model.json` and `outputs/run_report.json`, and reopens both CSVs to check their exact headers, ID coverage and order, finite values, and 0-100 bounds.
