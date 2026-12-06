# Design: two-stage infection probability solution

## 1. Architecture

```text
Supplied workbooks
    -> schema and quality checks
    -> person-level preparation -----------------> infection model comparison
    -> training diuresis panel -> pooled forecast model          |
                                  |                               |
Test 20 March features -----------+-------------------------------+-> 20 March CSV
                                  -> 27 March diuresis forecast
                                       -> selected infection model -> 27 March CSV
```

Keep training, evaluation, and final inference separate. Save the selected preprocessing and model parameters so both outputs use the same infection model.

## 2. Data preparation

Join `Train_dataset` to `Diuresis_TS` by `people_ID` only after validating one-to-one keys. Use the 20 March time-series value to fill missing baseline `Diuresis` in training, and fail or report discrepancies where both sources have different values. Test baseline diuresis comes from `Test_dataset`.

Use numeric features as numbers and categorical features as categories. For Elastic Net, impute numeric missing values, add missingness flags where appropriate, standardize numeric features, and one-hot encode categories within a fitted training pipeline. For CatBoost, preserve category values and explicitly represent missing categories; impute numeric values only as required by the implementation. Never fit an imputer, scaler, or encoder on validation or test data.

Drop `people_ID` and `Name` from model inputs. Keep the feature list and each exclusion in the solution summary. Review `Designation` and the 20 March `Diuresis` effect through ablation experiments. The observed overall correlation of baseline diuresis with `Infect_Prob` is close to zero; that does not rule out conditional effects.

## 3. Infection model

The target is `Infect_Prob` in percentage points. Train:

1. **Elastic Net regression:** interpretable regularized baseline for the tabular features.
2. **CatBoost regression:** nonlinear candidate for mixed features and interactions.

Select based primarily on held-out MAE and RMSE, with residual and subgroup checks. Use tuning only within the training portion of the data. Do not describe the outputs as calibrated infection probabilities: the supplied target is already an estimated probability and no infection outcomes are available to assess calibration. Bound exported values to `[0, 100]` and record the number bounded.

## 4. Diuresis forecast model

Form training examples from adjacent days: current diuresis, day index, and optionally fixed 20 March person-level features predict next-day diuresis. Use a pooled regularized or tree-based regression model. Simpler shared trend models should be tested first because each person contributes only seven observed days.

At prediction time, initialize from a person's 20 March diuresis and apply the model seven times to obtain 27 March. The model must use its own prior forecast on each subsequent step. Keep forecasts for 21–27 March for diagnostics, but export only infection probabilities.

For validation, hold out people and perform the same recursive procedure for six steps to 26 March, the latest observed date. Compare against their actual 26 March value. A model trained or validated using held-out people's 21–25 March observations would overstate the performance available at test time. Check whether an even simpler direct forecast from initial diuresis to day 26 performs as well; retain the simpler model if errors are comparable.

## 5. 27 March inference and limits

Copy each test row, replace only `Diuresis` with its 27 March forecast, and run the selected infection pipeline. This assumes the remaining features and the target relationship remain applicable a week later. Log the distribution and range of forecast diuresis and compare it with the infection-training diuresis range. Tree-based infection models generally cannot extrapolate their learned diuresis response beyond observed values; large range shifts require explicit discussion in the solution summary.

There are no observed 27 March `Infect_Prob` labels in the supplied files, so the second output has no direct accuracy estimate. Report the 20 March model error and diuresis backtest error separately; do not combine them into a claimed 27 March infection accuracy.

## 6. Reproducibility and artifacts

Use fixed seeds, recorded dependency versions, and configurable input/output paths. Keep validation metrics, data-quality findings, selected features, hyperparameters, and prediction range checks in a run report. Generate:

- `infect_prob_2020-03-20.csv`
- `infect_prob_2020-03-27.csv`
- A human-readable solution summary for the requested solution sheet.

Each CSV has only `people_ID,infect_prob`, in test order. Reopen the files after writing and verify schema, row count, IDs, finite values, and bounds.
