# Tasks: implementation plan

## Phase 1: Data contract

- [x] Create configurable paths for the four supplied files and output directory, and document package requirements.
- [x] Implement workbook loading for the named sheets and validate required columns, dates, unique IDs, and training-sheet joins.
- [x] Produce a compact data-quality report: missing values, types, category levels, target range, and baseline diuresis agreement.
- [x] Define the predictive feature list, excluding ID and name; document treatment of missing `comorbidity` and other missing values.

**Done when:** all supplied rows load without changing source files, joins are one-to-one, and exceptions fail with a clear message.

## Phase 2: 20 March infection model

- [x] Create a fixed person-level train/validation split and a mean-target reference prediction.
- [x] Build an Elastic Net preprocessing and regression pipeline.
- [x] Build a self-contained boosted-tree regression pipeline using the same split.
- [ ] Add the planned CatBoost pipeline when the package becomes available; installation from both configured and public indexes failed in this environment.
- [x] Tune within the training partition and compare held-out MAE, RMSE, residuals, and group-level error.
- [x] Test the effect of including diuresis and `Designation`; select and save the model with its fitted preprocessing.

**Done when:** the chosen model beats or has a documented reason to retain parity with the baseline, and every metric is measured on untouched validation people.

## Phase 3: Diuresis forecasting

- [x] Reshape `Diuresis_TS` into adjacent-day training examples.
- [x] Build a pooled forecast model that can start from one 20 March value.
- [x] Implement recursive prediction through 27 March without observed later test values.
- [x] Backtest on held-out people from 20 to 26 March; record MAE, RMSE, errors by starting-value band, and invalid outputs.
- [x] Compare with a simpler direct baseline-to-horizon model and document why the recursive model is used for the seventh day.

**Done when:** the same inference code forecasts from a single baseline value, and the six-day backtest uses only inputs available to test people.

## Phase 4: Submission and review

- [x] Predict 20 March `infect_prob` for every test ID.
- [x] Forecast 27 March diuresis, replace that feature only, and predict 27 March `infect_prob`.
- [x] Count forecast diuresis values outside the infection-model training range and inspect both probability distributions.
- [x] Write and reopen the two CSVs; verify exact headers, test ID coverage/order, no duplicates or blanks, and finite 0-100 predictions.
- [x] Write the solution summary with methods, validation results, carry-forward assumption, range-shift findings, and the lack of 27 March infection labels.

**Done when:** both competition files and the solution summary are ready for submission, and the validation report makes no unsupported claim about 27 March infection accuracy.
