# Requirements: COVID-19 infection probability prediction

## 1. Purpose and scope

Build a reproducible solution for the two parts of the Flipr Hackathon 4.0 machine learning problem:

1. Estimate `infect_prob` for each test `people_ID` on 20 March 2020.
2. Forecast each test person's diuresis for 27 March 2020, then use that forecast to estimate `infect_prob` for the same date.

The outputs are competition predictions, not a clinical diagnosis or a validated medical risk score. The supplied `Infect_Prob` is a continuous percentage; the task is regression, not binary classification.

## 2. Supplied inputs

| Source | Required contents | Observed size |
| --- | --- | ---: |
| `Train_dataset.xlsx` / `Train_dataset` | Person-level features on 20 March and `Infect_Prob` | 10,714 rows |
| `Train_dataset.xlsx` / `Diuresis_TS` | `people_ID` and daily diuresis from 20 through 26 March | 10,714 rows |
| `Test_dataset.xlsx` / `Test_dataset` | Person-level features on 20 March, without the target | 14,498 rows |
| `Variable_Description.xlsx` / `Var_Desc` | Feature definitions and units | 28 rows |

Input paths shall be configurable; the implementation shall not modify the supplied workbooks. `people_ID` is the join key. The test workbook has only the 20 March diuresis value, so forecasting must work from that single value and other available 20 March features.

## 3. Functional requirements

### R1. Load and validate data

- Read the named sheets and validate required columns, date columns, unique `people_ID` values, and expected joins.
- Confirm that each training time-series row matches one person in the training feature sheet.
- Report missing values and unexpected types. In the supplied training feature sheet, `Diuresis` has missing values while the training time-series sheet has complete 20 March values; use the latter as the authoritative training baseline after checking agreement where both exist.
- Treat missing `comorbidity` as its own category unless evidence shows it means no comorbidity. Preserve missingness indicators for numeric features where useful.
- Exclude `people_ID` and `Name` from predictive features. Treat `Designation` cautiously because it may duplicate gender or social attributes; compare performance with and without it.

### R2. Predict 20 March infection probability

- Train at least two person-level regression candidates: an Elastic Net baseline and a gradient boosted tree regressor suited to mixed tabular data, such as CatBoost.
- Use only information available by 20 March for this target. The 21–26 March diuresis values must not enter the 20 March infection model.
- Produce one numeric prediction per test `people_ID`, expressed on the same 0–100 scale as `Infect_Prob`.
- Apply a documented 0–100 bound to final predictions if the model can produce values outside that interval.

### R3. Forecast 27 March diuresis

- Train a pooled day-to-day forecasting model using the training time-series panel, shared across people rather than one independent model per person.
- At inference, start with each test person's 20 March diuresis and recursively forecast 21–27 March. Do not require unprovided test-day observations.
- Track intermediate forecasts for internal review and report invalid, missing, or implausible forecast values.

### R4. Predict 27 March infection probability

- Replace the 20 March diuresis input with the forecast 27 March diuresis while keeping other person-level inputs at their available 20 March values. State this carry-forward assumption in the results summary.
- Apply the selected infection model to every test person and output a numeric 0–100 prediction.
- Identify how many forecast diuresis values fall outside the diuresis range used to train the infection model. The 27 March infection estimate is an extrapolation and cannot be directly validated from the supplied labels.

### R5. Produce competition files and documentation

- Write two separate CSV files, one for 20 March and one for 27 March.
- Each file shall have exactly `people_ID,infect_prob`, one row for every test person, and no missing or duplicate IDs.
- Preserve test `people_ID` order and full numeric precision in the saved files.
- Provide a solution summary describing preprocessing, candidate models, validation, selected models, assumptions, and limitations. The PDF also requests a solution sheet with the results.

## 4. Validation and acceptance criteria

- Hold out complete people for all model comparisons; use a fixed random seed and record the split. All time-series observations from one person must remain in the same split.
- Compare infection models on the same held-out 20 March records using MAE and RMSE in percentage points. Report a simple mean-target baseline as context.
- Validate the forecasting process using only held-out people's 20 March diuresis to predict their observed 26 March diuresis. Report MAE and RMSE in mL/day, plus error by initial diuresis band. Do not give the validation process later observed values that test people lack.
- Inspect prediction distributions and residuals for extreme values and systematic error across available groups. Record any material differences without claiming clinical fairness or validity.
- Verify final CSV schemas, row counts, ID sets and order, finite probabilities within 0–100, and successful reopening of both files.
- A successful 26 March diuresis backtest does not establish 27 March infection accuracy; the solution summary must state that limitation.

## 5. Out of scope

- Estimating actual infection status, calibrating against observed infections, or making medical decisions. The supplied data has no binary infection outcomes.
- Updating non-diuresis features to their unobserved 27 March values.
- Using outbreak statistics in the PDF as person-level training observations.

## 6. Source documents

- `Hackathon_4.0_ML_Guidelines.pdf`
- `Variable_Description.xlsx`
- `Train_dataset.xlsx`
- `Test_dataset.xlsx`
