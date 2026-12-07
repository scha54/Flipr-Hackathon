"""Self-contained solution for the Flipr Hackathon 4.0 ML task.

Run with the project Python environment (numpy, pandas, openpyxl, catboost):
    python solution.py --input-dir . --output-dir outputs

Includes Elastic Net, CatBoost (when installed), and an in-project shallow
histogram boosted-tree fallback/candidate.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from catboost import CatBoostRegressor
except ImportError:  # pragma: no cover - optional fallback when CatBoost is absent
    CatBoostRegressor = None


SEED = 20200320
EXCLUDE = {"people_ID", "Name", "Infect_Prob"}
EXPECTED_TRAIN = {"people_ID", "Diuresis", "Infect_Prob"}
EXPECTED_TEST = {"people_ID", "Diuresis"}
EXPECTED_DATES = pd.date_range("2020-03-20", "2020-03-26", freq="D")


def metrics(actual: np.ndarray, prediction: np.ndarray) -> dict:
    """Compute MAE and RMSE in target units."""
    error = np.asarray(prediction) - np.asarray(actual)
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error**2)))}


def distribution_summary(values: np.ndarray) -> dict:
    """Summarize a 1-D numeric array with central tendency, spread, and quantiles."""
    arr = np.asarray(values, dtype=float)
    q05, q25, q50, q75, q95 = np.quantile(arr, [0.05, 0.25, 0.50, 0.75, 0.95])
    return {
        "min": float(arr.min()),
        "p05": float(q05),
        "p25": float(q25),
        "p50": float(q50),
        "p75": float(q75),
        "p95": float(q95),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }


def residual_summary(actual: np.ndarray, prediction: np.ndarray) -> dict:
    """Summarize held-out prediction residuals (prediction - actual)."""
    residuals = np.asarray(prediction, dtype=float) - np.asarray(actual, dtype=float)
    abs_err = np.abs(residuals)
    return {
        **distribution_summary(residuals),
        "abs_gt_15_count": int((abs_err > 15.0).sum()),
        "abs_gt_25_count": int((abs_err > 25.0).sum()),
    }


def split_indices(n: int, valid_fraction: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split n row indices into train and validation indices."""
    ids = np.random.default_rng(SEED).permutation(n)
    n_valid = int(round(n * valid_fraction))
    return ids[n_valid:], ids[:n_valid]


def load_data(input_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load and validate the supplied Excel workbooks and produce a data-quality report."""
    train_file = input_dir / "Train_dataset.xlsx"
    test_file = input_dir / "Test_dataset.xlsx"
    desc_file = input_dir / "Variable_Description.xlsx"
    for path in (train_file, test_file, desc_file, input_dir / "Hackathon_4.0_ML_Guidelines.pdf"):
        if not path.is_file():
            raise FileNotFoundError(path)
    raw_train = pd.read_excel(train_file, sheet_name="Train_dataset")
    panel = pd.read_excel(train_file, sheet_name="Diuresis_TS")
    test = pd.read_excel(test_file, sheet_name="Test_dataset")
    descriptions = pd.read_excel(desc_file, sheet_name="Var_Desc")
    if not EXPECTED_TRAIN.issubset(raw_train.columns) or not EXPECTED_TEST.issubset(test.columns):
        raise ValueError("Required person-level columns are missing")
    if not {"Variables", "Description"}.issubset(descriptions.columns):
        raise ValueError("Variable description sheet has unexpected columns")
    if list(panel.columns[1:]) != list(EXPECTED_DATES):
        raise ValueError("Diuresis time-series dates are not 20-26 March 2020")
    for label, frame in (("training", raw_train), ("test", test), ("time series", panel)):
        if frame["people_ID"].isna().any() or frame["people_ID"].duplicated().any():
            raise ValueError(f"{label} IDs are missing or duplicated")
    if set(raw_train.people_ID) != set(panel.people_ID):
        raise ValueError("Training and time-series IDs differ")
    if set(test.people_ID) & set(raw_train.people_ID):
        raise ValueError("Test and training IDs overlap")
    if set(raw_train.columns) - {"Infect_Prob"} != set(test.columns):
        raise ValueError("Training and test feature columns differ")
    if panel.iloc[:, 1:].isna().any().any():
        raise ValueError("Time-series diuresis has missing values")
    train = raw_train.merge(
        panel.iloc[:, :2].rename(columns={panel.columns[1]: "diuresis_ts_20"}),
        on="people_ID",
        validate="one_to_one",
        sort=False,
    )
    known = train.Diuresis.notna()
    mismatch = int((~np.isclose(train.loc[known, "Diuresis"], train.loc[known, "diuresis_ts_20"])).sum())
    if mismatch:
        raise ValueError(f"Training baseline diuresis mismatch: {mismatch} people")
    filled = int(train.Diuresis.isna().sum())
    train["Diuresis"] = train["diuresis_ts_20"]
    train = train.drop(columns="diuresis_ts_20")
    if train.Infect_Prob.isna().any() or not train.Infect_Prob.between(0, 100).all():
        raise ValueError("Training target is missing or outside 0-100")
    if test.Diuresis.isna().any() or not np.isfinite(test.Diuresis).all():
        raise ValueError("Test baseline diuresis is missing or invalid")
    panel = panel.set_index("people_ID").loc[train.people_ID].reset_index()

    category_levels = {
        col: {
            str(level): int(count)
            for level, count in train[col].fillna("<missing>").astype(str).value_counts().sort_index().items()
        }
        for col in train.columns
        if col not in EXCLUDE and not pd.api.types.is_numeric_dtype(train[col])
    }
    quality = {
        "train_rows": len(train),
        "test_rows": len(test),
        "time_series_rows": len(panel),
        "training_diuresis_filled_from_time_series": filled,
        "training_diuresis_baseline_mismatches": mismatch,
        "training_missing_by_column_before_diuresis_fill": {k: int(v) for k, v in raw_train.isna().sum().items()},
        "test_missing_by_column": {k: int(v) for k, v in test.isna().sum().items()},
        "column_types": {col: str(dtype) for col, dtype in train.dtypes.items()},
        "category_levels": category_levels,
        "target_range": [float(train.Infect_Prob.min()), float(train.Infect_Prob.max())],
        "train_baseline_diuresis_range": [float(train.Diuresis.min()), float(train.Diuresis.max())],
        "feature_definitions_rows": len(descriptions),
    }
    return train, panel, test, quality


@dataclass
class FeatureEncoder:
    """Numeric median imputation, missing flags, one-hot encoding, and z-scaling."""

    features: list[str]
    numeric: list[str]
    categorical: list[str]
    medians: dict
    categories: dict
    columns: list[str]
    means: np.ndarray
    scales: np.ndarray

    @classmethod
    def fit(cls, frame: pd.DataFrame, features: list[str]) -> "FeatureEncoder":
        numeric = [c for c in features if pd.api.types.is_numeric_dtype(frame[c])]
        categorical = [c for c in features if c not in numeric]
        medians = {c: float(pd.to_numeric(frame[c], errors="coerce").median()) for c in numeric}
        categories = {c: sorted(frame[c].fillna("<missing>").astype(str).unique().tolist()) for c in categorical}
        names = numeric + [f"{c}__missing" for c in numeric if frame[c].isna().any()]
        names += [f"{c}={v}" for c in categorical for v in categories[c]]
        proto = cls(features, numeric, categorical, medians, categories, names, np.array([]), np.array([]))
        raw = proto.raw(frame)
        means = raw.mean(axis=0)
        scales = raw.std(axis=0)
        scales[scales < 1e-8] = 1.0
        proto.means = means
        proto.scales = scales
        return proto

    def raw(self, frame: pd.DataFrame) -> np.ndarray:
        blocks = []
        for col in self.numeric:
            value = pd.to_numeric(frame[col], errors="coerce")
            blocks.append(value.fillna(self.medians[col]).to_numpy(dtype=float)[:, None])
        for col in self.numeric:
            if f"{col}__missing" in self.columns:
                blocks.append(frame[col].isna().to_numpy(dtype=float)[:, None])
        for col in self.categorical:
            value = frame[col].fillna("<missing>").astype(str).to_numpy()
            blocks.extend((value == category).astype(float)[:, None] for category in self.categories[col])
        return np.column_stack(blocks)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return (self.raw(frame) - self.means) / self.scales


@dataclass
class CatBoostPreprocessor:
    """Tabular preprocessor for CatBoost preserving numeric NaNs and explicit missing categories."""

    features: list[str]
    numeric: list[str]
    categorical: list[str]
    categories: dict

    @classmethod
    def fit(cls, frame: pd.DataFrame, features: list[str]) -> "CatBoostPreprocessor":
        numeric = [c for c in features if pd.api.types.is_numeric_dtype(frame[c])]
        categorical = [c for c in features if c not in numeric]
        categories = {c: sorted(frame[c].fillna("<missing>").astype(str).unique().tolist()) for c in categorical}
        return cls(list(features), numeric, categorical, categories)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=frame.index)
        for col in self.features:
            if col in self.numeric:
                out[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
            else:
                out[col] = frame[col].fillna("<missing>").astype(str)
        return out


class ElasticNet:
    """Coordinate-descent Elastic Net linear regression."""

    encoder_cls = FeatureEncoder

    def __init__(self, alpha: float = 0.2, l1_ratio: float = 0.2, iterations: int = 80):
        self.alpha, self.l1_ratio, self.iterations = alpha, l1_ratio, iterations

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ElasticNet":
        self.intercept = float(y.mean())
        centered = y - self.intercept
        n, p = x.shape
        self.coef = np.zeros(p)
        residual = centered.copy()
        norms = np.mean(x * x, axis=0) + self.alpha * (1 - self.l1_ratio)
        for _ in range(self.iterations):
            largest_change = 0.0
            for j in range(p):
                old = self.coef[j]
                score = float(np.dot(x[:, j], residual) / n + norms[j] * old - self.alpha * (1 - self.l1_ratio) * old)
                new = np.sign(score) * max(abs(score) - self.alpha * self.l1_ratio, 0.0) / norms[j]
                change = new - old
                if change:
                    residual -= x[:, j] * change
                    self.coef[j] = new
                    largest_change = max(largest_change, abs(change))
            if largest_change < 1e-5:
                break
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.intercept + x @ self.coef


class BoostedTrees:
    """Squared-error gradient boosting over shallow histogram regression trees."""

    encoder_cls = FeatureEncoder

    def __init__(self, rounds: int = 120, learning_rate: float = 0.07, bins: int = 24, depth: int = 2):
        self.rounds, self.learning_rate, self.bins, self.depth = rounds, learning_rate, bins, depth

    def _bin(self, x: np.ndarray) -> np.ndarray:
        result = np.empty(x.shape, dtype=np.uint8)
        for j, edges in enumerate(self.edges):
            result[:, j] = np.searchsorted(edges, x[:, j], side="right")
        return result

    def _grow(self, xb: np.ndarray, residual: np.ndarray, indices: np.ndarray, depth: int):
        if depth == 0 or len(indices) < 60:
            return ("leaf", float(residual[indices].mean()))
        best = None
        sub_residual = residual[indices]
        total = float(sub_residual.sum())
        n = len(indices)
        for j, edges in enumerate(self.edges):
            if len(edges) == 0:
                continue
            column = xb[indices, j]
            count = np.bincount(column, minlength=len(edges) + 1).cumsum()[:-1]
            sums = np.bincount(column, weights=sub_residual, minlength=len(edges) + 1).cumsum()[:-1]
            valid = (count >= 30) & (count <= n - 30)
            if not valid.any():
                continue
            gain = np.full(len(edges), -np.inf)
            gain[valid] = sums[valid] ** 2 / count[valid] + (total - sums[valid]) ** 2 / (n - count[valid]) - total**2 / n
            cut = int(np.argmax(gain))
            if best is None or gain[cut] > best[0]:
                best = (float(gain[cut]), j, cut)
        if best is None or best[0] <= 1e-9:
            return ("leaf", float(sub_residual.mean()))
        _, j, cut = best
        left_mask = xb[indices, j] <= cut
        return (
            "node",
            j,
            cut,
            self._grow(xb, residual, indices[left_mask], depth - 1),
            self._grow(xb, residual, indices[~left_mask], depth - 1),
        )

    @staticmethod
    def _predict_tree(tree, xb: np.ndarray, indices: np.ndarray, output: np.ndarray) -> None:
        if tree[0] == "leaf":
            output[indices] = tree[1]
            return
        _, j, cut, left, right = tree
        mask = xb[indices, j] <= cut
        BoostedTrees._predict_tree(left, xb, indices[mask], output)
        BoostedTrees._predict_tree(right, xb, indices[~mask], output)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "BoostedTrees":
        self.edges = []
        for j in range(x.shape[1]):
            edge = np.unique(np.quantile(x[:, j], np.linspace(0, 1, self.bins + 1)[1:-1]))
            self.edges.append(edge)
        xb = self._bin(x)
        self.intercept = float(y.mean())
        residual = y - self.intercept
        self.trees = []
        indices = np.arange(len(y))
        for _ in range(self.rounds):
            tree = self._grow(xb, residual, indices, self.depth)
            update = np.empty(len(y))
            self._predict_tree(tree, xb, indices, update)
            update *= self.learning_rate
            residual -= update
            self.trees.append(tree)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        xb = self._bin(x)
        result = np.full(len(x), self.intercept)
        indices = np.arange(len(x))
        for tree in self.trees:
            update = np.empty(len(x))
            self._predict_tree(tree, xb, indices, update)
            result += self.learning_rate * update
        return result


class CatBoostCandidate:
    """CatBoost regression candidate handling mixed numeric and categorical DataFrames."""

    encoder_cls = CatBoostPreprocessor

    def __init__(
        self,
        iterations: int = 400,
        learning_rate: float = 0.05,
        depth: int = 4,
        l2_leaf_reg: float = 5.0,
    ):
        if CatBoostRegressor is None:
            raise ImportError("catboost is not installed")
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.model = CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            loss_function="RMSE",
            random_seed=SEED,
            verbose=0,
            allow_writing_files=False,
        )

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> "CatBoostCandidate":
        cat_features = [c for c in x.columns if not pd.api.types.is_numeric_dtype(x[c])]
        self.model.fit(x, y, cat_features=cat_features)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(x), dtype=float)

    def to_json_dict(self) -> dict:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
            temp_path = Path(handle.name)
        try:
            self.model.save_model(str(temp_path), format="json")
            return json.loads(temp_path.read_text(encoding="utf-8"))
        finally:
            temp_path.unlink(missing_ok=True)

    @classmethod
    def from_json_dict(cls, config: dict, model_json: dict) -> "CatBoostCandidate":
        candidate = cls(**config)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(json.dumps(model_json))
        try:
            candidate.model.load_model(str(temp_path), format="json")
        finally:
            temp_path.unlink(missing_ok=True)
        return candidate


def infection_features(frame: pd.DataFrame, drop_diuresis: bool = False, drop_designation: bool = False) -> list[str]:
    """Return predictive feature columns after documented exclusions."""
    omitted = EXCLUDE | ({"Diuresis"} if drop_diuresis else set()) | ({"Designation"} if drop_designation else set())
    return [c for c in frame.columns if c not in omitted]


def train_candidate(
    model,
    fit: pd.DataFrame,
    valid: pd.DataFrame,
    features: list[str],
) -> tuple[FeatureEncoder | CatBoostPreprocessor, object, dict, np.ndarray]:
    """Fit a candidate's preprocessor and model on `fit` and predict on `valid`."""
    encoder = model.encoder_cls.fit(fit, features)
    model.fit(encoder.transform(fit), fit.Infect_Prob.to_numpy(dtype=float))
    prediction = np.clip(model.predict(encoder.transform(valid)), 0, 100)
    return encoder, model, metrics(valid.Infect_Prob.to_numpy(), prediction), prediction


def _forecast_step(current: np.ndarray, day: int, coef: np.ndarray) -> np.ndarray:
    return coef[0] + coef[1] * current + coef[2] * day + coef[3] * current * day + coef[4] * day**2


def forecast_fit(panel: pd.DataFrame, row_indices: np.ndarray) -> np.ndarray:
    """Fit pooled adjacent-day autoregressive diuresis regression on training rows."""
    series = panel.iloc[row_indices, 1:].to_numpy(dtype=float)
    current = series[:, :-1].reshape(-1)
    next_day = series[:, 1:].reshape(-1)
    day = np.tile(np.arange(6), len(row_indices)).astype(float)
    design = np.column_stack((np.ones(len(day)), current, day, current * day, day**2))
    return np.linalg.lstsq(design, next_day, rcond=None)[0]


def forecast_trajectory(baseline: np.ndarray, coef: np.ndarray, steps: int) -> list[np.ndarray]:
    """Recursively forecast daily diuresis for `steps` days from day-0 baseline."""
    current = np.asarray(baseline, dtype=float).copy()
    trajectory = []
    for day in range(steps):
        current = _forecast_step(current, day, coef)
        trajectory.append(current.copy())
    return trajectory


def forecast_recursive(baseline: np.ndarray, coef: np.ndarray, steps: int) -> np.ndarray:
    """Return final-step diuresis forecast after `steps` recursive transitions."""
    return forecast_trajectory(baseline, coef, steps)[-1]


def grouped_errors(frame: pd.DataFrame, actual: np.ndarray, predicted: np.ndarray, field: str) -> dict:
    """Compute subgroup MAE and RMSE for categories with at least 30 samples."""
    result = {}
    for category in sorted(frame[field].fillna("<missing>").astype(str).unique()):
        mask = frame[field].fillna("<missing>").astype(str).to_numpy() == category
        if mask.sum() >= 30:
            result[category] = {"n": int(mask.sum()), **metrics(actual[mask], predicted[mask])}
    return result


def output_csv(path: Path, ids: pd.Series, values: np.ndarray) -> None:
    """Write competition CSV and reopen it to verify schema, IDs, and 0-100 bounds."""
    pd.DataFrame({"people_ID": ids.to_numpy(), "infect_prob": values}).to_csv(path, index=False, float_format="%.10f")
    check = pd.read_csv(path)
    if list(check.columns) != ["people_ID", "infect_prob"] or len(check) != len(ids):
        raise AssertionError(f"Invalid output schema or row count: {path}")
    if not np.array_equal(check.people_ID.to_numpy(), ids.to_numpy()) or check.people_ID.duplicated().any():
        raise AssertionError(f"Invalid output IDs: {path}")
    if not np.isfinite(check.infect_prob).all() or not check.infect_prob.between(0, 100).all():
        raise AssertionError(f"Invalid output probabilities: {path}")


def _serialize_encoder(encoder: FeatureEncoder | CatBoostPreprocessor) -> dict:
    if isinstance(encoder, CatBoostPreprocessor):
        return {
            "type": "catboost",
            "features": encoder.features,
            "numeric": encoder.numeric,
            "categorical": encoder.categorical,
            "categories": encoder.categories,
        }
    return {
        "type": "tabular",
        "features": encoder.features,
        "numeric": encoder.numeric,
        "categorical": encoder.categorical,
        "medians": encoder.medians,
        "categories": encoder.categories,
        "columns": encoder.columns,
        "means": encoder.means.tolist(),
        "scales": encoder.scales.tolist(),
    }


def _save_model_bundle(
    path: Path,
    selected_name: str,
    config: dict,
    encoder: FeatureEncoder | CatBoostPreprocessor,
    model: object,
    forecast_coef: np.ndarray,
) -> None:
    model_data: dict = {
        "model_name": selected_name,
        "config": config,
        "encoder": _serialize_encoder(encoder),
        "forecast_coefficients": forecast_coef.tolist(),
    }
    if selected_name == "elastic_net":
        model_data["infection_intercept"] = model.intercept
        model_data["infection_parameters"] = model.coef.tolist()
        model_data["boosted_tree_edges"] = None
    elif selected_name == "boosted_trees":
        model_data["infection_intercept"] = model.intercept
        model_data["infection_parameters"] = model.trees
        model_data["boosted_tree_edges"] = [edge.tolist() for edge in model.edges]
    elif selected_name == "catboost":
        model_data["catboost_model"] = model.to_json_dict()
    else:
        raise ValueError(f"Unsupported model for serialization: {selected_name}")
    path.write_text(json.dumps(model_data, indent=2), encoding="utf-8")


def load_model_bundle(path: Path) -> tuple[FeatureEncoder | CatBoostPreprocessor, object, np.ndarray]:
    """Restore the fitted preprocessor, infection model, and forecast coefficients from JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    saved = data["encoder"]
    if saved.get("type") == "catboost" or data["model_name"] == "catboost":
        encoder: FeatureEncoder | CatBoostPreprocessor = CatBoostPreprocessor(
            saved["features"], saved["numeric"], saved["categorical"], saved["categories"]
        )
    else:
        encoder = FeatureEncoder(
            saved["features"],
            saved["numeric"],
            saved["categorical"],
            saved["medians"],
            saved["categories"],
            saved["columns"],
            np.asarray(saved["means"], dtype=float),
            np.asarray(saved["scales"], dtype=float),
        )
    if data["model_name"] == "elastic_net":
        model: object = ElasticNet(**data["config"])
        model.coef = np.asarray(data["infection_parameters"], dtype=float)
        model.intercept = float(data["infection_intercept"])
    elif data["model_name"] == "boosted_trees":
        model = BoostedTrees(**data["config"])
        model.edges = [np.asarray(edge, dtype=float) for edge in data["boosted_tree_edges"]]
        model.trees = data["infection_parameters"]
        model.intercept = float(data["infection_intercept"])
    elif data["model_name"] == "catboost":
        model = CatBoostCandidate.from_json_dict(data["config"], data["catboost_model"])
    else:
        raise ValueError(f"Unknown saved model: {data['model_name']}")
    return encoder, model, np.asarray(data["forecast_coefficients"], dtype=float)


def run(input_dir: Path, output_dir: Path) -> dict:
    """Execute end-to-end validation, tuning, model selection, forecasting, and export."""
    train, panel, test, quality = load_data(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fit_ids, valid_ids = split_indices(len(train))
    fit, valid = train.iloc[fit_ids], train.iloc[valid_ids]
    features = infection_features(train)

    valid_actual = valid.Infect_Prob.to_numpy(dtype=float)
    mean_pred = np.full(len(valid), fit.Infect_Prob.mean())
    results = {"mean_target": metrics(valid_actual, mean_pred)}
    residuals = {"mean_target": residual_summary(valid_actual, mean_pred)}
    group_errors = {
        "mean_target": {c: grouped_errors(valid, valid_actual, mean_pred, c) for c in ("Gender", "Region")}
    }

    inner_fit_ids, inner_valid_ids = split_indices(len(fit), valid_fraction=0.2)
    inner_fit, inner_valid = fit.iloc[inner_fit_ids], fit.iloc[inner_valid_ids]
    grids: dict[str, list[dict]] = {
        "elastic_net": [{"alpha": a, "l1_ratio": 0.2} for a in (0.05, 0.15, 0.5)],
        "boosted_trees": [
            {"rounds": 80, "learning_rate": 0.07, "depth": 2},
            {"rounds": 120, "learning_rate": 0.07, "depth": 2},
            {"rounds": 100, "learning_rate": 0.07, "depth": 3},
        ],
    }
    constructors: dict[str, type] = {"elastic_net": ElasticNet, "boosted_trees": BoostedTrees}
    if CatBoostRegressor is not None:
        grids["catboost"] = [
            {"iterations": 300, "learning_rate": 0.05, "depth": 4, "l2_leaf_reg": 3.0},
            {"iterations": 500, "learning_rate": 0.05, "depth": 4, "l2_leaf_reg": 5.0},
            {"iterations": 400, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 5.0},
            {"iterations": 600, "learning_rate": 0.03, "depth": 6, "l2_leaf_reg": 7.0},
        ]
        constructors["catboost"] = CatBoostCandidate

    tuning = {}
    chosen_configs = {}
    for name, configs in grids.items():
        trials = []
        for config in configs:
            _, _, score, _ = train_candidate(constructors[name](**config), inner_fit, inner_valid, features)
            trials.append({"config": config, **score})
        tuning[name] = trials
        chosen_configs[name] = min(trials, key=lambda trial: (trial["rmse"], trial["mae"]))["config"]

    for name, config in chosen_configs.items():
        model = constructors[name](**config)
        _, _, score, pred = train_candidate(model, fit, valid, features)
        results[name] = score
        residuals[name] = residual_summary(valid_actual, pred)
        group_errors[name] = {c: grouped_errors(valid, valid_actual, pred, c) for c in ("Gender", "Region")}

    selected_name = min(chosen_configs, key=lambda name: (results[name]["rmse"], results[name]["mae"]))
    ablations = {}
    for label, kwargs in (("without_diuresis", {"drop_diuresis": True}), ("without_designation", {"drop_designation": True})):
        reduced_features = infection_features(train, **kwargs)
        model = constructors[selected_name](**chosen_configs[selected_name])
        _, _, ablations[label], _ = train_candidate(model, fit, valid, reduced_features)
    valid_group = group_errors[selected_name]

    panel_fit = forecast_fit(panel, fit_ids)
    actual_26 = panel.iloc[valid_ids, -1].to_numpy(dtype=float)
    initial = panel.iloc[valid_ids, 1].to_numpy(dtype=float)
    recursive_26 = forecast_recursive(initial, panel_fit, 6)
    direct_coeff = np.linalg.lstsq(
        np.column_stack((np.ones(len(fit_ids)), panel.iloc[fit_ids, 1].to_numpy(dtype=float))),
        panel.iloc[fit_ids, -1].to_numpy(dtype=float),
        rcond=None,
    )[0]
    direct_26 = direct_coeff[0] + direct_coeff[1] * initial
    forecast_scores = {
        "pooled_recursive_26": metrics(actual_26, recursive_26),
        "direct_baseline_to_26": metrics(actual_26, direct_26),
    }
    bins = pd.qcut(initial, q=4, duplicates="drop")
    forecast_bands = {
        str(band): metrics(actual_26[np.asarray(bins == band)], recursive_26[np.asarray(bins == band)])
        for band in bins.categories
    }
    backtest_invalid = int((~np.isfinite(recursive_26) | (recursive_26 <= 0)).sum())
    if backtest_invalid:
        raise ValueError(f"Backtest forecast contains {backtest_invalid} invalid diuresis values")

    # Refit selected methods on all training people after the untouched holdout evaluation.
    final_encoder = constructors[selected_name].encoder_cls.fit(train, features)
    final_model = constructors[selected_name](**chosen_configs[selected_name])
    final_model.fit(final_encoder.transform(train), train.Infect_Prob.to_numpy(dtype=float))
    final_forecast_coef = forecast_fit(panel, np.arange(len(panel)))
    future_path = forecast_trajectory(test.Diuresis.to_numpy(), final_forecast_coef, 7)
    future_diuresis = future_path[-1]
    future_invalid = int((~np.isfinite(future_diuresis) | (future_diuresis <= 0)).sum())
    if future_invalid:
        raise ValueError(f"27 March forecast contains {future_invalid} invalid diuresis values")

    future_test = test.copy()
    future_test["Diuresis"] = future_diuresis
    raw_20 = final_model.predict(final_encoder.transform(test))
    raw_27 = final_model.predict(final_encoder.transform(future_test))
    pred_20, pred_27 = np.clip(raw_20, 0, 100), np.clip(raw_27, 0, 100)
    output_csv(output_dir / "infect_prob_2020-03-20.csv", test.people_ID, pred_20)
    output_csv(output_dir / "infect_prob_2020-03-27.csv", test.people_ID, pred_27)
    _save_model_bundle(
        output_dir / "model.json",
        selected_name,
        chosen_configs[selected_name],
        final_encoder,
        final_model,
        final_forecast_coef,
    )

    train_min, train_max = quality["train_baseline_diuresis_range"]
    libraries = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
    if CatBoostRegressor is not None:
        import catboost

        libraries["catboost"] = catboost.__version__

    limitations = [
        "No observed 27 March infection labels are supplied.",
        "Only diuresis is updated for 27 March; all other inputs are carried forward.",
    ]
    if CatBoostRegressor is None:
        limitations.append("Shallow gradient boosted trees are a CatBoost fallback because CatBoost could not be installed.")

    report = {
        "data_quality": quality,
        "seed": SEED,
        "validation_people": len(valid),
        "features": features,
        "excluded_features": ["people_ID", "Name"],
        "infection_inner_tuning_percentage_points": tuning,
        "infection_validation_percentage_points": results,
        "infection_validation_residuals_percentage_points": residuals,
        "infection_validation_group_errors_percentage_points": group_errors,
        "selected_infection_model": selected_name,
        "selected_infection_config": chosen_configs[selected_name],
        "selected_model_ablations": ablations,
        "selected_model_group_errors": valid_group,
        "diuresis_validation_ml_per_day": forecast_scores,
        "diuresis_backtest_invalid_outputs": backtest_invalid,
        "diuresis_27_invalid_outputs": future_invalid,
        "recursive_forecast_error_by_baseline_band": forecast_bands,
        "forecast_model_coefficients": final_forecast_coef.tolist(),
        "forecast_27_range_ml_per_day": [float(future_diuresis.min()), float(future_diuresis.max())],
        "forecast_daily_ranges_ml_per_day": {
            str(EXPECTED_DATES[0].date() + pd.Timedelta(days=day + 1)): [float(values.min()), float(values.max())]
            for day, values in enumerate(future_path)
        },
        "forecast_27_outside_infection_training_diuresis_range": int(
            ((future_diuresis < train_min) | (future_diuresis > train_max)).sum()
        ),
        "prediction_20_range": [float(pred_20.min()), float(pred_20.max())],
        "prediction_27_range": [float(pred_27.min()), float(pred_27.max())],
        "prediction_20_distribution": distribution_summary(pred_20),
        "prediction_27_distribution": distribution_summary(pred_27),
        "prediction_diff_27_minus_20_distribution": distribution_summary(pred_27 - pred_20),
        "prediction_20_clipped": int((raw_20 != pred_20).sum()),
        "prediction_27_clipped": int((raw_27 != pred_27).sum()),
        "libraries": libraries,
        "limitations": limitations,
    }
    (output_dir / "run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    print(json.dumps(run(args.input_dir, args.output_dir), indent=2))
