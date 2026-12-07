"""Verification tests for the Flipr Hackathon 4.0 solution pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import solution


class SolutionTests(unittest.TestCase):
    def _synthetic_frames(self, n: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(42)
        frame = pd.DataFrame(
            {
                "people_ID": np.arange(1, n + 1),
                "Name": [f"Person {i}" for i in range(n)],
                "Region": rng.choice(["Bengaluru", "Chennai", "Delhi"], size=n),
                "Gender": rng.choice(["Female", "Male"], size=n),
                "Designation": rng.choice(["Mr", "Mrs"], size=n),
                "comorbidity": rng.choice(["Diabetes", "Hypertension", None], size=n),
                "Age": rng.integers(18, 80, size=n),
                "Diuresis": rng.uniform(120, 440, size=n),
                "Platelets": rng.choice([80.0, 120.0, np.nan], size=n),
                "Infect_Prob": rng.uniform(30.0, 90.0, size=n),
            }
        )
        valid = frame.iloc[80:].copy()
        fit = frame.iloc[:80].copy()
        return fit, valid

    def test_preprocessors_use_training_only(self) -> None:
        fit, valid = self._synthetic_frames()
        valid.loc[valid.index[0], "Region"] = "UnseenCity"
        valid.loc[valid.index[0], "Platelets"] = 9999.0
        features = solution.infection_features(fit)

        enc = solution.FeatureEncoder.fit(fit, features)
        self.assertEqual(enc.medians["Platelets"], float(fit["Platelets"].median()))
        self.assertNotIn("UnseenCity", enc.categories["Region"])
        transformed = enc.transform(valid)
        self.assertEqual(transformed.shape[0], len(valid))
        self.assertTrue(np.isfinite(transformed).all())

        cb_enc = solution.CatBoostPreprocessor.fit(fit, features)
        cb_valid = cb_enc.transform(valid)
        self.assertTrue((cb_valid["comorbidity"].isin(["Diabetes", "Hypertension", "<missing>"])).all())
        self.assertEqual(list(cb_valid.columns), features)

    def test_model_bundle_roundtrip_all_candidates(self) -> None:
        fit, valid = self._synthetic_frames()
        features = solution.infection_features(fit)
        forecast_coef = np.array([15.0, 1.2, 0.4, 0.0, -0.1])

        candidates: list[tuple[str, dict, object]] = [
            ("elastic_net", {"alpha": 0.15, "l1_ratio": 0.2}, solution.ElasticNet(alpha=0.15, l1_ratio=0.2)),
            ("boosted_trees", {"rounds": 10, "learning_rate": 0.1, "depth": 2}, solution.BoostedTrees(rounds=10, learning_rate=0.1, depth=2)),
        ]
        if solution.CatBoostRegressor is not None:
            candidates.append(
                (
                    "catboost",
                    {"iterations": 20, "learning_rate": 0.1, "depth": 3, "l2_leaf_reg": 3.0},
                    solution.CatBoostCandidate(iterations=20, learning_rate=0.1, depth=3, l2_leaf_reg=3.0),
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            for name, config, model in candidates:
                encoder, trained, _, expected_pred = solution.train_candidate(model, fit, valid, features)
                bundle_path = Path(tmp) / f"{name}.json"
                solution._save_model_bundle(bundle_path, name, config, encoder, trained, forecast_coef)
                loaded_enc, loaded_model, loaded_coef = solution.load_model_bundle(bundle_path)
                actual_pred = np.clip(loaded_model.predict(loaded_enc.transform(valid)), 0, 100)
                np.testing.assert_allclose(actual_pred, expected_pred, atol=1e-6)
                np.testing.assert_allclose(loaded_coef, forecast_coef)

    def test_forecast_trajectory_and_recursive_consistency(self) -> None:
        dates = pd.date_range("2020-03-20", "2020-03-26", freq="D")
        base = np.array([150.0, 250.0, 350.0])
        panel_data = {"people_ID": [1, 2, 3]}
        for i, dt in enumerate(dates):
            panel_data[dt] = base * (1.2**i) + 10.0 * i
        panel = pd.DataFrame(panel_data)
        coef = solution.forecast_fit(panel, np.array([0, 1, 2]))
        traj = solution.forecast_trajectory(base, coef, 7)
        self.assertEqual(len(traj), 7)
        np.testing.assert_allclose(traj[-1], solution.forecast_recursive(base, coef, 7))

    def test_output_csv_validation(self) -> None:
        ids = pd.Series([10, 20, 30])
        with tempfile.TemporaryDirectory() as tmp:
            valid_path = Path(tmp) / "valid.csv"
            solution.output_csv(valid_path, ids, np.array([0.0, 50.5, 100.0]))
            bad_path = Path(tmp) / "bad.csv"
            with self.assertRaises(AssertionError):
                solution.output_csv(bad_path, ids, np.array([-1.0, 50.0, 101.0]))

    def test_workspace_data_contract_and_generated_outputs(self) -> None:
        root = Path(".")
        if not (root / "Train_dataset.xlsx").is_file():
            self.skipTest("Workbook fixtures not present in working directory")
        train, panel, test, quality = solution.load_data(root)
        self.assertEqual(len(train), 10714)
        self.assertEqual(len(panel), 10714)
        self.assertEqual(len(test), 14498)
        self.assertEqual(quality["training_diuresis_baseline_mismatches"], 0)
        self.assertIn("column_types", quality)
        self.assertIn("category_levels", quality)

        outputs = root / "outputs"
        if (outputs / "run_report.json").is_file() and (outputs / "model.json").is_file():
            report = json.loads((outputs / "run_report.json").read_text(encoding="utf-8"))
            self.assertIn("catboost", report["infection_validation_percentage_points"])
            self.assertIn("infection_validation_residuals_percentage_points", report)
            self.assertIn("prediction_20_distribution", report)
            self.assertIn("prediction_27_distribution", report)
            enc, model, coef = solution.load_model_bundle(outputs / "model.json")
            self.assertEqual(len(coef), 5)
            pred_20 = np.clip(model.predict(enc.transform(test.head(5))), 0, 100)
            csv_20 = pd.read_csv(outputs / "infect_prob_2020-03-20.csv").head(5)
            np.testing.assert_allclose(pred_20, csv_20["infect_prob"].to_numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
