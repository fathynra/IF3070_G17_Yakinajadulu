import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.algorithm.linear_regression import LinearRegressionGD
from src.algorithm.run_linear_regression import _sklearn_model, _validate_submission, predict_saved_model
from src.algorithm.utils import data_cleaning_bola, fit_bola_transformation, save_model, transform_bola_features


class LinearRegressionTest(unittest.TestCase):
    def test_known_coefficients_and_matching_sklearn_objectives(self):
        X = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        y = 7 + 3 * X[:, 0] - 0.25 * X[:, 1]
        for penalty, alpha, expected in (
            (None, 0.0, [3, -0.25]),
            ("l2", 0.5, [2, -1 / 6]),
            ("l1", 0.5, [2.5, 0]),
        ):
            with self.subTest(penalty=penalty):
                model = LinearRegressionGD(penalty, alpha).fit(X, y)
                self.assertTrue(model.converged_)
                self.assertEqual(model.intercept_, 7)
                np.testing.assert_allclose(model.coef_, expected, atol=1e-8)
                expected_loss = np.mean((model.predict(X) - y) ** 2) / 2
                if penalty == "l2":
                    expected_loss += alpha * np.sum(model.coef_**2) / 2
                if penalty == "l1":
                    expected_loss += alpha * np.sum(np.abs(model.coef_))
                self.assertAlmostEqual(model.loss_history_[-1], expected_loss)
                self.assertTrue(np.all(np.diff(model.loss_history_) <= 1e-12))
                reference = _sklearn_model(penalty, alpha, len(X)).fit(X, y)
                np.testing.assert_allclose(model.predict(X), reference.predict(X), atol=1e-8)

    def test_intercept_updates_with_uncentered_feature(self):
        X = np.arange(1.0, 6.0).reshape(-1, 1)
        model = LinearRegressionGD(learning_rate=0.05, tol=1e-10).fit(X, 3 * X[:, 0] + 7)
        self.assertTrue(model.converged_)
        np.testing.assert_allclose(model.predict([[0], [6]]), [7, 25], atol=1e-8)

    def test_saved_pipeline_handles_unknown_category_and_train_scale(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "players.csv"
            path.write_text(
                "id,akselerasi,posisi_utama,kaki_dominan,tipe_badan\n"
                "001,1,ST,Left,Lean\n002,3,GK,Right,Normal\n003,?,ST,Left,Lean\n"
                "004,100,New,Right,Normal\n", encoding="utf-8",
            )
            original = path.read_bytes()
            clean = data_cleaning_bola(path, write=False)
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(path.with_name("players_clean.csv").exists())
            train, evaluation = clean.iloc[:3], clean.iloc[3:]
            state = fit_bola_transformation(train)
            X = transform_bola_features(train, state)
            test = transform_bola_features(evaluation, state)
            pd.testing.assert_index_equal(X.columns, test.columns)
            self.assertEqual(test.filter(like="posisi_utama_").sum(axis=1).item(), 0)
            self.assertEqual(X["akselerasi"].iloc[2], 0)
            self.assertAlmostEqual(test["akselerasi"].item(), 98 / np.sqrt(2 / 3))

            model = LinearRegressionGD().fit(X, [10, 12, 11])
            bundle = Path(directory) / "rating.pkl"
            save_model({"model": model, "transformation": state, "feature_columns": tuple(X.columns)}, bundle)
            restored = predict_saved_model(bundle, path)
            self.assertEqual(restored["id"].tolist(), ["001", "002", "003", "004"])
            expected = model.predict(transform_bola_features(clean, state))
            np.testing.assert_array_equal(restored["target"], expected)

    def test_submission_rejects_wrong_order_and_infinite_values(self):
        sample = pd.DataFrame({"id": ["001", "002"], "target": [0.0, 0.0]})
        _validate_submission(sample, sample, sample["id"])
        with self.assertRaisesRegex(ValueError, "urutan ID"):
            _validate_submission(sample.iloc[::-1].reset_index(drop=True), sample, sample["id"])
        with self.assertRaisesRegex(ValueError, "hingga"):
            _validate_submission(sample.assign(target=[1, np.inf]), sample, sample["id"])


if __name__ == "__main__":
    unittest.main()
