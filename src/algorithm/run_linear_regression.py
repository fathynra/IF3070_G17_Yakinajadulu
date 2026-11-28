"""Jalankan eksperimen rating pemain dari root dengan python -m src.algorithm.run_linear_regression."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .linear_regression import LinearRegressionGD
from .utils import (
    data_cleaning_bola,
    feature_selection_bola,
    fit_bola_transformation,
    load_model,
    save_model,
    transform_bola_features,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "src" / "dataset" / "prediksi_bola"
OUTPUT_DIR = ROOT / "output" / "linear_regression"
SEED = 42
VALIDATION_FRACTION = 0.2
MAX_ITER = 250000
ALPHAS = {
    None: (0.0,),
    "l2": (0.0001, 0.001, 0.01, 0.1, 1.0),
    "l1": (0.0001, 0.001, 0.01, 0.05, 0.1),
}
LABELS = {None: "Tanpa regularisasi", "l2": "L2", "l1": "L1"}


def _audit_csv(path):
    data = pd.read_csv(path, dtype={"id": "string"}, na_values=["?"])
    missing = data.isna().sum()
    audit = {
        "rows": len(data),
        "columns": {str(k): str(v) for k, v in data.dtypes.items()},
        "missing": {str(k): int(v) for k, v in missing[missing > 0].items()},
        "duplicate_rows": int(data.duplicated().sum()),
        "duplicate_ids": int(data["id"].duplicated().sum()),
        "duplicate_rows_without_id": int(data.drop(columns="id").duplicated().sum()),
    }
    if "target" in data:
        audit["target_summary"] = data["target"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).to_dict()
        audit["target_counts"] = {str(k): int(v) for k, v in data["target"].value_counts().sort_index().items()}
    return audit


def _fit_preprocessing(train):
    state = fit_bola_transformation(train)
    features = transform_bola_features(train, state)
    # Gunakan seleksi bawaan untuk membuang konstanta saja. Simpan urutan kolomnya.
    (selected,) = feature_selection_bola(features, train["target"], top_k=None)
    return selected.to_numpy(dtype=float), state, tuple(selected.columns)


def _matrix(frame, state, columns):
    features = transform_bola_features(frame, state)
    return features.loc[:, list(columns)].to_numpy(dtype=float)


def predict_saved_model(bundle_path, csv_path):
    """Pulihkan model dan preprocessing dari bundle lokal tepercaya; prediksi CSV mentah."""
    bundle = load_model(bundle_path)
    players = data_cleaning_bola(csv_path, write=False)
    X = _matrix(players, bundle["transformation"], bundle["feature_columns"])
    return pd.DataFrame({"id": players["id"], "target": bundle["model"].predict(X)})


def _score(y, predictions):
    return {
        "mae": mean_absolute_error(y, predictions),
        "rmse": np.sqrt(mean_squared_error(y, predictions)),
        "r2": r2_score(y, predictions),
    }


def _sklearn_model(penalty, alpha, n_train):
    # Dokumentasi fungsi objektif: https://scikit-learn.org/stable/modules/linear_model.html
    if penalty == "l2":
        return Ridge(alpha=n_train * alpha, solver="svd")
    if penalty == "l1":
        return Lasso(alpha=alpha, tol=1e-9, max_iter=50000, precompute=True)
    return LinearRegression()


def _evaluate(X_train, y_train, X_valid, y_valid):
    metrics, tuning = [], []
    winners = {}
    for penalty, alphas in ALPHAS.items():
        candidates = []
        for alpha in alphas:
            started = perf_counter()
            model = LinearRegressionGD(penalty=penalty, alpha=alpha, max_iter=MAX_ITER).fit(X_train, y_train)
            fit_seconds = perf_counter() - started
            predictions = model.predict(X_valid)
            row = {
                "model": f"From scratch {LABELS[penalty]}",
                "alpha_objective": alpha,
                **_score(y_valid, predictions),
                "fit_seconds": fit_seconds,
                "n_iter": model.n_iter_,
                "converged": model.converged_,
                "learning_rate": model.learning_rate_,
            }
            tuning.append(row)
            candidates.append((row, model, predictions))

        row, model, predictions = min(candidates, key=lambda item: item[0]["mae"])
        winners[penalty] = (row, model, predictions)
        metrics.append({**row, "sklearn_alpha": None})

        comparison = _sklearn_model(penalty, model.alpha, len(X_train))
        started = perf_counter()
        comparison.fit(X_train, y_train)
        fit_seconds = perf_counter() - started
        metrics.append({
            "model": f"scikit-learn {type(comparison).__name__}",
            "alpha_objective": model.alpha,
            **_score(y_valid, comparison.predict(X_valid)),
            "fit_seconds": fit_seconds,
            "n_iter": getattr(comparison, "n_iter_", None),
            "converged": None,
            "learning_rate": None,
            "sklearn_alpha": getattr(comparison, "alpha", None),
        })
    return pd.DataFrame(metrics), pd.DataFrame(tuning), winners


def _save_plots(output, actual, predicted, label, winners):
    residual = actual - predicted
    limits = (min(actual.min(), predicted.min()) - 1, max(actual.max(), predicted.max()) + 1)
    for filename, x, y, xlabel, ylabel, title in (
        ("actual_vs_predicted.png", actual, predicted, "Rating aktual", "Rating prediksi", "Aktual vs prediksi"),
        ("residuals.png", predicted, residual, "Rating prediksi", "Residual (aktual − prediksi)", "Residual validasi"),
    ):
        figure = Figure(figsize=(7.2, 5), layout="constrained")
        ax = figure.subplots()
        ax.scatter(x, y, s=12, alpha=0.24, color="#125c8b", edgecolors="none")
        if filename == "actual_vs_predicted.png":
            ax.plot(limits, limits, "--", color="#7e341e", linewidth=1.3)
            ax.set(xlim=limits, ylim=limits, aspect="equal")
        else:
            ax.axhline(0, linestyle="--", color="#7e341e", linewidth=1.3)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=f"{title}\n{label}")
        ax.grid(alpha=0.2)
        figure.savefig(output / filename, dpi=150)

    figure = Figure(figsize=(7.2, 4.4), layout="constrained")
    ax = figure.subplots()
    for penalty, (_, model, _) in winners.items():
        steps = np.unique(np.r_[0, np.geomspace(1, model.n_iter_, 250).astype(int), model.n_iter_])
        ax.plot(steps, model.loss_history_[steps], label=f"{LABELS[penalty]} (α={model.alpha:g})")
    ax.set(xscale="symlog", xlabel="Iterasi batch", ylabel="Loss objektif", title="Konvergensi pada data latihan")
    ax.legend()
    ax.grid(alpha=0.2)
    figure.savefig(output / "convergence.png", dpi=150)


def _validate_submission(submission, sample, test_ids):
    if list(sample.columns) != ["id", "target"] or list(submission.columns) != list(sample.columns):
        raise ValueError("Kolom submission harus mengikuti urutan id,target.")
    if len(submission) != len(sample) or not submission["id"].equals(sample["id"]):
        raise ValueError("Jumlah baris atau urutan ID berbeda dari sample_submission.csv.")
    if submission["id"].isna().any() or submission["id"].duplicated().any():
        raise ValueError("ID submission kosong atau berulang.")
    if len(test_ids) != len(sample) or set(submission["id"]) != set(test_ids):
        raise ValueError("ID submission tidak cocok dengan test.csv.")
    if not pd.api.types.is_numeric_dtype(submission["target"]) or not np.isfinite(submission["target"]).all():
        raise ValueError("Prediksi submission harus numerik dan hingga.")


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(output_dir=OUTPUT_DIR):
    """Evaluasi enam model, fit ulang pemenang from scratch, dan verifikasi submission."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_path, test_path = DATA_DIR / "train.csv", DATA_DIR / "test.csv"
    labeled = data_cleaning_bola(train_path, write=False)
    validation = labeled.sample(frac=VALIDATION_FRACTION, random_state=SEED)
    training = labeled.drop(index=validation.index)
    X_train, state, columns = _fit_preprocessing(training)
    X_valid = _matrix(validation, state, columns)
    y_train = training["target"].to_numpy(dtype=float)
    y_valid = validation["target"].to_numpy(dtype=float)

    metrics, tuning, winners = _evaluate(X_train, y_train, X_valid, y_valid)
    selected, validation_model, predicted = min(winners.values(), key=lambda item: item[0]["mae"])
    metrics.to_csv(output / "metrics.csv", index=False)
    tuning.to_csv(output / "tuning.csv", index=False)
    _save_plots(output, y_valid, predicted, selected["model"], winners)

    X_full, final_state, final_columns = _fit_preprocessing(labeled)
    y_full = labeled["target"].to_numpy(dtype=float)
    model = LinearRegressionGD(
        penalty=validation_model.penalty, alpha=validation_model.alpha, max_iter=MAX_ITER
    ).fit(X_full, y_full)
    test = data_cleaning_bola(test_path, write=False)
    if set(test["id"]) & set(labeled["id"]):
        raise ValueError("ID train dan test Kaggle beririsan.")
    expected = model.predict(_matrix(test, final_state, final_columns))
    bundle_path = output / "player_rating_model.pkl"
    save_model({"model": model, "transformation": final_state, "feature_columns": final_columns}, bundle_path)
    restored = predict_saved_model(bundle_path, test_path)
    pd.testing.assert_series_equal(restored["id"], test["id"])
    np.testing.assert_array_equal(restored["target"].to_numpy(), expected)

    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"id": "string"})
    submission = restored.set_index("id").reindex(sample["id"]).reset_index()
    _validate_submission(submission, sample, test["id"])
    submission_path = output / "submission_linear_regression.csv"
    submission.to_csv(submission_path, index=False, float_format="%.17g", lineterminator="\n")
    saved = pd.read_csv(submission_path, dtype={"id": "string"})
    _validate_submission(saved, sample, test["id"])
    np.testing.assert_allclose(saved["target"], submission["target"], rtol=1e-15, atol=0)

    _write_json(output / "data_audit.json", {path.name: _audit_csv(path) for path in (train_path, test_path)})
    residuals = y_valid - predicted
    _write_json(output / "run_summary.json", {
        "versions": {"python": sys.version.split()[0], **{
            package: version(package) for package in ("numpy", "pandas", "matplotlib", "scikit-learn")
        }},
        "seed": SEED,
        "training_rows": len(training),
        "validation_rows": len(validation),
        "full_training_rows": len(labeled),
        "validation_features": len(columns),
        "final_features": len(final_columns),
        "selection_metric": "mae",
        "selected": selected,
        "nonzero_weights": int(np.count_nonzero(validation_model.coef_)),
        "validation_target_mean_baseline": _score(y_valid, np.full(len(y_valid), y_train.mean())),
        "residual_mean": float(residuals.mean()),
        "residual_quantiles_05_50_95": np.quantile(residuals, [0.05, 0.5, 0.95]).tolist(),
        "mae_by_actual_rating": {
            label: {"rows": int(mask.sum()), "mae": float(np.abs(residuals[mask]).mean()),
                    "mean_residual": float(residuals[mask].mean())}
            for label, mask in (("<55", y_valid < 55), ("55–74", (y_valid >= 55) & (y_valid < 75)),
                                ("75+", y_valid >= 75)) if mask.any()
        },
        "final_model": {"n_iter": model.n_iter_, "converged": model.converged_, "learning_rate": model.learning_rate_},
        "submission_rows": len(saved),
        "test_order_matches_sample": test["id"].equals(sample["id"]),
        "prediction_min": float(saved["target"].min()),
        "prediction_max": float(saved["target"].max()),
    })
    print(metrics[["model", "mae", "rmse", "r2", "fit_seconds"]].to_string(index=False, float_format="%.6f"))
    print(f"\nTerpilih: {selected['model']}, alpha={selected['alpha_objective']:g} (MAE validasi).")
    print(f"Save/load dan format submission lulus: {submission_path} ({len(saved):,} baris).")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    run(parser.parse_args().output_dir)
