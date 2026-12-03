# Bandingkan pilihan preprocessing untuk KNN.

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypedDict, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer

from knn import KNN
from phishing_knn_tuning import (
    BINARY_COLUMNS, FloatArray, IntArray, Preprocessing, clean_features,
    fit_preprocessing, transform_features,
)
from utils import load_model, save_model


Preparation = Callable[[pd.DataFrame], pd.DataFrame]
IndicatorSelection = Callable[[pd.DataFrame], tuple[str, ...]]
Metric = Literal["manhattan", "euclidean"]
RATIO_COLUMNS: tuple[str, ...] = (
    "rasio_digit_url", "rasio_digit_host", "rasio_hyperlink_internal",
    "rasio_hyperlink_eksternal", "rasio_redirect_eksternal", "rasio_error_eksternal",
)


class Recipe(TypedDict):
    name: str
    steps: tuple[Preparation, ...]
    indicators: IndicatorSelection
    indicator_weight: float
    binary_weight: float
    quantiles: int


class AuditConfiguration(TypedDict):
    recipe: str
    metric: Metric
    k: int
    distance_power: float


class AuditParameters(TypedDict):
    recipe_name: str
    indicator_columns: tuple[str, ...]
    numeric: Preprocessing
    feature_weights: FloatArray


class AuditBundle(TypedDict):
    configuration: AuditConfiguration
    preprocessing: AuditParameters
    model: KNN


class AuditFold(AuditConfiguration):
    fold: int
    roc_auc: float
    accuracy: float
    dimensions: int


def require_unit_ratios(features: pd.DataFrame) -> pd.DataFrame:
    # Tandai rasio di luar 0 sampai 1 sebagai nilai kosong.
    return features.assign(**{
        column: features[column].where(features[column].between(0, 1))
        for column in RATIO_COLUMNS
    })


def encode_statistical_categories(features: pd.DataFrame) -> pd.DataFrame:
    # Ubah kode laporan statistik jadi kolom kategori.
    values: pd.Series = features["laporan_statistik"]
    invalid: pd.Series = values.notna() & ~values.isin([0, 1, 2, 3])
    if invalid.any():
        raise ValueError(f"Unexpected laporan_statistik codes: {values.loc[invalid].unique().tolist()}.")
    encoded: pd.DataFrame = features.drop(columns="laporan_statistik").assign(**{
        f"statistic_category_{code}": values.eq(code).astype(float)
        for code in (0, 1, 2, 3)
    })
    return encoded.assign(statistic_category_missing=values.isna().astype(float))


def no_indicators(features: pd.DataFrame) -> tuple[str, ...]:
    # Tidak menambah indikator missing.
    return ()


def frequent_missing_columns(features: pd.DataFrame) -> tuple[str, ...]:
    # Ambil kolom dengan missing minimal 5% pada training.
    return tuple(str(column) for column in features.columns[features.isna().mean().ge(0.05)])


def recipes() -> tuple[Recipe, ...]:
    # Siapkan pilihan preprocessing yang akan diuji.
    baseline: Recipe = {
        "name": "reference_81", "steps": (clean_features,), "indicators": no_indicators,
        "indicator_weight": 1.0, "binary_weight": 1.0, "quantiles": 256,
    }
    missing: Recipe = {**baseline, "name": "missing_quarter", "indicators": frequent_missing_columns, "indicator_weight": 0.25}
    return (
        baseline,
        missing,
        {**missing, "name": "missing_full", "indicator_weight": 1.0},
        {**baseline, "name": "bounded_ratios", "steps": (clean_features, require_unit_ratios)},
        {**baseline, "name": "statistical_categories", "steps": (encode_statistical_categories, clean_features)},
        {**missing, "name": "bounded_missing", "steps": (clean_features, require_unit_ratios)},
        {**missing, "name": "categories_missing", "steps": (encode_statistical_categories, clean_features)},
        {**baseline, "name": "quantiles_1024", "quantiles": 1024},
        {**baseline, "name": "binary_half", "binary_weight": 0.5},
        {**missing, "name": "binary_half_missing", "binary_weight": 0.5},
    )


def prepare_source(features: pd.DataFrame, recipe: Recipe) -> pd.DataFrame:
    # Jalankan cleaning sesuai urutan yang dipilih.
    prepared: pd.DataFrame = features.copy()
    for operation in recipe["steps"]:
        prepared = operation(prepared)
    return prepared


def add_indicators(features: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    # Tambahkan kolom penanda nilai kosong.
    return features.assign(**{f"missing_{column}": features[column].isna().astype(float) for column in columns})


def fit_audit_preprocessing(features: pd.DataFrame, labels: IntArray, recipe: Recipe) -> AuditParameters:
    # Pelajari imputasi dan quantile dari training.
    source: pd.DataFrame = prepare_source(features, recipe)
    indicator_columns: tuple[str, ...] = recipe["indicators"](source)
    prepared: pd.DataFrame = add_indicators(source, indicator_columns)
    numeric: Preprocessing = fit_preprocessing(prepared, labels, "quantile_uniform", prepared.shape[1])
    filled: FloatArray = clean_features(prepared).fillna(numeric["fill_values"]).loc[:, list(numeric["selected"])].to_numpy(dtype=float)
    transformer: QuantileTransformer = QuantileTransformer(
        n_quantiles=min(recipe["quantiles"], len(prepared)), output_distribution="uniform",
        subsample=None, random_state=42, copy=True,
    ).fit(filled)
    weights: FloatArray = np.array([
        recipe["indicator_weight"] if column.startswith("missing_")
        else recipe["binary_weight"] if column in BINARY_COLUMNS or column.startswith("statistic_category_")
        else 1.0
        for column in numeric["selected"]
    ], dtype=float)
    return {
        "recipe_name": recipe["name"], "indicator_columns": indicator_columns,
        "numeric": {**numeric, "transformer": transformer}, "feature_weights": weights,
    }


def transform_audit_features(features: pd.DataFrame, parameters: AuditParameters) -> FloatArray:
    # Terapkan preprocessing dan bobot fitur dari training.
    recipe: Recipe = {item["name"]: item for item in recipes()}[parameters["recipe_name"]]
    prepared: pd.DataFrame = add_indicators(prepare_source(features, recipe), parameters["indicator_columns"])
    return transform_features(prepared, parameters["numeric"]) * parameters["feature_weights"]


def weighted_probabilities(distances: FloatArray, labels: IntArray, power: float) -> FloatArray:
    # Hitung voting 1/jarak^p ([21], persamaan 3).
    # Sumber: https://arxiv.org/html/2004.04523v2
    if power <= 0:
        raise ValueError(f"Distance power must be positive, received {power}.")
    exact: NDArray[np.bool_] = distances == 0
    weights: FloatArray = np.divide(1.0, distances ** power, out=np.zeros_like(distances), where=~exact)
    selected: FloatArray = np.where(exact.any(axis=1, keepdims=True), exact.astype(float), weights)
    return (selected * labels).sum(axis=1) / selected.sum(axis=1)


def config_from_row(row: pd.Series) -> AuditConfiguration:
    # Ambil konfigurasi dari satu baris hasil CV.
    return {"recipe": str(row["recipe"]), "metric": cast(Metric, str(row["metric"])), "k": int(row["k"]), "distance_power": float(row["distance_power"])}


def summarize_folds(folds: pd.DataFrame) -> pd.DataFrame:
    # Urutkan kandidat berdasarkan mean AUC dan variasi skornya.
    return folds.groupby(["recipe", "metric", "k", "distance_power"], sort=False).agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
        accuracy_mean=("accuracy", "mean"), dimensions_min=("dimensions", "min"), dimensions_max=("dimensions", "max"),
    ).reset_index().sort_values(
        ["roc_auc_mean", "roc_auc_std", "recipe", "metric", "k", "distance_power"],
        ascending=[False, True, True, True, True, True], kind="stable",
    ).reset_index(drop=True)


def score_configurations(features: pd.DataFrame, labels: IntArray, configurations: tuple[AuditConfiguration, ...], fold_count: int, seed: int) -> pd.DataFrame:
    # Bandingkan konfigurasi pada fold yang sama.
    recipe_lookup: dict[str, Recipe] = {recipe["name"]: recipe for recipe in recipes()}
    splitter: StratifiedKFold = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    records: list[AuditFold] = []
    for fold, (fit_indices, score_indices) in enumerate(splitter.split(features, labels), start=1):
        for name in dict.fromkeys(configuration["recipe"] for configuration in configurations):
            relevant: tuple[AuditConfiguration, ...] = tuple(configuration for configuration in configurations if configuration["recipe"] == name)
            parameters: AuditParameters = fit_audit_preprocessing(features.iloc[fit_indices], labels[fit_indices], recipe_lookup[name])
            fitted: FloatArray = transform_audit_features(features.iloc[fit_indices], parameters)
            scored: FloatArray = transform_audit_features(features.iloc[score_indices], parameters)
            for metric in dict.fromkeys(configuration["metric"] for configuration in relevant):
                metric_configs: tuple[AuditConfiguration, ...] = tuple(configuration for configuration in relevant if configuration["metric"] == metric)
                search: NearestNeighbors = NearestNeighbors(n_neighbors=max(configuration["k"] for configuration in metric_configs), algorithm="brute", metric=metric, n_jobs=1).fit(fitted)
                distances: FloatArray
                indices: IntArray
                distances, indices = search.kneighbors(scored)
                neighbor_labels: IntArray = labels[fit_indices][indices]
                for configuration in metric_configs:
                    k: int = configuration["k"]
                    probabilities: FloatArray = weighted_probabilities(distances[:, :k], neighbor_labels[:, :k], configuration["distance_power"])
                    records = [*records, {
                        **configuration, "fold": fold, "roc_auc": float(roc_auc_score(labels[score_indices], probabilities)),
                        "accuracy": float(accuracy_score(labels[score_indices], probabilities > 0.5)), "dimensions": fitted.shape[1],
                    }]
            print(f"CV folds={fold_count} fold={fold} recipe={name} complete", flush=True)
    return pd.DataFrame(records)


def fit_audit_bundle(features: pd.DataFrame, labels: IntArray, configuration: AuditConfiguration) -> AuditBundle:
    # Latih preprocessing dan KNN pilihan.
    recipe: Recipe = {item["name"]: item for item in recipes()}[configuration["recipe"]]
    parameters: AuditParameters = fit_audit_preprocessing(features, labels, recipe)
    model: KNN = KNN(n_neighbors=configuration["k"], weighted=True, metric=configuration["metric"], p=2).fit(transform_audit_features(features, parameters), labels.copy())
    return {"configuration": configuration.copy(), "preprocessing": parameters, "model": model}


def predict_audit_bundle(bundle: AuditBundle, features: pd.DataFrame) -> FloatArray:
    # Prediksi KNN dengan bobot jarak yang dipilih.
    matrix: FloatArray = transform_audit_features(features, bundle["preprocessing"])
    predictions: list[float] = []
    for row in matrix:
        indices: IntArray
        distances: FloatArray
        indices, distances = bundle["model"].get_neighbors(row)
        probability: float = float(weighted_probabilities(distances.reshape(1, -1), bundle["model"].y_train[indices].reshape(1, -1), bundle["configuration"]["distance_power"])[0])
        predictions = [*predictions, probability]
    return np.asarray(predictions, dtype=float)


def run_audit(project_root: Path, output: Path) -> pd.DataFrame:
    # Bandingkan kandidat preprocessing, lalu simpan hasilnya.
    data_directory: Path = project_root / "src" / "dataset" / "klasifikasi_phishing"
    original_output: Path = project_root / "output" / "experiments" / "knn_tuning"
    original_hash: str = hashlib.sha256((original_output / "submission_knn_tuned.csv").read_bytes()).hexdigest()
    raw: pd.DataFrame = pd.read_csv(data_directory / "train.csv", dtype={"id": str})
    if raw["id"].isna().any() or not raw["id"].is_unique or raw["target"].isna().any() or set(raw["target"].unique()) != {0, 1}:
        raise ValueError("Training must contain unique IDs and complete binary labels.")
    fit_rows: pd.DataFrame
    validation_rows: pd.DataFrame
    fit_rows, validation_rows = train_test_split(raw, test_size=0.2, random_state=42, stratify=raw["target"])
    columns: list[str] = [str(column) for column in raw.columns if column not in {"id", "target"}]
    features: pd.DataFrame = fit_rows[columns]
    labels: IntArray = fit_rows["target"].to_numpy(dtype=np.int64)
    output.mkdir(parents=True, exist_ok=True)
    reference: AuditConfiguration = {"recipe": "reference_81", "metric": "manhattan", "k": 11, "distance_power": 1.0}
    configurations: tuple[AuditConfiguration, ...] = tuple(
        {"recipe": recipe["name"], "metric": metric, "k": k, "distance_power": power}
        for recipe in recipes() for metric in ("manhattan", "euclidean") for k in (5, 11, 21, 31) for power in (1.0, 2.0)
    )
    screening_folds: pd.DataFrame = score_configurations(features, labels, configurations, 3, 42)
    screening_summary: pd.DataFrame = summarize_folds(screening_folds)
    screening_folds.to_csv(output / "screening_folds.csv", index=False)
    screening_summary.to_csv(output / "screening_summary.csv", index=False)
    # Ambil kandidat terbaik dari tiap pilihan preprocessing.
    finalists: list[AuditConfiguration] = []
    for _, row in screening_summary.iterrows():
        candidate: AuditConfiguration = config_from_row(row)
        if candidate != reference and all(candidate["recipe"] != previous["recipe"] for previous in finalists):
            finalists = [*finalists, candidate]
        if len(finalists) == 2:
            break
    confirmation_configs: tuple[AuditConfiguration, ...] = (reference, *finalists)
    print("Five-fold confirmation:", confirmation_configs, flush=True)
    confirmation_folds: pd.DataFrame = score_configurations(features, labels, confirmation_configs, 5, 137)
    confirmation_summary: pd.DataFrame = summarize_folds(confirmation_folds)
    confirmation_folds.to_csv(output / "confirmation_folds.csv", index=False)
    confirmation_summary.to_csv(output / "confirmation_summary.csv", index=False)
    selected: AuditConfiguration = config_from_row(confirmation_summary.iloc[0])
    (output / "selected_configuration.json").write_text(json.dumps({"reference": reference, "selected": selected, "confirmation_candidates": confirmation_configs, "reference_kaggle_auc_user_reported": 0.98265, "original_submission_sha256": original_hash}, indent=2), encoding="utf-8")
    predictions: pd.DataFrame = validation_rows[["id", "target"]].copy()
    scores: list[dict[str, str | float | int]] = []
    for name, configuration in (("reference_098265", reference), ("selected_audit", selected)):
        bundle: AuditBundle = fit_audit_bundle(features, labels, configuration)
        probabilities: FloatArray = predict_audit_bundle(bundle, validation_rows[columns])
        actual: IntArray = validation_rows["target"].to_numpy(dtype=np.int64)
        predicted: IntArray = (probabilities > 0.5).astype(np.int64)
        counts: IntArray = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
        scores = [*scores, {
            "model": name, "roc_auc": float(roc_auc_score(actual, probabilities)), "accuracy": float(accuracy_score(actual, predicted)),
            "f1_macro": float(f1_score(actual, predicted, average="macro")), "tn": int(counts[0]), "fp": int(counts[1]), "fn": int(counts[2]), "tp": int(counts[3]),
        }]
        predictions = predictions.assign(**{f"{name}_probability": probabilities, f"{name}_predicted": predicted})
        save_model(bundle, output / f"{name}_evaluation_bundle.pkl")
        reloaded: AuditBundle = cast(AuditBundle, load_model(output / f"{name}_evaluation_bundle.pkl"))
        np.testing.assert_array_equal(predict_audit_bundle(reloaded, validation_rows[columns].head(12)), probabilities[:12])
        matrix: FloatArray = transform_audit_features(validation_rows[columns], bundle["preprocessing"])
        search: NearestNeighbors = NearestNeighbors(n_neighbors=configuration["k"], algorithm="brute", metric=configuration["metric"], n_jobs=1).fit(bundle["model"].X_train)
        distances, indices = search.kneighbors(matrix)
        accelerated: FloatArray = weighted_probabilities(distances, bundle["model"].y_train[indices], configuration["distance_power"])
        np.testing.assert_allclose(accelerated, probabilities, rtol=1e-10, atol=1e-12)
    previous: pd.DataFrame = pd.read_csv(original_output / "validation_predictions.csv", dtype={"id": str})
    np.testing.assert_array_equal(previous["id"], predictions["id"])
    np.testing.assert_allclose(previous["selected_probability"], predictions["reference_098265_probability"], rtol=1e-12, atol=1e-14)
    comparison: pd.DataFrame = pd.DataFrame(scores)
    comparison.to_csv(output / "validation_comparison.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv", index=False)
    reference_folds: pd.DataFrame = confirmation_folds.loc[
        confirmation_folds["recipe"].eq(reference["recipe"]) & confirmation_folds["metric"].eq(reference["metric"])
        & confirmation_folds["k"].eq(reference["k"]) & confirmation_folds["distance_power"].eq(reference["distance_power"]), ["fold", "roc_auc"],
    ].rename(columns={"roc_auc": "reference_auc"})
    paired: pd.DataFrame = confirmation_folds.merge(reference_folds, on="fold", validate="many_to_one")
    paired.assign(delta_vs_reference=paired["roc_auc"] - paired["reference_auc"]).to_csv(output / "paired_confirmation.csv", index=False)
    test: pd.DataFrame = pd.read_csv(data_directory / "test.csv", dtype={"id": str})
    template: pd.DataFrame = pd.read_csv(data_directory / "sample_submission.csv", dtype={"id": str})
    if list(template.columns) != ["id", "target"] or test["id"].isna().any() or not test["id"].is_unique or not test["id"].equals(template["id"]):
        raise ValueError("Test IDs/schema must match sample submission exactly.")
    final_bundle: AuditBundle = fit_audit_bundle(raw[columns], raw["target"].to_numpy(dtype=np.int64), selected)
    save_model(final_bundle, output / "final_bundle.pkl")
    final_probabilities: FloatArray = predict_audit_bundle(final_bundle, test[columns])
    if not np.isfinite(final_probabilities).all() or np.any((final_probabilities < 0) | (final_probabilities > 1)):
        raise ValueError("Final probabilities must be finite within [0, 1].")
    submission: pd.DataFrame = pd.DataFrame({"id": test["id"], "target": final_probabilities})
    submission.to_csv(output / "submission_knn_audit.csv", index=False, float_format="%.17g")
    saved_submission: pd.DataFrame = pd.read_csv(output / "submission_knn_audit.csv", dtype={"id": str})
    pd.testing.assert_series_equal(saved_submission["id"], template["id"])
    np.testing.assert_allclose(saved_submission["target"], final_probabilities, rtol=1e-12, atol=1e-15)
    loaded_final: AuditBundle = cast(AuditBundle, load_model(output / "final_bundle.pkl"))
    np.testing.assert_array_equal(predict_audit_bundle(loaded_final, test[columns].head(12)), final_probabilities[:12])
    if hashlib.sha256((original_output / "submission_knn_tuned.csv").read_bytes()).hexdigest() != original_hash:
        raise ValueError("The original Kaggle submission was unexpectedly modified.")
    pd.testing.assert_frame_equal(raw, pd.read_csv(data_directory / "train.csv", dtype={"id": str}))
    pd.testing.assert_frame_equal(test, pd.read_csv(data_directory / "test.csv", dtype={"id": str}))
    print("Selected from confirmation:", selected, flush=True)
    print(comparison.to_string(index=False), flush=True)
    print("PASS: original Kaggle CSV preserved; scratch parity, save/load, source data and new submission verified.", flush=True)
    return comparison


if __name__ == "__main__":
    root: Path = Path(__file__).resolve().parents[2]
    run_audit(root, root / "output" / "experiments" / "knn_audit")
