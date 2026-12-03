# Cari konfigurasi KNN dengan CV training.

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from knn import KNN
from phishing_knn_audit import (
    Recipe,
    add_indicators,
    prepare_source,
    recipes,
    weighted_probabilities,
)
from phishing_knn_tuning import BINARY_COLUMNS, FloatArray, IntArray, clean_features, rank_information_gain
from scratch_quantiles import UniformQuantiles, fit_uniform_quantiles, manhattan_neighbors, transform_uniform_quantiles
from utils import load_model, save_model


class Variant(TypedDict):
    name: str
    recipe: str
    feature_count: int | None


class Configuration(TypedDict):
    name: str
    variant: Variant
    k: int
    power: float


class Preparation(TypedDict):
    raw_columns: tuple[str, ...]
    prepared_columns: tuple[str, ...]
    recipe_name: str
    indicator_columns: tuple[str, ...]
    fill_values: FloatArray
    quantiles: UniformQuantiles
    weights: FloatArray
    indices: tuple[int, ...]
    columns: tuple[str, ...]


class Bundle(TypedDict):
    configuration: Configuration
    preparation: Preparation
    model: KNN


class FoldScore(TypedDict):
    candidate: str
    fold: int
    roc_auc: float
    accuracy: float
    f1_macro: float
    dimensions: int


def configurations() -> tuple[Configuration, ...]:
    # Tentukan kandidat sebelum melihat hasil CV.
    variants: tuple[Variant, ...] = (
        {"name": "reference_81", "recipe": "reference_81", "feature_count": None},
        {"name": "missing_quarter", "recipe": "missing_quarter", "feature_count": None},
        {"name": "missing_full", "recipe": "missing_full", "feature_count": None},
        {"name": "categories_missing", "recipe": "categories_missing", "feature_count": None},
        {"name": "binary_half", "recipe": "binary_half", "feature_count": None},
        {"name": "quantiles_1024", "recipe": "quantiles_1024", "feature_count": None},
        {"name": "gain_60", "recipe": "reference_81", "feature_count": 60},
        {"name": "gain_40", "recipe": "reference_81", "feature_count": 40},
    )
    return tuple(
        {"name": f"{variant['name']}_k{k}_p{power:g}", "variant": variant, "k": k, "power": power}
        for variant in variants for k in (15, 21, 31) for power in (2.0, 3.0, 3.5, 4.0)
    )


def fit_preparation(features: pd.DataFrame, labels: IntArray, variant: Variant) -> Preparation:
    # Pelajari imputasi, quantile, dan pilihan fitur dari training.
    recipe: Recipe = next(item for item in recipes() if item["name"] == variant["recipe"])
    source: pd.DataFrame = prepare_source(features, recipe)
    indicator_columns: tuple[str, ...] = recipe["indicators"](source)
    cleaned: pd.DataFrame = clean_features(add_indicators(source, indicator_columns))
    available: tuple[str, ...] = tuple(str(column) for column in cleaned.columns)
    fill_values: FloatArray = fit_fill_values(cleaned)
    values: FloatArray = cleaned.to_numpy(dtype=np.float64)
    filled: FloatArray = np.where(np.isnan(values), fill_values, values)
    ranking: pd.DataFrame = rank_information_gain(pd.DataFrame(filled, columns=available, index=cleaned.index), labels)
    count: int = len(available) if variant["feature_count"] is None else variant["feature_count"]
    if not 1 <= count <= len(available):
        raise ValueError(f"Invalid selected feature count: variant={variant}, available={available}.")
    chosen: set[str] = set(ranking.head(count)["feature"])
    indices: tuple[int, ...] = tuple(index for index, column in enumerate(available) if column in chosen)
    columns: tuple[str, ...] = tuple(available[index] for index in indices)
    weights: FloatArray = np.array([
        recipe["indicator_weight"] if column.startswith("missing_")
        else recipe["binary_weight"] if column in BINARY_COLUMNS or column.startswith("statistic_category_")
        else 1.0 for column in columns
    ], dtype=np.float64)
    return {
        "raw_columns": tuple(str(column) for column in features.columns), "prepared_columns": available,
        "recipe_name": recipe["name"], "indicator_columns": indicator_columns,
        "fill_values": fill_values, "quantiles": fit_uniform_quantiles(filled[:, list(indices)], recipe["quantiles"]),
        "weights": weights, "indices": indices, "columns": columns,
    }


def fit_fill_values(features: pd.DataFrame) -> FloatArray:
    # Pakai modus untuk fitur biner dan median untuk lainnya ([3], hlm. 31/33).
    fills: list[float] = []
    for column in features.columns:
        values: FloatArray = features[column].to_numpy(dtype=np.float64)
        observed: FloatArray = values[~np.isnan(values)]
        if observed.size == 0:
            raise ValueError(f"Training column has no observed values: column={column}.")
        if not np.isfinite(observed).all():
            raise ValueError(f"Training column contains infinity: column={column}.")
        fill: float
        if column in BINARY_COLUMNS:
            categories: FloatArray
            counts: IntArray
            categories, counts = np.unique(observed, return_counts=True)
            fill = float(categories[np.argmax(counts)])
        else:
            fill = float(np.median(observed))
        fills = [*fills, fill]
    return np.asarray(fills, dtype=np.float64)


def transform_prepared(features: pd.DataFrame, preparation: Preparation) -> FloatArray:
    # Terapkan preprocessing dengan urutan fitur yang sama.
    if tuple(features.columns) != preparation["raw_columns"]:
        raise ValueError(f"Raw feature schema/order differs from training: expected={preparation['raw_columns']}, received={tuple(features.columns)}.")
    recipe: Recipe = next(item for item in recipes() if item["name"] == preparation["recipe_name"])
    source: pd.DataFrame = prepare_source(features, recipe)
    cleaned: pd.DataFrame = clean_features(add_indicators(source, preparation["indicator_columns"]))
    if tuple(cleaned.columns) != preparation["prepared_columns"]:
        raise ValueError("Prepared feature schema differs from the fitted training schema.")
    values: FloatArray = cleaned.to_numpy(dtype=np.float64)
    filled: FloatArray = np.where(np.isnan(values), preparation["fill_values"], values)
    return transform_uniform_quantiles(filled[:, list(preparation["indices"])], preparation["quantiles"]) * preparation["weights"]


def score_candidates(
    features: pd.DataFrame,
    labels: IntArray,
    candidates: tuple[Configuration, ...],
    fold_count: int,
    seed: int,
    output: Path,
    study: str,
) -> pd.DataFrame:
    # Evaluasi kandidat dengan fold dan pencarian tetangga yang sama.
    splitter: StratifiedKFold = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    records: list[FoldScore] = []
    for fold, (fit_indices, score_indices) in enumerate(splitter.split(features, labels), 1):
        for variant_name in dict.fromkeys(candidate["variant"]["name"] for candidate in candidates):
            relevant: tuple[Configuration, ...] = tuple(
                candidate for candidate in candidates if candidate["variant"]["name"] == variant_name
            )
            preparation: Preparation = fit_preparation(features.iloc[fit_indices], labels[fit_indices], relevant[0]["variant"])
            training: FloatArray = transform_prepared(features.iloc[fit_indices], preparation)
            evaluation: FloatArray = transform_prepared(features.iloc[score_indices], preparation)
            distances: FloatArray
            indices: IntArray
            distances, indices = manhattan_neighbors(training, evaluation, max(candidate["k"] for candidate in relevant))
            neighbor_labels: IntArray = labels[fit_indices][indices]
            for candidate in relevant:
                k: int = candidate["k"]
                probabilities: FloatArray = weighted_probabilities(distances[:, :k], neighbor_labels[:, :k], candidate["power"])
                predicted: IntArray = (probabilities > 0.5).astype(np.int64)
                score: FoldScore = {
                    "candidate": candidate["name"], "fold": fold,
                    "roc_auc": float(roc_auc_score(labels[score_indices], probabilities)),
                    "accuracy": float(accuracy_score(labels[score_indices], predicted)),
                    "f1_macro": float(f1_score(labels[score_indices], predicted, average="macro")),
                    "dimensions": training.shape[1],
                }
                records = [*records, score]
            print(json.dumps({"study": study, "fold": fold, "folds": fold_count, "variant": variant_name}), flush=True)
        pd.DataFrame(records).to_csv(output / f"{study}_folds.csv", index=False)
    return pd.DataFrame(records)


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    # Urutkan hasil berdasarkan mean AUC.
    return scores.groupby("candidate", sort=False).agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
        accuracy_mean=("accuracy", "mean"), f1_macro_mean=("f1_macro", "mean"),
        folds=("fold", "count"), dimensions_min=("dimensions", "min"), dimensions_max=("dimensions", "max"),
    ).reset_index().sort_values(
        ["roc_auc_mean", "roc_auc_std", "candidate"], ascending=[False, True, True], kind="stable",
    ).reset_index(drop=True)


def fit_bundle(features: pd.DataFrame, labels: IntArray, configuration: Configuration) -> Bundle:
    # Latih preprocessing dan KNN, lalu simpan parameternya.
    preparation: Preparation = fit_preparation(features, labels, configuration["variant"])
    model: KNN = KNN(n_neighbors=configuration["k"], weighted=True, metric="manhattan", p=2)
    model.fit(transform_prepared(features, preparation), labels.copy())
    return {"configuration": configuration, "preparation": preparation, "model": model}


def predict_bundle(bundle: Bundle, features: pd.DataFrame) -> FloatArray:
    # Prediksi probabilitas phishing dari model yang sudah dilatih.
    values: FloatArray = transform_prepared(features, bundle["preparation"])
    probabilities: list[float] = []
    for row in values:
        indices: IntArray
        distances: FloatArray
        indices, distances = bundle["model"].get_neighbors(row)
        probability: float = float(weighted_probabilities(
            distances.reshape(1, -1), bundle["model"].y_train[indices].reshape(1, -1),
            bundle["configuration"]["power"],
        )[0])
        probabilities = [*probabilities, probability]
    return np.asarray(probabilities, dtype=np.float64)


def confirm_scratch_predictions(bundle: Bundle, queries: pd.DataFrame) -> float:
    # Cek prediksi batch sama dengan prediksi per baris.
    distances: FloatArray
    indices: IntArray
    distances, indices = manhattan_neighbors(
        bundle["model"].X_train, transform_prepared(queries, bundle["preparation"]), bundle["configuration"]["k"],
    )
    numerical: FloatArray = weighted_probabilities(distances, bundle["model"].y_train[indices], bundle["configuration"]["power"])
    scratch: FloatArray = predict_bundle(bundle, queries)
    np.testing.assert_allclose(scratch, numerical, rtol=1e-7, atol=1e-9)
    return float(np.max(np.abs(scratch - numerical)))


def run_experiment(project_root: Path, output: Path) -> pd.DataFrame:
    # Jalankan CV, evaluasi model pilihan, lalu buat submission.
    source: Path = project_root / "src" / "dataset" / "klasifikasi_phishing"
    raw: pd.DataFrame = pd.read_csv(source / "train.csv", dtype={"id": str})
    if raw["id"].isna().any() or not raw["id"].is_unique or raw["target"].isna().any() or set(raw["target"].unique()) != {0, 1}:
        raise ValueError("Expected unique complete IDs and binary training labels in train.csv.")
    feature_columns: list[str] = [str(column) for column in raw.columns if column not in {"id", "target"}]
    if len(feature_columns) != 81:
        raise ValueError(f"Expected 81 phishing source features, received {len(feature_columns)}.")
    training: pd.DataFrame
    validation: pd.DataFrame
    training, validation = train_test_split(raw, test_size=0.2, random_state=42, stratify=raw["target"])
    features: pd.DataFrame = training[feature_columns]
    labels: IntArray = training["target"].to_numpy(dtype=np.int64)
    candidates: tuple[Configuration, ...] = configurations()
    lookup: dict[str, Configuration] = {candidate["name"]: candidate for candidate in candidates}
    reference: str = "reference_81_k21_p3.5"
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_plan.json").write_text(json.dumps({
        "candidates": candidates, "reference": reference, "screen_folds": 3, "screen_seed": 1729,
        "confirmation_folds": 5, "confirmation_seed": 20261202, "shortlist_size": 4,
        "selection_rule": "Highest confirmation mean AUC, positive delta and >=3/5 wins versus reference; otherwise retain reference.",
        "validation_is_historical": True, "confirmation_is_independent_test": False,
        "kaggle_test_used_for_selection": False, "train_sha256": hashlib.sha256((source / "train.csv").read_bytes()).hexdigest(),
        "preprocessing_and_neighbors": "scratch NumPy quantiles, mode/median, information gain, Manhattan distances, and distance-power votes",
        "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")},
    }, indent=2), encoding="utf-8")
    screen: pd.DataFrame = summarize(score_candidates(features, labels, candidates, 3, 1729, output, "screen"))
    screen.to_csv(output / "screen_summary.csv", index=False)
    shortlist_names: tuple[str, ...] = tuple(dict.fromkeys([
        *screen.head(4)["candidate"].tolist(), reference, "reference_81_k21_p3",
    ]))
    shortlist: tuple[Configuration, ...] = tuple(lookup[name] for name in shortlist_names)
    confirmation_folds: pd.DataFrame = score_candidates(features, labels, shortlist, 5, 20261202, output, "confirmation")
    confirmation: pd.DataFrame = summarize(confirmation_folds)
    paired: pd.DataFrame = confirmation_folds.pivot(index="fold", columns="candidate", values="roc_auc")
    deltas: pd.DataFrame = paired.subtract(paired[reference], axis="index")
    confirmation = confirmation.assign(
        mean_delta_vs_reference=confirmation["candidate"].map(deltas.mean()),
        positive_folds=confirmation["candidate"].map(deltas.gt(0).sum()),
    )
    confirmation.to_csv(output / "confirmation_summary.csv", index=False)
    deltas.to_csv(output / "paired_fold_deltas.csv")
    eligible: pd.DataFrame = confirmation.loc[
        confirmation["mean_delta_vs_reference"].gt(0) & confirmation["positive_folds"].ge(3)
    ]
    selected_name: str = reference if eligible.empty else str(eligible.iloc[0]["candidate"])
    selected: Configuration = lookup[selected_name]
    (output / "selection.json").write_text(json.dumps({
        "selected": selected, "reference": lookup[reference], "shortlist": shortlist,
        "new_candidate_selected": selected_name != reference,
        "selection_uses_validation_or_kaggle": False,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"stage": "selected", "candidate": selected_name}), flush=True)
    validation_records: list[dict[str, str | float]] = []
    validation_labels: IntArray = validation["target"].to_numpy(dtype=np.int64)
    evaluation_bundle: Bundle = fit_bundle(features, labels, selected)
    parity_error: float = confirm_scratch_predictions(evaluation_bundle, validation[feature_columns].iloc[:64])
    for name in dict.fromkeys([reference, "reference_81_k21_p3", selected_name]):
        bundle: Bundle = evaluation_bundle if name == selected_name else fit_bundle(features, labels, lookup[name])
        probabilities: FloatArray = predict_bundle(bundle, validation[feature_columns])
        validation_records = [*validation_records, {
            "candidate": name, "roc_auc": float(roc_auc_score(validation_labels, probabilities)),
            "accuracy": float(accuracy_score(validation_labels, probabilities > 0.5)),
            "f1_macro": float(f1_score(validation_labels, probabilities > 0.5, average="macro")),
        }]
        pd.DataFrame({"id": validation["id"].to_numpy(), "target": validation_labels, "probability": probabilities}).to_csv(
            output / f"validation_{name}.csv", index=False,
        )
    pd.DataFrame(validation_records).to_csv(output / "validation_comparison.csv", index=False)
    save_model(evaluation_bundle, output / "evaluation_bundle.pkl")
    loaded_evaluation: Bundle = cast(Bundle, load_model(output / "evaluation_bundle.pkl"))
    np.testing.assert_array_equal(
        predict_bundle(evaluation_bundle, validation[feature_columns].iloc[:64]),
        predict_bundle(loaded_evaluation, validation[feature_columns].iloc[:64]),
    )
    test: pd.DataFrame = pd.read_csv(source / "test.csv", dtype={"id": str})
    sample: pd.DataFrame = pd.read_csv(source / "sample_submission.csv", dtype={"id": str})
    if set(test.columns) != {"id", *feature_columns}:
        raise ValueError(f"Test schema differs from training features: columns={test.columns.tolist()}.")
    np.testing.assert_array_equal(test["id"].to_numpy(), sample["id"].to_numpy())
    final_bundle: Bundle = fit_bundle(raw[feature_columns], raw["target"].to_numpy(dtype=np.int64), selected)
    save_model(final_bundle, output / "final_bundle.pkl")
    loaded_final: Bundle = cast(Bundle, load_model(output / "final_bundle.pkl"))
    np.testing.assert_array_equal(
        predict_bundle(final_bundle, test[feature_columns].iloc[:64]),
        predict_bundle(loaded_final, test[feature_columns].iloc[:64]),
    )
    final_probabilities: FloatArray = predict_bundle(loaded_final, test[feature_columns])
    if not np.isfinite(final_probabilities).all() or ((final_probabilities < 0) | (final_probabilities > 1)).any():
        raise ValueError("Submission contains nonfinite probabilities or values outside [0, 1].")
    submission: pd.DataFrame = pd.DataFrame({"id": test["id"], "target": final_probabilities})
    if submission.shape != sample.shape or list(submission.columns) != list(sample.columns) or not submission["id"].is_unique:
        raise ValueError(f"Submission format differs from sample: shape={submission.shape}, columns={submission.columns.tolist()}.")
    submission_path: Path = output / "submission_knn_scratch.csv"
    submission.to_csv(submission_path, index=False, float_format="%.17g")
    (output / "reproducibility.json").write_text(json.dumps({
        "rows": len(submission), "selected": selected_name, "numeric_scratch_max_difference": parity_error,
        "save_load_identical": True, "submission_sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest(),
        "selected_columns": final_bundle["preparation"]["columns"],
    }, indent=2), encoding="utf-8")
    pd.testing.assert_frame_equal(raw, pd.read_csv(source / "train.csv", dtype={"id": str}))
    print(confirmation.to_string(index=False), flush=True)
    print(pd.DataFrame(validation_records).to_string(index=False), flush=True)
    return confirmation


if __name__ == "__main__":
    root: Path = Path(__file__).resolve().parents[2]
    run_experiment(root, root / "output" / "experiments" / "phishing_knn_scratch_20261202")
