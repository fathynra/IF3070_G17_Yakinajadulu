# Uji generalisasi KNN dengan nested CV.
# Sumber: https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html
# Sumber: https://scikit-learn.org/stable/common_pitfalls.html
# Sumber: https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_refit_callable.html
# Sumber: https://arxiv.org/abs/2004.04523

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier

from phishing_knn_audit import (
    AuditBundle, AuditConfiguration, AuditParameters, Recipe, fit_audit_bundle,
    fit_audit_preprocessing, predict_audit_bundle, recipes,
    transform_audit_features, weighted_probabilities,
)
from phishing_knn_tuning import FloatArray, IntArray
from utils import load_model, save_model


class Candidate(TypedDict):
    name: str
    simplicity_rank: int
    configuration: AuditConfiguration


class Partition(TypedDict):
    fit: IntArray
    score: IntArray


class CrossValidation(TypedDict):
    folds: pd.DataFrame
    summary: pd.DataFrame
    oof: FloatArray


class Selection(TypedDict):
    candidate: str
    best_mean: float
    best_se: float
    eligibility_threshold: float


class SelectionReport(TypedDict):
    candidate: Candidate
    selection: Selection


class ReproductionRecord(TypedDict):
    submission_sha256: str
    original_submission_sha256: str
    rows: int
    selected_candidate: str


class RefinementDecision(TypedDict):
    selected: Candidate
    selection: Selection
    new_submission_generated: bool
    outer_scores_used_for_selection: bool


class RefinementStudy(TypedDict):
    reference_relative_path: str
    reference_sha256: str
    reference_kaggle_auc: float
    candidates: tuple[Candidate, ...]
    outer_seed: int
    final_selection_seed: int


class Performance(TypedDict):
    model: str
    roc_auc: float
    accuracy: float
    f1_macro: float
    tn: int
    fp: int
    fn: int
    tp: int


def fixed_candidates() -> tuple[Candidate, ...]:
    # Siapkan kandidat KNN yang akan dibandingkan.
    return (
        {"name": "reference_81", "simplicity_rank": 0, "configuration": {"recipe": "reference_81", "metric": "manhattan", "k": 11, "distance_power": 1.0}},
        {"name": "model_only", "simplicity_rank": 1, "configuration": {"recipe": "reference_81", "metric": "manhattan", "k": 21, "distance_power": 2.0}},
        {"name": "missing_indicators", "simplicity_rank": 2, "configuration": {"recipe": "missing_quarter", "metric": "manhattan", "k": 21, "distance_power": 2.0}},
        {"name": "categories_missing", "simplicity_rank": 3, "configuration": {"recipe": "categories_missing", "metric": "manhattan", "k": 21, "distance_power": 2.0}},
    )


def make_partitions(features: pd.DataFrame, labels: IntArray, count: int, seed: int) -> tuple[Partition, ...]:
    # Bagi data menjadi fold sebelum preprocessing.
    splitter: StratifiedKFold = StratifiedKFold(n_splits=count, shuffle=True, random_state=seed)
    return tuple({"fit": fit, "score": score} for fit, score in splitter.split(features, labels))


def nearest_arrays(distances: FloatArray, k: int) -> tuple[FloatArray, IntArray]:
    # Urutkan jarak dan ambil k tetangga terdekat.
    indices: IntArray = np.argsort(distances, axis=1)[:, :k]
    return np.take_along_axis(distances, indices, axis=1), indices


def numeric_neighbors(training: FloatArray, queries: FloatArray, k: int) -> tuple[FloatArray, IntArray]:
    # Hitung jarak Manhattan per batch.
    # Sumber: https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cdist.html
    if k < 1 or k > len(training):
        raise ValueError(f"Neighbor count k={k} is outside [1, {len(training)}].")
    distance_parts: list[FloatArray] = []
    index_parts: list[IntArray] = []
    for start in range(0, len(queries), 256):
        distances: FloatArray = cdist(queries[start:start + 256], training, metric="cityblock")
        ordered: FloatArray
        indices: IntArray
        ordered, indices = nearest_arrays(distances, k)
        distance_parts = [*distance_parts, ordered]
        index_parts = [*index_parts, indices]
    return np.concatenate(distance_parts), np.concatenate(index_parts)


def predict_candidates(features: pd.DataFrame, labels: IntArray, evaluation: pd.DataFrame, candidates: tuple[Candidate, ...]) -> FloatArray:
    # Latih tiap kandidat dan hitung prediksinya.
    recipe_lookup: dict[str, Recipe] = {recipe["name"]: recipe for recipe in recipes()}
    probabilities: FloatArray = np.empty((len(evaluation), len(candidates)), dtype=float)
    for recipe_name in dict.fromkeys(candidate["configuration"]["recipe"] for candidate in candidates):
        relevant: tuple[tuple[int, Candidate], ...] = tuple((index, candidate) for index, candidate in enumerate(candidates) if candidate["configuration"]["recipe"] == recipe_name)
        parameters: AuditParameters = fit_audit_preprocessing(features, labels, recipe_lookup[recipe_name])
        training_matrix: FloatArray = transform_audit_features(features, parameters)
        score_matrix: FloatArray = transform_audit_features(evaluation, parameters)
        distances: FloatArray
        indices: IntArray
        distances, indices = numeric_neighbors(training_matrix, score_matrix, max(candidate["configuration"]["k"] for _, candidate in relevant))
        neighbor_labels: IntArray = labels[indices]
        for index, candidate in relevant:
            k: int = candidate["configuration"]["k"]
            probabilities[:, index] = weighted_probabilities(distances[:, :k], neighbor_labels[:, :k], candidate["configuration"]["distance_power"])
    return probabilities


def evaluate_folds(features: pd.DataFrame, labels: IntArray, candidates: tuple[Candidate, ...], partitions: tuple[Partition, ...]) -> CrossValidation:
    # Evaluasi kandidat pada fold yang sama.
    predictions: FloatArray = np.full((len(features), len(candidates)), np.nan)
    records: list[dict[str, str | float | int]] = []
    for fold, partition in enumerate(partitions, start=1):
        probabilities: FloatArray = predict_candidates(features.iloc[partition["fit"]], labels[partition["fit"]], features.iloc[partition["score"]], candidates)
        predictions[partition["score"]] = probabilities
        for index, candidate in enumerate(candidates):
            records = [*records, {
                "candidate": candidate["name"], "simplicity_rank": candidate["simplicity_rank"], "fold": fold,
                "roc_auc": float(roc_auc_score(labels[partition["score"]], probabilities[:, index])),
            }]
    if not np.isfinite(predictions).all():
        raise ValueError("CV partitions did not score every row exactly once.")
    scores: pd.DataFrame = pd.DataFrame(records)
    summary: pd.DataFrame = scores.groupby(["candidate", "simplicity_rank"], sort=False).agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"), folds=("fold", "count"),
    ).reset_index().assign(roc_auc_se=lambda table: table["roc_auc_std"] / np.sqrt(table["folds"]))
    return {"folds": scores, "summary": summary, "oof": predictions}


def choose_conservatively(summary: pd.DataFrame) -> Selection:
    # Pilih kandidat sederhana dalam batas satu SE dari skor terbaik.
    best: pd.Series = summary.sort_values(["roc_auc_mean", "simplicity_rank"], ascending=[False, True], kind="stable").iloc[0]
    threshold: float = float(best["roc_auc_mean"] - best["roc_auc_se"])
    selected: pd.Series = summary.loc[summary["roc_auc_mean"].ge(threshold)].sort_values("simplicity_rank", kind="stable").iloc[0]
    return {"candidate": str(selected["candidate"]), "best_mean": float(best["roc_auc_mean"]), "best_se": float(best["roc_auc_se"]), "eligibility_threshold": threshold}


def measure(actual: IntArray, probabilities: FloatArray, name: str) -> Performance:
    # Hitung AUC, accuracy, F1, dan confusion matrix.
    predicted: IntArray = (probabilities > 0.5).astype(np.int64)
    counts: IntArray = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "model": name, "roc_auc": float(roc_auc_score(actual, probabilities)),
        "accuracy": float(accuracy_score(actual, predicted)), "f1_macro": float(f1_score(actual, predicted, average="macro")),
        "tn": int(counts[0]), "fp": int(counts[1]), "fn": int(counts[2]), "tp": int(counts[3]),
    }


def self_excluded_training(bundle: AuditBundle) -> FloatArray:
    # Abaikan data itu sendiri saat mencari tetangga training.
    training: FloatArray = bundle["model"].X_train
    labels: IntArray = bundle["model"].y_train
    k: int = bundle["configuration"]["k"]
    pieces: list[FloatArray] = []
    for start in range(0, len(training), 256):
        chunk: FloatArray = training[start:start + 256]
        distances: FloatArray = cdist(chunk, training, metric="cityblock")
        distances[np.arange(len(chunk)), np.arange(start, start + len(chunk))] = np.inf
        ordered: FloatArray
        indices: IntArray
        ordered, indices = nearest_arrays(distances, k)
        pieces = [*pieces, weighted_probabilities(ordered, labels[indices], bundle["configuration"]["distance_power"])]
    return np.concatenate(pieces)


def inverse_square_weights(distances: FloatArray) -> FloatArray:
    # Bobot 1/jarak^2 untuk pembanding sklearn.
    exact: NDArray[np.bool_] = distances == 0
    weights: FloatArray = np.divide(1.0, distances ** 2, out=np.zeros_like(distances), where=~exact)
    return np.where(exact.any(axis=1, keepdims=True), exact.astype(float), weights)


def refinement_candidates() -> tuple[Candidate, ...]:
    # Siapkan variasi di sekitar konfigurasi pangkat 2.
    baseline: AuditConfiguration = {"recipe": "reference_81", "metric": "manhattan", "k": 21, "distance_power": 2.0}
    return (
        {"name": "reference_098687", "simplicity_rank": 0, "configuration": baseline},
        {"name": "k25", "simplicity_rank": 1, "configuration": {**baseline, "k": 25}},
        {"name": "power1_5", "simplicity_rank": 2, "configuration": {**baseline, "distance_power": 1.5}},
        {"name": "k17", "simplicity_rank": 3, "configuration": {**baseline, "k": 17}},
        {"name": "power2_5", "simplicity_rank": 4, "configuration": {**baseline, "distance_power": 2.5}},
    )


def run_local_refinement(project_root: Path, output: Path) -> pd.DataFrame:
    # Uji variasi di sekitar konfigurasi pangkat 2.
    study: RefinementStudy = {
        "reference_relative_path": "output/experiments/phishing_generalization/submission_knn_conservative.csv",
        "reference_sha256": "de2f5be510b9d248b17da9b2353767d1ec2fa1719746e003d2abfb77c23268ed",
        "reference_kaggle_auc": 0.98687, "candidates": refinement_candidates(),
        "outer_seed": 20261202, "final_selection_seed": 20261208,
    }
    return run_refinement_study(project_root, output, study)


def power25_refinement_candidates() -> tuple[Candidate, ...]:
    # Siapkan variasi di sekitar konfigurasi pangkat 2,5.
    baseline: AuditConfiguration = {"recipe": "reference_81", "metric": "manhattan", "k": 21, "distance_power": 2.5}
    return (
        {"name": "reference_098713", "simplicity_rank": 0, "configuration": baseline},
        {"name": "k25_power2_5", "simplicity_rank": 1, "configuration": {**baseline, "k": 25}},
        {"name": "power3", "simplicity_rank": 2, "configuration": {**baseline, "distance_power": 3.0}},
        {"name": "k17_power2_5", "simplicity_rank": 3, "configuration": {**baseline, "k": 17}},
        {"name": "power3_5", "simplicity_rank": 4, "configuration": {**baseline, "distance_power": 3.5}},
    )


def run_power25_refinement(project_root: Path, output: Path) -> pd.DataFrame:
    # Uji variasi di sekitar konfigurasi pangkat 2,5.
    study: RefinementStudy = {
        "reference_relative_path": "output/experiments/phishing_refinement/submission_knn_k21_power2_5.csv",
        "reference_sha256": "efd4480bf663cb67d4c8a10b8c48851a7ccbe9cf37839a3d6d8388d171378f69",
        "reference_kaggle_auc": 0.98713, "candidates": power25_refinement_candidates(),
        "outer_seed": 20261210, "final_selection_seed": 20261216,
    }
    return run_refinement_study(project_root, output, study)


def run_refinement_study(project_root: Path, output: Path, study: RefinementStudy) -> pd.DataFrame:
    # Pilih kandidat lewat CV, lalu buat submission.
    source: Path = project_root / "src" / "dataset" / "klasifikasi_phishing"
    reference_csv: Path = project_root / study["reference_relative_path"]
    expected_hash: str = study["reference_sha256"]
    if hashlib.sha256(reference_csv.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Reference CSV differs from the verified candidate: path={reference_csv}, expected_sha256={expected_hash}.")
    raw: pd.DataFrame = pd.read_csv(source / "train.csv", dtype={"id": str})
    if raw["id"].isna().any() or not raw["id"].is_unique or raw["target"].isna().any() or set(raw["target"].unique()) != {0, 1}:
        raise ValueError("Refinement requires complete binary labels and unique nonmissing IDs.")
    training: pd.DataFrame
    historical: pd.DataFrame
    training, historical = train_test_split(raw, test_size=0.2, random_state=42, stratify=raw["target"])
    columns: list[str] = [str(column) for column in raw.columns if column not in {"id", "target"}]
    if len(columns) != 81:
        raise ValueError(f"Refinement expects the same 81 source features, found {len(columns)}.")
    features: pd.DataFrame = training[columns]
    labels: IntArray = training["target"].to_numpy(dtype=np.int64)
    candidates: tuple[Candidate, ...] = study["candidates"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_plan.json").write_text(json.dumps({
        "reference_kaggle_auc_user_reported": study["reference_kaggle_auc"], "reference_csv_sha256": expected_hash,
        "candidates": candidates, "outer_folds": 5, "outer_seed": study["outer_seed"],
        "inner_folds": 3, "final_selection_folds": 3, "final_selection_seed": study["final_selection_seed"],
        "selection_rule": "one SE, reference first; never select using outer/holdout/Kaggle scores",
        "historical_holdout_scored": False, "candidate_pool_is_exploratory": True,
        "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")},
    }, indent=2), encoding="utf-8")
    records: list[dict[str, str | float | int]] = []
    inner_tables: list[pd.DataFrame] = []
    for fold, partition in enumerate(make_partitions(features, labels, 5, study["outer_seed"]), start=1):
        fitted: pd.DataFrame = features.iloc[partition["fit"]]
        fitted_labels: IntArray = labels[partition["fit"]]
        inner: CrossValidation = evaluate_folds(fitted, fitted_labels, candidates, make_partitions(fitted, fitted_labels, 3, study["outer_seed"] + fold))
        selection: Selection = choose_conservatively(inner["summary"])
        inner_tables = [*inner_tables, inner["summary"].assign(outer_fold=fold)]
        probabilities: FloatArray = predict_candidates(fitted, fitted_labels, features.iloc[partition["score"]], candidates)
        selected_index: int = next(index for index, candidate in enumerate(candidates) if candidate["name"] == selection["candidate"])
        actual: IntArray = labels[partition["score"]]
        reference_auc: float = float(roc_auc_score(actual, probabilities[:, 0]))
        for index, candidate in enumerate(candidates):
            auc: float = float(roc_auc_score(actual, probabilities[:, index]))
            records = [*records, {"outer_fold": fold, "candidate": candidate["name"], "selected_by_inner_cv": selection["candidate"], "roc_auc": auc, "delta_vs_reference": auc - reference_auc}]
        selected_auc: float = float(roc_auc_score(actual, probabilities[:, selected_index]))
        records = [*records, {"outer_fold": fold, "candidate": "nested_selection", "selected_by_inner_cv": selection["candidate"], "roc_auc": selected_auc, "delta_vs_reference": selected_auc - reference_auc}]
        print(f"Local refinement outer fold={fold}/5 selected={selection['candidate']}", flush=True)
    folds: pd.DataFrame = pd.DataFrame(records)
    summary: pd.DataFrame = folds.groupby("candidate", sort=False).agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
        mean_delta=("delta_vs_reference", "mean"), positive_folds=("delta_vs_reference", lambda values: int(values.gt(0).sum())),
    ).reset_index()
    folds.to_csv(output / "nested_folds.csv", index=False)
    summary.to_csv(output / "nested_summary.csv", index=False)
    pd.concat(inner_tables, ignore_index=True).to_csv(output / "inner_selection_summaries.csv", index=False)
    final_cv: CrossValidation = evaluate_folds(features, labels, candidates, make_partitions(features, labels, 3, study["final_selection_seed"]))
    final_choice: Selection = choose_conservatively(final_cv["summary"])
    final_cv["folds"].to_csv(output / "final_selection_folds.csv", index=False)
    final_cv["summary"].assign(eligible=lambda table: table["roc_auc_mean"].ge(final_choice["eligibility_threshold"])).to_csv(output / "final_selection_summary.csv", index=False)
    selected: Candidate = next(candidate for candidate in candidates if candidate["name"] == final_choice["candidate"])
    (output / "decision.json").write_text(json.dumps({"selected": selected, "selection": final_choice, "new_submission_generated": selected["name"] != candidates[0]["name"], "outer_scores_used_for_selection": False}, indent=2), encoding="utf-8")
    if selected["name"] != candidates[0]["name"]:
        configuration: AuditConfiguration = selected["configuration"]
        stem: str = f"k{configuration['k']}_power{configuration['distance_power']:g}".replace(".", "_")
        export_experimental_submission(project_root, output, selected, study["reference_relative_path"], expected_hash, stem)
    if hashlib.sha256(reference_csv.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"The reference Kaggle CSV was modified: {reference_csv}.")
    pd.testing.assert_frame_equal(raw, pd.read_csv(source / "train.csv", dtype={"id": str}))
    print(summary.to_string(index=False), flush=True)
    print("Final local selection:", selected, flush=True)
    return summary


def export_power25_submission(project_root: Path, output: Path) -> Path:
    # Buat submission kandidat pangkat 2,5.
    candidate: Candidate = next(candidate for candidate in refinement_candidates() if candidate["name"] == "power2_5")
    return export_experimental_submission(
        project_root, output, candidate,
        "output/experiments/phishing_generalization/submission_knn_conservative.csv",
        "de2f5be510b9d248b17da9b2353767d1ec2fa1719746e003d2abfb77c23268ed",
        "k21_power2_5",
    )


def export_power25_challenger(project_root: Path, output: Path) -> Path:
    # Buat submission kandidat dengan mean CV tertinggi.
    summary: pd.DataFrame = pd.read_csv(output / "final_selection_summary.csv")
    best: pd.Series = summary.sort_values(["roc_auc_mean", "simplicity_rank"], ascending=[False, True], kind="stable").iloc[0]
    reference_mean: float = float(summary.loc[summary["candidate"].eq("reference_098713"), "roc_auc_mean"].iloc[0])
    if str(best["candidate"]) == "reference_098713" or float(best["roc_auc_mean"]) <= reference_mean:
        raise ValueError("Final inner CV has no challenger above the 0.98713 reference; retain its CSV.")
    candidate: Candidate = next(candidate for candidate in power25_refinement_candidates() if candidate["name"] == str(best["candidate"]))
    configuration: AuditConfiguration = candidate["configuration"]
    stem: str = f"k{configuration['k']}_power{configuration['distance_power']:g}".replace(".", "_")
    return export_experimental_submission(
        project_root, output, candidate,
        "output/experiments/phishing_refinement/submission_knn_k21_power2_5.csv",
        "efd4480bf663cb67d4c8a10b8c48851a7ccbe9cf37839a3d6d8388d171378f69", stem,
    )


def export_experimental_submission(project_root: Path, output: Path, candidate: Candidate, reference_relative_path: str, expected_reference_hash: str, filename_stem: str) -> Path:
    # Latih dan simpan submission kandidat eksperimen.
    if not filename_stem or not all(character.isalnum() or character == "_" for character in filename_stem):
        raise ValueError(f"Experimental output stem must be a safe filename: {filename_stem!r}.")
    source: Path = project_root / "src" / "dataset" / "klasifikasi_phishing"
    reference: Path = project_root / reference_relative_path
    reference_hash: str = hashlib.sha256(reference.read_bytes()).hexdigest()
    if reference_hash != expected_reference_hash:
        raise ValueError(f"Reference CSV changed: path={reference}, expected_sha256={expected_reference_hash}.")
    training: pd.DataFrame = pd.read_csv(source / "train.csv", dtype={"id": str})
    test: pd.DataFrame = pd.read_csv(source / "test.csv", dtype={"id": str})
    template: pd.DataFrame = pd.read_csv(source / "sample_submission.csv", dtype={"id": str})
    if training["id"].isna().any() or not training["id"].is_unique or training["target"].isna().any() or set(training["target"].unique()) != {0, 1}:
        raise ValueError("Training requires unique nonmissing IDs and complete binary labels.")
    columns: list[str] = [str(column) for column in training.columns if column not in {"id", "target"}]
    if len(columns) != 81 or set(test.columns) != {"id", *columns}:
        raise ValueError("Experimental export requires the original 81-feature training/test schema.")
    if list(template.columns) != ["id", "target"] or test["id"].isna().any() or not test["id"].is_unique or not test["id"].equals(template["id"]):
        raise ValueError("Test IDs and sample submission order/schema must match exactly.")
    labels: IntArray = training["target"].to_numpy(dtype=np.int64)
    bundle: AuditBundle = fit_audit_bundle(training[columns], labels, candidate["configuration"])
    probabilities: FloatArray = predict_audit_bundle(bundle, test[columns])
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Experimental submission must contain finite probabilities in [0,1].")
    numerical: FloatArray = predict_candidates(training[columns], labels, test[columns], (candidate,))[:, 0]
    np.testing.assert_allclose(numerical, probabilities, rtol=1e-10, atol=1e-12)
    output.mkdir(parents=True, exist_ok=True)
    bundle_path: Path = output / f"final_bundle_{filename_stem}.pkl"
    submission_path: Path = output / f"submission_knn_{filename_stem}.csv"
    save_model(bundle, bundle_path)
    reloaded: AuditBundle = cast(AuditBundle, load_model(bundle_path))
    np.testing.assert_array_equal(predict_audit_bundle(reloaded, test[columns].head(12)), probabilities[:12])
    pd.DataFrame({"id": test["id"], "target": probabilities}).to_csv(submission_path, index=False, float_format="%.17g")
    exported: pd.DataFrame = pd.read_csv(submission_path, dtype={"id": str})
    pd.testing.assert_series_equal(exported["id"], template["id"])
    np.testing.assert_allclose(exported["target"], probabilities, rtol=1e-12, atol=1e-15)
    if hashlib.sha256(reference.read_bytes()).hexdigest() != reference_hash:
        raise ValueError("The reference Kaggle CSV was unexpectedly modified.")
    pd.testing.assert_frame_equal(training, pd.read_csv(source / "train.csv", dtype={"id": str}))
    pd.testing.assert_frame_equal(test, pd.read_csv(source / "test.csv", dtype={"id": str}))
    (output / f"submission_{filename_stem}.json").write_text(json.dumps({
        "candidate": candidate, "user_requested_experimental_export": True,
        "export_type": "experimental; automatic one-SE decision remains separate",
        "rows": len(exported), "source_features": len(columns),
        "submission_sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest(),
        "reference_submission_sha256": reference_hash,
        "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")},
    }, indent=2), encoding="utf-8")
    print("PASS: 3,409 probabilities, full math/scratch parity, save/load, CSV roundtrip and reference preservation.", flush=True)
    print("Experimental submission:", submission_path, flush=True)
    return submission_path


def run_generalization(project_root: Path, output: Path) -> pd.DataFrame:
    # Jalankan nested CV dan evaluasi model pilihan.
    source: Path = project_root / "src" / "dataset" / "klasifikasi_phishing"
    # Provenance of the earlier Kaggle file; reproduction needs only raw CSVs.
    original_digest: str = "ca7ea54f84f3958802786f63f5b3653a5e986bf49fbd95a0fc38e673109ea245"
    raw: pd.DataFrame = pd.read_csv(source / "train.csv", dtype={"id": str})
    if raw["id"].isna().any() or not raw["id"].is_unique or raw["target"].isna().any() or set(raw["target"].unique()) != {0, 1}:
        raise ValueError("Training IDs must be complete/unique and targets complete binary labels.")
    columns: list[str] = [str(column) for column in raw.columns if column not in {"id", "target"}]
    if len(columns) != 81:
        raise ValueError(f"Expected 81 source features, found {len(columns)}.")
    training: pd.DataFrame
    historical: pd.DataFrame
    training, historical = train_test_split(raw, test_size=0.2, random_state=42, stratify=raw["target"])
    features: pd.DataFrame = training[columns]
    labels: IntArray = training["target"].to_numpy(dtype=np.int64)
    candidates: tuple[Candidate, ...] = fixed_candidates()
    lookup: dict[str, Candidate] = {candidate["name"]: candidate for candidate in candidates}
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_plan.json").write_text(json.dumps({
        "candidates": candidates, "outer_folds": 5, "inner_folds": 3, "outer_seed": 20261130,
        "final_selection_folds": 5, "final_selection_seed": 20261201,
        "selection_rule": "best mean minus best fold SD/sqrt(folds), then predefined simplicity rank",
        "historical_holdout_is_not_blind": True, "candidate_pool_previously_explored": True,
        "train_sha256": hashlib.sha256((source / "train.csv").read_bytes()).hexdigest(),
        "original_submission_sha256": original_digest,
        "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")},
    }, indent=2), encoding="utf-8")
    outer_partitions: tuple[Partition, ...] = make_partitions(features, labels, 5, 20261130)
    outer_predictions: FloatArray = np.full((len(features), len(candidates) + 1), np.nan)
    nested_records: list[dict[str, str | float | int]] = []
    inner_records: list[pd.DataFrame] = []
    for outer_fold, partition in enumerate(outer_partitions, start=1):
        inner_features: pd.DataFrame = features.iloc[partition["fit"]]
        inner_labels: IntArray = labels[partition["fit"]]
        inner: CrossValidation = evaluate_folds(inner_features, inner_labels, candidates, make_partitions(inner_features, inner_labels, 3, 20261130 + outer_fold))
        selection: Selection = choose_conservatively(inner["summary"])
        inner_records = [*inner_records, inner["summary"].assign(outer_fold=outer_fold)]
        probabilities: FloatArray = predict_candidates(inner_features, inner_labels, features.iloc[partition["score"]], candidates)
        selected_index: int = next(index for index, candidate in enumerate(candidates) if candidate["name"] == selection["candidate"])
        outer_predictions[partition["score"], :len(candidates)] = probabilities
        outer_predictions[partition["score"], -1] = probabilities[:, selected_index]
        for index, name in enumerate([candidate["name"] for candidate in candidates] + ["nested_selection"]):
            nested_records = [*nested_records, {
                "outer_fold": outer_fold, "candidate": name, "selected_by_inner_cv": selection["candidate"],
                "roc_auc": float(roc_auc_score(labels[partition["score"]], outer_predictions[partition["score"], index])),
                "inner_best_mean": selection["best_mean"], "inner_best_se": selection["best_se"],
            }]
        print(f"Nested outer fold={outer_fold}/5 selected={selection['candidate']}", flush=True)
    if not np.isfinite(outer_predictions).all():
        raise ValueError("Outer CV did not produce complete out-of-fold predictions.")
    nested_folds: pd.DataFrame = pd.DataFrame(nested_records)
    nested_folds.to_csv(output / "nested_folds.csv", index=False)
    pd.concat(inner_records, ignore_index=True).to_csv(output / "inner_selection_summaries.csv", index=False)
    nested_summary: pd.DataFrame = nested_folds.groupby("candidate", sort=False).agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std")).reset_index()
    nested_summary.to_csv(output / "nested_summary.csv", index=False)
    oof: pd.DataFrame = training[["id", "target"]].copy()
    for index, name in enumerate([candidate["name"] for candidate in candidates] + ["nested_selection"]):
        oof = oof.assign(**{name: outer_predictions[:, index]})
    oof.to_csv(output / "outer_oof_predictions.csv", index=False)
    final_cv: CrossValidation = evaluate_folds(features, labels, candidates, make_partitions(features, labels, 5, 20261201))
    final_selection: Selection = choose_conservatively(final_cv["summary"])
    selected: Candidate = lookup[final_selection["candidate"]]
    final_cv["folds"].to_csv(output / "final_selection_folds.csv", index=False)
    final_cv["summary"].assign(eligible=lambda table: table["roc_auc_mean"].ge(final_selection["eligibility_threshold"])).to_csv(output / "final_selection_summary.csv", index=False)
    (output / "selected_configuration.json").write_text(json.dumps({"candidate": selected, "selection": final_selection}, indent=2), encoding="utf-8")
    # All decisions are now locked before opening the historical holdout.
    metrics: list[Performance] = []
    parity: list[dict[str, str | float]] = []
    diagnostics: list[Performance] = []
    holdout_predictions: pd.DataFrame = historical[["id", "target"]].copy()
    actual: IntArray = historical["target"].to_numpy(dtype=np.int64)
    for name, candidate in (("reference_098265", candidates[0]), ("selected_conservative", selected)):
        bundle: AuditBundle = fit_audit_bundle(features, labels, candidate["configuration"])
        probabilities: FloatArray = predict_audit_bundle(bundle, historical[columns])
        metrics = [*metrics, measure(actual, probabilities, name)]
        holdout_predictions = holdout_predictions.assign(**{name: probabilities})
        save_model(bundle, output / f"{name}_evaluation_bundle.pkl")
        reloaded: AuditBundle = cast(AuditBundle, load_model(output / f"{name}_evaluation_bundle.pkl"))
        np.testing.assert_array_equal(predict_audit_bundle(reloaded, historical[columns].head(12)), probabilities[:12])
        transformed: FloatArray = transform_audit_features(historical[columns], bundle["preprocessing"])
        numerical: FloatArray = predict_candidates(features, labels, historical[columns], (candidate,))[:, 0]
        np.testing.assert_allclose(numerical, probabilities, rtol=1e-10, atol=1e-12)
        comparison: KNeighborsClassifier = KNeighborsClassifier(n_neighbors=candidate["configuration"]["k"], weights={1.0: "distance", 2.0: inverse_square_weights}[candidate["configuration"]["distance_power"]], metric="manhattan", algorithm="brute", n_jobs=1).fit(bundle["model"].X_train, labels)
        sklearn_probabilities: FloatArray = comparison.predict_proba(transformed)[:, 1]
        np.testing.assert_allclose(sklearn_probabilities, probabilities, rtol=1e-10, atol=1e-12)
        parity = [*parity, {"model": name, "maximum_probability_difference": float(np.abs(sklearn_probabilities - probabilities).max()), "sklearn_roc_auc": float(roc_auc_score(actual, sklearn_probabilities))}]
        diagnostics = [*diagnostics, measure(labels, self_excluded_training(bundle), name)]
    historical_scores: pd.DataFrame = pd.DataFrame(metrics)
    historical_scores.to_csv(output / "historical_validation_comparison.csv", index=False)
    holdout_predictions.to_csv(output / "historical_validation_predictions.csv", index=False)
    pd.DataFrame(parity).to_csv(output / "sklearn_parity.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "self_excluded_training_diagnostic.csv", index=False)
    np.testing.assert_allclose(metrics[0]["roc_auc"], 0.983659785650177, rtol=0, atol=1e-12)
    figure: Figure
    axis: Axes
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for name in nested_summary["candidate"]:
        values: pd.DataFrame = nested_folds.loc[nested_folds["candidate"].eq(name)]
        axis.plot(values["outer_fold"], values["roc_auc"], marker="o", label=name)
    axis.set(xlabel="Outer fold", ylabel="ROC-AUC", title="Fixed candidates and inner-CV selection on outer folds")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "nested_cv.png", dpi=150)
    plt.close(figure)
    test: pd.DataFrame = pd.read_csv(source / "test.csv", dtype={"id": str})
    template: pd.DataFrame = pd.read_csv(source / "sample_submission.csv", dtype={"id": str})
    if list(template.columns) != ["id", "target"] or test["id"].isna().any() or not test["id"].is_unique or not test["id"].equals(template["id"]):
        raise ValueError("Test IDs and sample submission order/schema must match exactly.")
    final_bundle: AuditBundle = fit_audit_bundle(raw[columns], raw["target"].to_numpy(dtype=np.int64), selected["configuration"])
    save_model(final_bundle, output / "final_bundle.pkl")
    final_probabilities: FloatArray = predict_audit_bundle(final_bundle, test.drop(columns="id"))
    if not np.isfinite(final_probabilities).all() or np.any((final_probabilities < 0) | (final_probabilities > 1)):
        raise ValueError("Final scratch predictions must be finite probabilities in [0,1].")
    submission: pd.DataFrame = pd.DataFrame({"id": test["id"], "target": final_probabilities})
    submission.to_csv(output / "submission_knn_conservative.csv", index=False, float_format="%.17g")
    reloaded_final: AuditBundle = cast(AuditBundle, load_model(output / "final_bundle.pkl"))
    np.testing.assert_array_equal(predict_audit_bundle(reloaded_final, test[columns].head(12)), final_probabilities[:12])
    exported: pd.DataFrame = pd.read_csv(output / "submission_knn_conservative.csv", dtype={"id": str})
    pd.testing.assert_series_equal(exported["id"], template["id"])
    np.testing.assert_allclose(exported["target"], final_probabilities, rtol=1e-12, atol=1e-15)
    pd.testing.assert_frame_equal(raw, pd.read_csv(source / "train.csv", dtype={"id": str}))
    pd.testing.assert_frame_equal(test, pd.read_csv(source / "test.csv", dtype={"id": str}))
    (output / "reproducibility.json").write_text(json.dumps({"submission_sha256": hashlib.sha256((output / "submission_knn_conservative.csv").read_bytes()).hexdigest(), "original_submission_sha256": original_digest, "rows": len(submission), "selected_candidate": selected["name"]}, indent=2), encoding="utf-8")
    print("Final one-SE selection:", selected, flush=True)
    print(nested_summary.to_string(index=False), flush=True)
    print(historical_scores.to_string(index=False), flush=True)
    print("PASS: math-only neighbor selection, scratch/sklearn parity, save/load, source preservation and submission format.", flush=True)
    return historical_scores


if __name__ == "__main__":
    root: Path = Path(__file__).resolve().parents[2]
    run_generalization(root, root / "output" / "experiments" / "phishing_generalization")
