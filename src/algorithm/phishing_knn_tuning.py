# Uji parameter dan preprocessing KNN.

import json
from pathlib import Path
from time import perf_counter
from typing import Literal, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from knn import KNN
from utils import load_model, save_model


Representation = Literal["standard", "log_standard", "quantile_uniform", "quantile_normal"]
Metric = Literal["euclidean", "manhattan"]
Weighting = Literal["uniform", "distance"]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

BINARY_COLUMNS: tuple[str, ...] = (
    "alamat_ip", "token_https", "domain_punycode", "port_nonstandar",
    "tld_di_path", "tld_di_subdomain", "subdomain_abnormal", "awalan_akhiran",
    "domain_acak", "layanan_pemendek", "ekstensi_path", "domain_di_merek",
    "merek_di_subdomain", "merek_di_path", "tld_mencurigakan", "laporan_statistik",
    "formulir_login", "favicon_eksternal", "penggunaan_iframe", "jendela_popup",
    "event_onmouseover", "klik_kanan", "judul_kosong", "domain_di_judul",
    "domain_dengan_copyright", "domain_terdaftar_whois", "catatan_dns", "indeks_google",
)


class Configuration(TypedDict):
    representation: Representation
    feature_count: int
    metric: Metric
    k: int
    weights: Weighting


class Preprocessing(TypedDict):
    columns: tuple[str, ...]
    selected: tuple[str, ...]
    fill_values: pd.Series
    ranking: pd.DataFrame
    representation: Representation
    transformer: StandardScaler | QuantileTransformer


class ModelBundle(TypedDict):
    configuration: Configuration
    preprocessing: Preprocessing
    model: KNN


class FoldScore(Configuration):
    fold: int
    roc_auc: float
    accuracy: float
    f1_macro: float


def clean_features(frame: pd.DataFrame) -> pd.DataFrame:
    # Bersihkan nilai negatif dan kode biner yang tidak valid.
    if {"id", "target"}.intersection(frame.columns):
        raise ValueError("Pass feature columns only: id and target cannot enter KNN.")
    numeric: pd.DataFrame = frame.apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError("Phishing features contain infinity; inspect the source CSV.")
    nonnegative: pd.DataFrame = numeric.where(numeric.ge(0))
    binary: list[str] = [column for column in BINARY_COLUMNS if column in frame.columns]
    return nonnegative.assign(**{
        column: nonnegative[column].where(nonnegative[column].isin([0, 1]))
        for column in binary
    })


def binary_entropy(positives: FloatArray, totals: FloatArray) -> FloatArray:
    # Hitung entropy untuk dua kelas.
    probabilities: FloatArray = positives / totals
    complement: FloatArray = 1.0 - probabilities
    return -(
        probabilities * np.log2(np.clip(probabilities, np.finfo(float).tiny, 1.0))
        + complement * np.log2(np.clip(complement, np.finfo(float).tiny, 1.0))
    )


def rank_information_gain(features: pd.DataFrame, labels: IntArray) -> pd.DataFrame:
    # Ranking fitur pakai information gain ([3], hlm. 26; [21], bagian 4.2).
    # Sumber: https://arxiv.org/html/2004.04523v2
    if len(features) != len(labels) or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Feature rows must align with complete binary training labels.")
    size: int = len(labels)
    sizes: FloatArray = np.arange(1, size, dtype=float)
    parent: float = float(binary_entropy(np.array([labels.sum()], dtype=float), np.array([size], dtype=float))[0])
    records: list[dict[str, str | float | int]] = []
    for order, column in enumerate(features.columns):
        values: FloatArray = features[column].to_numpy(dtype=float)
        indices: IntArray = np.argsort(values, kind="stable")
        cumulative: FloatArray = np.cumsum(labels[indices], dtype=float)[:-1]
        eligible: NDArray[np.bool_] = (values[indices][:-1] < values[indices][1:]) & (sizes >= 5) & (size - sizes >= 5)
        gains: FloatArray = parent - (
            sizes * binary_entropy(cumulative, sizes)
            + (size - sizes) * binary_entropy(float(labels.sum()) - cumulative, size - sizes)
        ) / size
        gain: float = float(gains[eligible].max()) if eligible.any() else 0.0
        records = [*records, {"feature": str(column), "information_gain": gain, "original_order": order}]
    return pd.DataFrame(records).sort_values(
        ["information_gain", "original_order"], ascending=[False, True], kind="stable",
    ).reset_index(drop=True)


def representation_values(features: pd.DataFrame, representation: Representation) -> FloatArray:
    # Ubah nilai fitur sesuai representasi yang dipilih.
    values: FloatArray = features.to_numpy(dtype=float, copy=True)
    return np.log1p(values) if representation == "log_standard" else values


def fit_preprocessing(features: pd.DataFrame, labels: IntArray, representation: Representation, feature_count: int) -> Preprocessing:
    # Pelajari imputasi, seleksi fitur, dan scaling dari training.
    cleaned: pd.DataFrame = clean_features(features)
    if feature_count < 1 or feature_count > features.shape[1]:
        raise ValueError(f"feature_count={feature_count} outside [1, {features.shape[1]}].")
    fill_values: pd.Series = cleaned.median()
    for column in cleaned.columns.intersection(BINARY_COLUMNS):
        modes: pd.Series = cleaned[column].mode()
        if modes.empty:
            raise ValueError(f"Training feature {column!r} has no observed binary values.")
        fill_values = fill_values.copy()
        fill_values.loc[column] = float(modes.iloc[0])
    if fill_values.isna().any():
        raise ValueError(f"Training features are entirely missing: {fill_values.index[fill_values.isna()].tolist()}.")
    filled: pd.DataFrame = cleaned.fillna(fill_values)
    ranking: pd.DataFrame = rank_information_gain(filled, labels)
    chosen: set[str] = set(ranking.head(feature_count)["feature"])
    selected: tuple[str, ...] = tuple(str(column) for column in filled.columns if column in chosen)
    matrix: FloatArray = representation_values(filled.loc[:, list(selected)], representation)
    transformer: StandardScaler | QuantileTransformer
    if representation in {"standard", "log_standard"}:
        transformer = StandardScaler(copy=True)
    else:
        transformer = QuantileTransformer(
            n_quantiles=min(256, len(filled)),
            output_distribution="uniform" if representation == "quantile_uniform" else "normal",
            subsample=None, random_state=42, copy=True,
        )
    transformer.fit(matrix)
    return {
        "columns": tuple(str(column) for column in features.columns), "selected": selected,
        "fill_values": fill_values, "ranking": ranking, "representation": representation,
        "transformer": transformer,
    }


def transform_features(features: pd.DataFrame, parameters: Preprocessing) -> FloatArray:
    # Terapkan preprocessing yang sudah dipelajari.
    if set(features.columns) != set(parameters["columns"]):
        raise ValueError("Feature schema differs from the fitted training schema.")
    filled: pd.DataFrame = clean_features(features.loc[:, list(parameters["columns"])]).fillna(parameters["fill_values"])
    values: FloatArray = representation_values(filled.loc[:, list(parameters["selected"])], parameters["representation"])
    transformed: FloatArray = np.asarray(parameters["transformer"].transform(values), dtype=float)
    if not np.isfinite(transformed).all():
        raise ValueError("Transformed KNN features contain non-finite values.")
    return transformed


def neighbor_probabilities(distances: FloatArray, neighbor_labels: IntArray, weighting: Weighting) -> FloatArray:
    # Hitung probabilitas dari voting tetangga.
    if weighting == "uniform":
        return neighbor_labels.mean(axis=1)
    exact: NDArray[np.bool_] = distances == 0
    weights: FloatArray = np.divide(1.0, distances, out=np.zeros_like(distances), where=~exact)
    selected_weights: FloatArray = np.where(exact.any(axis=1, keepdims=True), exact.astype(float), weights)
    return (selected_weights * neighbor_labels).sum(axis=1) / selected_weights.sum(axis=1)


def configuration_from_row(row: pd.Series) -> Configuration:
    # Baca konfigurasi dari baris hasil CV.
    return {
        "representation": cast(Representation, str(row["representation"])),
        "feature_count": int(row["feature_count"]), "metric": cast(Metric, str(row["metric"])),
        "k": int(row["k"]), "weights": cast(Weighting, str(row["weights"])),
    }


def cross_validate(features: pd.DataFrame, labels: IntArray, output: Path) -> pd.DataFrame:
    # Bandingkan konfigurasi pada tiga fold yang sama.
    representations: tuple[Representation, ...] = ("standard", "log_standard", "quantile_uniform", "quantile_normal")
    feature_counts: tuple[int, ...] = (10, 15, 20, 30, features.shape[1])
    metrics: tuple[Metric, ...] = ("euclidean", "manhattan")
    neighbors: tuple[int, ...] = (5, 11, 21, 31, 51, 81, 121)
    weightings: tuple[Weighting, ...] = ("uniform", "distance")
    splitter: StratifiedKFold = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    records: list[FoldScore] = []
    for fold, (fit_indices, score_indices) in enumerate(splitter.split(features, labels), start=1):
        for representation in representations:
            for feature_count in feature_counts:
                parameters: Preprocessing = fit_preprocessing(features.iloc[fit_indices], labels[fit_indices], representation, feature_count)
                fitted: FloatArray = transform_features(features.iloc[fit_indices], parameters)
                scored: FloatArray = transform_features(features.iloc[score_indices], parameters)
                for metric in metrics:
                    search: NearestNeighbors = NearestNeighbors(n_neighbors=max(neighbors), metric=metric, algorithm="brute", n_jobs=1).fit(fitted)
                    distances: FloatArray
                    indices: IntArray
                    distances, indices = search.kneighbors(scored)
                    neighbor_labels: IntArray = labels[fit_indices][indices]
                    for k in neighbors:
                        for weighting in weightings:
                            probabilities: FloatArray = neighbor_probabilities(distances[:, :k], neighbor_labels[:, :k], weighting)
                            predicted: IntArray = (probabilities > 0.5).astype(np.int64)
                            records = [*records, {
                                "representation": representation, "feature_count": feature_count,
                                "metric": metric, "k": k, "weights": weighting, "fold": fold,
                                "roc_auc": float(roc_auc_score(labels[score_indices], probabilities)),
                                "accuracy": float(accuracy_score(labels[score_indices], predicted)),
                                "f1_macro": float(f1_score(labels[score_indices], predicted, average="macro")),
                            }]
            print(f"CV fold={fold} representation={representation} complete", flush=True)
    scores: pd.DataFrame = pd.DataFrame(records)
    scores.to_csv(output / "cv_folds.csv", index=False)
    summary: pd.DataFrame = scores.groupby(["representation", "feature_count", "metric", "k", "weights"], sort=False).agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
        accuracy_mean=("accuracy", "mean"), f1_macro_mean=("f1_macro", "mean"),
    ).reset_index().sort_values(
        ["roc_auc_mean", "roc_auc_std", "feature_count", "k", "representation", "metric", "weights"],
        ascending=[False, True, True, True, True, True, True], kind="stable",
    ).reset_index(drop=True)
    summary.to_csv(output / "cv_summary.csv", index=False)
    return summary


def fit_bundle(features: pd.DataFrame, labels: IntArray, configuration: Configuration) -> ModelBundle:
    # Latih preprocessing dan KNN, lalu simpan parameternya.
    preprocessing: Preprocessing = fit_preprocessing(features, labels, configuration["representation"], configuration["feature_count"])
    model: KNN = KNN(
        n_neighbors=configuration["k"], weighted=configuration["weights"] == "distance",
        metric=configuration["metric"], p=2,
    ).fit(transform_features(features, preprocessing), labels.copy())
    return {"configuration": configuration.copy(), "preprocessing": preprocessing, "model": model}


def predict_bundle(bundle: ModelBundle, features: pd.DataFrame) -> FloatArray:
    # Prediksi probabilitas phishing dari model yang sudah dilatih.
    positive: int = int(np.flatnonzero(bundle["model"].classes == 1)[0])
    return np.asarray(bundle["model"].pred_prob(transform_features(features, bundle["preprocessing"]))[:, positive], dtype=float)


def run_experiment(project_root: Path, output: Path) -> pd.DataFrame:
    # Jalankan CV, evaluasi model pilihan, lalu buat submission.
    start: float = perf_counter()
    directory: Path = project_root / "src" / "dataset" / "klasifikasi_phishing"
    training: pd.DataFrame = pd.read_csv(directory / "train.csv", dtype={"id": str})
    if training["id"].isna().any() or not training["id"].is_unique or training["target"].isna().any() or set(training["target"].unique()) != {0, 1}:
        raise ValueError("Training requires unique nonmissing IDs and complete binary labels.")
    columns: list[str] = [str(column) for column in training.columns if column not in {"id", "target"}]
    fit_rows: pd.DataFrame
    validation_rows: pd.DataFrame
    fit_rows, validation_rows = train_test_split(training, test_size=0.2, random_state=42, stratify=training["target"])
    output.mkdir(parents=True, exist_ok=True)
    pd.concat([fit_rows[["id", "target"]].assign(split="training"), validation_rows[["id", "target"]].assign(split="validation")]).to_csv(output / "split_membership.csv", index=False)
    summary: pd.DataFrame = cross_validate(fit_rows[columns], fit_rows["target"].to_numpy(dtype=np.int64), output)
    selected: Configuration = configuration_from_row(summary.iloc[0])
    # Konfigurasi dari eksperimen sebelumnya.
    baseline: Configuration = {
        "representation": "standard", "feature_count": 15,
        "metric": "euclidean", "k": 21, "weights": "distance",
    }
    (output / "selected_configuration.json").write_text(json.dumps({"baseline": baseline, "selected": selected}, indent=2), encoding="utf-8")
    print("Selected from CV:", selected, flush=True)
    metrics: list[dict[str, str | float | int]] = []
    predictions: pd.DataFrame = validation_rows[["id", "target"]].copy()
    evaluation_bundles: dict[str, ModelBundle] = {}
    for name, configuration in (("baseline", baseline), ("selected", selected)):
        bundle: ModelBundle = fit_bundle(fit_rows[columns], fit_rows["target"].to_numpy(dtype=np.int64), configuration)
        probabilities: FloatArray = predict_bundle(bundle, validation_rows[columns])
        predicted: IntArray = (probabilities > 0.5).astype(np.int64)
        actual: IntArray = validation_rows["target"].to_numpy(dtype=np.int64)
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
        metrics = [*metrics, {
            "model": name, "roc_auc": float(roc_auc_score(actual, probabilities)),
            "accuracy": float(accuracy_score(actual, predicted)),
            "f1_macro": float(f1_score(actual, predicted, average="macro")),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }]
        predictions = predictions.assign(**{f"{name}_probability": probabilities, f"{name}_predicted": predicted})
        evaluation_bundles = {**evaluation_bundles, name: bundle}
        save_model(bundle, output / f"{name}_evaluation_bundle.pkl")
        loaded: ModelBundle = cast(ModelBundle, load_model(output / f"{name}_evaluation_bundle.pkl"))
        np.testing.assert_array_equal(predict_bundle(loaded, validation_rows[columns]), probabilities)
        bundle["preprocessing"]["ranking"].assign(selected=lambda table: table["feature"].isin(bundle["preprocessing"]["selected"])).to_csv(output / f"{name}_training_feature_ranking.csv", index=False)
    comparison: pd.DataFrame = pd.DataFrame(metrics)
    comparison.to_csv(output / "validation_comparison.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv", index=False)
    predictions.loc[predictions["selected_predicted"].ne(predictions["target"])].to_csv(output / "validation_errors.csv", index=False)
    # Cek hasil pencarian batch dan prediksi scratch.
    for name, bundle in evaluation_bundles.items():
        transformed: FloatArray = transform_features(validation_rows[columns], bundle["preprocessing"])
        search: NearestNeighbors = NearestNeighbors(n_neighbors=bundle["configuration"]["k"], metric=bundle["configuration"]["metric"], algorithm="brute", n_jobs=1).fit(bundle["model"].X_train)
        distances, indices = search.kneighbors(transformed)
        accelerated: FloatArray = neighbor_probabilities(distances, bundle["model"].y_train[indices], bundle["configuration"]["weights"])
        np.testing.assert_allclose(accelerated, predictions[f"{name}_probability"], rtol=1e-10, atol=1e-12)
    # Bandingkan pada fold yang sama.
    fold_scores: pd.DataFrame = pd.read_csv(output / "cv_folds.csv")
    paired: pd.DataFrame = pd.DataFrame({"fold": [1, 2, 3]})
    for name, configuration in (("baseline", baseline), ("selected", selected)):
        mask: pd.Series = pd.Series(True, index=fold_scores.index)
        for key, value in configuration.items():
            mask = mask & fold_scores[key].eq(value)
        paired = paired.merge(fold_scores.loc[mask, ["fold", "roc_auc"]].rename(columns={"roc_auc": name}), on="fold", validate="one_to_one")
    paired.assign(delta=lambda table: table["selected"] - table["baseline"]).to_csv(output / "paired_cv_comparison.csv", index=False)
    best_per_recipe: pd.DataFrame = summary.drop_duplicates("representation")
    best_per_recipe.to_csv(output / "cv_best_per_representation.csv", index=False)
    # Pakai k dan bobot yang sama untuk membandingkan fitur.
    ablation: pd.DataFrame = summary.loc[
        summary["k"].eq(21) & summary["weights"].eq("distance")
        & summary["feature_count"].isin([15, len(columns)])
        & summary["representation"].isin(["standard", "quantile_uniform"])
    ].copy()
    baseline_cv: float = float(ablation.loc[
        ablation["feature_count"].eq(15) & ablation["representation"].eq("standard")
        & ablation["metric"].eq("euclidean"), "roc_auc_mean",
    ].iloc[0])
    ablation.assign(delta_vs_baseline=ablation["roc_auc_mean"] - baseline_cv).to_csv(output / "cv_controlled_ablation.csv", index=False)
    figure: Figure
    axis: Axes
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.errorbar(best_per_recipe["roc_auc_mean"], np.arange(len(best_per_recipe)), xerr=best_per_recipe["roc_auc_std"], fmt="o", capsize=4)
    axis.set_yticks(np.arange(len(best_per_recipe)), labels=best_per_recipe["representation"])
    axis.set(xlabel="Training CV ROC-AUC (mean and fold SD)", title="Phishing KNN: best settings per representation")
    axis.invert_yaxis()
    figure.tight_layout()
    figure.savefig(output / "cv_comparison.png", dpi=150)
    plt.close(figure)
    test: pd.DataFrame = pd.read_csv(directory / "test.csv", dtype={"id": str})
    template: pd.DataFrame = pd.read_csv(directory / "sample_submission.csv", dtype={"id": str})
    if list(template.columns) != ["id", "target"] or test["id"].isna().any() or not test["id"].is_unique or not test["id"].equals(template["id"]):
        raise ValueError("Test IDs must be complete, unique and match sample submission order.")
    final_bundle: ModelBundle = fit_bundle(training[columns], training["target"].to_numpy(dtype=np.int64), selected)
    save_model(final_bundle, output / "final_bundle.pkl")
    loaded_final: ModelBundle = cast(ModelBundle, load_model(output / "final_bundle.pkl"))
    test_probabilities: FloatArray = predict_bundle(loaded_final, test.drop(columns="id"))
    if not np.isfinite(test_probabilities).all() or np.any((test_probabilities < 0) | (test_probabilities > 1)):
        raise ValueError("Submission contains invalid probabilities.")
    submission: pd.DataFrame = pd.DataFrame({"id": test["id"], "target": test_probabilities})
    submission.to_csv(output / "submission_knn_tuned.csv", index=False, float_format="%.17g")
    saved: pd.DataFrame = pd.read_csv(output / "submission_knn_tuned.csv", dtype={"id": str})
    np.testing.assert_allclose(saved["target"], test_probabilities, rtol=1e-12, atol=1e-15)
    pd.testing.assert_series_equal(saved["id"], template["id"])
    final_bundle["preprocessing"]["ranking"].assign(selected=lambda table: table["feature"].isin(final_bundle["preprocessing"]["selected"])).to_csv(output / "final_feature_ranking.csv", index=False)
    pd.testing.assert_frame_equal(training, pd.read_csv(directory / "train.csv", dtype={"id": str}))
    pd.testing.assert_frame_equal(test, pd.read_csv(directory / "test.csv", dtype={"id": str}))
    print(comparison.to_string(index=False), flush=True)
    print(f"Finished in {perf_counter() - start:.1f}s; submission rows={len(submission)}; output={output}", flush=True)
    return comparison


if __name__ == "__main__":
    root: Path = Path(__file__).resolve().parents[2]
    run_experiment(root, root / "output" / "experiments" / "knn_tuning")
