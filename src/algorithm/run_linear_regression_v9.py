"""Train and export a single player-rating regression with batch gradient descent."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from . import run_linear_regression_refined as v3
from . import run_linear_regression_v6 as v6
from . import run_linear_regression_v7 as v7
from .linear_regression import LinearRegressionGD
from .run_linear_regression import DATA_DIR, MAX_ITER, ROOT, _fit_preprocessing, _matrix, _score, _validate_submission
from .utils import data_cleaning_bola, fit_bola_transformation, load_model, save_model, transform_bola_features


OUTPUT_PATH = ROOT / "src" / "kaggle_submission" / "submission_linear_regression_v9.csv"
MODEL_PATH = ROOT / "output" / "prediksi_bola_notebook" / "player_rating_v9.pkl"
FINANCIAL_COLUMNS = (v7.MARKET, v7.RELEASE)
PROFILE_COLUMNS = [
    *v3.OUTFIELD_SKILLS, "usia", "potensi", "level_liga", "gaji",
    "kaki_lemah", "gerakan_skill", "reputasi_internasional",
]
SKILL_PEERS = {
    "akselerasi": ["kecepatan_sprint"],
    "kiper_posisi": ["kiper_menyelam", "kiper_menangkap", "kiper_menendang"],
    "kiper_refleks": ["kiper_menyelam", "kiper_menangkap", "kiper_menendang"],
}


def _prepare(players):
    players = v6._financial_data(players)
    players["posisi_utama"] = v3._positions(players)
    return players


def _fit_skill_offsets(training):
    keeper = training["posisi_utama"].eq("Kiper")
    return {
        name: (training[name] - training[peers].mean(axis=1)).groupby(keeper).median()
        for name, peers in SKILL_PEERS.items()
    }


def _impute_skills(players, offsets):
    prepared = players.copy()
    keeper = players["posisi_utama"].eq("Kiper")
    for name, peers in SKILL_PEERS.items():
        estimate = players[peers].mean(axis=1) + keeper.map(offsets[name])
        prepared[name] = players[name].fillna(estimate)
    return prepared


def _fit_profiles(training, base):
    positions = training["posisi_utama"].replace(v3.MIRRORED_POSITIONS)
    observed = ~positions.isin((v3.UNKNOWN, "Kiper"))
    skills = base.loc[observed, PROFILE_COLUMNS].to_numpy(dtype=float)
    roles, codes = np.unique(positions.loc[observed], return_inverse=True)
    centers = np.stack([skills[codes == i].mean(axis=0) for i in range(len(roles))])
    deviations = skills - centers[codes]
    covariance = deviations.T @ deviations / len(deviations)
    eigenvalues, directions = np.linalg.eigh(covariance)
    projection = (directions / np.sqrt(np.maximum(eigenvalues, 0) + 0.02)) @ directions.T
    return roles, centers @ projection, projection


def _encode_position(players, base, profiles):
    positions = players["posisi_utama"]
    missing = positions.eq(v3.UNKNOWN)
    if not missing.any():
        return v3._position_weights(positions)
    roles, centers, projection = profiles
    skills = base.loc[missing, PROFILE_COLUMNS].to_numpy(dtype=float) @ projection
    distances = np.square(centers).sum(axis=1) - 2 * (skills @ centers.T)
    similarities = np.exp(-0.6 * (distances - distances.min(axis=1, keepdims=True)))
    similarities /= similarities.sum(axis=1, keepdims=True)
    encoding = pd.DataFrame(similarities, index=players.index[missing], columns=roles)
    return v3._position_weights(positions, encoding)


def _augment_training(players):
    # Synthetic masks broaden training coverage of rare missing-value patterns.
    rows = players.sample(frac=0.55, random_state=87731).copy()
    patterns = np.random.default_rng(42).integers(0, 3, len(rows))
    extra_masks = np.random.default_rng(87731).integers(0, 7, len(rows))
    rows.loc[np.isin(patterns, (0, 2)) | np.isin(extra_masks, (0, 2)), v7.MARKET] = np.nan
    rows.loc[np.isin(patterns, (1, 2)) | np.isin(extra_masks, (1, 2)), v7.RELEASE] = np.nan
    hide_position = np.random.default_rng(49877).random(len(rows)) < 0.22
    rows.loc[hide_position & rows["posisi_utama"].ne("Kiper"), "posisi_utama"] = v3.UNKNOWN
    return rows


def _availability_features(players, base):
    age, potential = base["usia"], base["potensi"]
    market = players[v7.MARKET].notna()
    release = players[v7.RELEASE].notna()
    groups = {
        "market_only": market & ~release,
        "release_only": release & ~market,
        "both": market & release,
        "no_money": ~market & ~release,
        "unknown": players["posisi_utama"].eq(v3.UNKNOWN),
    }
    features = {}
    for group, mask in groups.items():
        for column in (*FINANCIAL_COLUMNS, "gaji", "usia", "reaksi", "potensi", "level_liga"):
            value = base[column] * mask
            features[f"{group}_{column}"] = value
            features[f"{group}_{column}_age"] = value * age
            features[f"{group}_{column}_potential"] = value * potential
            if column in FINANCIAL_COLUMNS:
                for knot in (-1.5, -0.5, 0.5, 1.5):
                    features[f"{group}_{column}_{knot}"] = (base[column] - knot).clip(lower=0) * mask

    skills = {
        "attack": ["penyelesaian", "posisi_mental", "akurasi_sundulan", "kekuatan_tembakan"],
        "pass": ["umpan_pendek", "umpan_panjang", "kontrol_bola", "visi"],
        "defense": ["tekel_berdiri", "tekel_meluncur", "intersepsi", "kesadaran_menjaga"],
        "pace": ["akselerasi", "kecepatan_sprint", "kelincahan", "stamina"],
    }
    profiles = {name: base[columns].mean(axis=1) for name, columns in skills.items()}
    for name, value in profiles.items():
        features[f"{name}_2"] = value**2
        for other, other_value in profiles.items():
            if other > name:
                features[f"{name}_{other}"] = value * other_value
        for group, mask in groups.items():
            features[f"{group}_{name}"] = value * mask
            features[f"{group}_{name}_sq"] = value**2 * mask

    league = players["level_liga"].round().fillna(1) - 1
    keeper = players["posisi_utama"].eq("Kiper")
    wage = np.log(players["gaji"].astype(float))
    for column in FINANCIAL_COLUMNS:
        ratio = (np.log(players[column].astype(float)) - wage - 5).clip(-4, 4)
        features[f"{column}_wage_ratio"] = ratio
        features[f"{column}_wage_sq"] = ratio**2
        features[f"{column}_wage_age"] = ratio * age
        features[f"{column}_wage_potential"] = ratio * potential
        for knot in (-2, -1, 0, 1, 2, 3):
            hinge = (base[column] - knot).clip(lower=0) * players[column].notna()
            for name, value in (("age", age), ("age2", age**2), ("league", league), ("keeper", keeper),
                                ("potential", potential), ("reaction", base["reaksi"])):
                features[f"extra_{column}_{knot}_{name}"] = hinge * value
    return pd.DataFrame(features, index=players.index).astype(float).fillna(0)


def _features(players, base, profiles):
    positions = _encode_position(players, base, profiles)
    raw = players.assign(posisi_utama=players["posisi_utama"].replace(v3.UNKNOWN, pd.NA))
    # This feature builder is shared with V7 and only performs arithmetic on input columns.
    inherited = v7._complete_features(raw, base, positions)
    return pd.concat([inherited, _availability_features(players, base)], axis=1)


def fit(training):
    players = _prepare(training)
    offsets = _fit_skill_offsets(players)
    prepared = _impute_skills(players, offsets)
    transform = fit_bola_transformation(prepared)
    profiles = _fit_profiles(players, transform_bola_features(prepared, transform))

    masked = _augment_training(players)
    masked_columns = (*FINANCIAL_COLUMNS, "posisi_utama")
    masked_prepared = prepared.loc[masked.index].assign(**{name: masked[name] for name in masked_columns})
    players = pd.concat([players, masked], ignore_index=True)
    prepared = pd.concat([prepared, masked_prepared], ignore_index=True)
    design = _features(players, transform_bola_features(prepared, transform), profiles)
    values = design.to_numpy(dtype=float)
    deviation = values.std(axis=0)
    active = deviation > 1e-9
    columns = design.columns[active].tolist()
    values = values[:, active]
    mean = values.mean(axis=0)
    # Standardize the features, then damp very rare indicators and interactions.
    scale = np.maximum(deviation[active], 0.15)
    standardized = (values - mean) / scale
    eigenvalues, directions = np.linalg.eigh(standardized.T @ standardized / len(standardized))
    keep = eigenvalues > 0.0002
    projection = directions[:, keep] / np.sqrt(eigenvalues[keep] + 0.2)
    matrix = standardized @ projection
    model = LinearRegressionGD(penalty="l2", alpha=0.002, max_iter=3000, tol=2e-5)
    model.fit(matrix, players["target"].to_numpy(dtype=float))
    if not model.converged_:
        raise RuntimeError("Regresi batch belum mencapai toleransi gradien.")
    return {"transform": transform, "profiles": profiles, "offsets": offsets, "columns": columns,
            "mean": mean, "scale": scale, "projection": projection, "model": model}


def predict(bundle, evaluation):
    players = _prepare(evaluation)
    prepared = _impute_skills(players, bundle["offsets"])
    base = transform_bola_features(prepared, bundle["transform"])
    features = _features(players, base, bundle["profiles"])
    values = features.reindex(columns=bundle["columns"], fill_value=0.0).to_numpy(dtype=float)
    matrix = ((values - bundle["mean"]) / bundle["scale"]) @ bundle["projection"]
    estimate = bundle["model"].predict(matrix)
    # Fixed postprocessing of the one regression output for the integer rating target.
    estimate -= 0.10 * np.sin(2 * np.pi * estimate)
    potential = players["potensi"].to_numpy(dtype=float)
    older = players["usia"].ge(31).fillna(False).to_numpy(dtype=bool)
    bounded = np.minimum(estimate, potential + 1)
    bounded = np.where(older, np.maximum(bounded, potential - 1), bounded)
    return np.clip(np.where(np.isfinite(potential), bounded, estimate), 47, 91)


def cross_validate(labeled):
    models = ("L2 dasar", "V9")
    baseline, candidate = np.empty(len(labeled)), np.empty(len(labeled))
    records = []
    with threadpool_limits(limits=1, user_api="blas"):
        folds = KFold(n_splits=4, shuffle=True, random_state=v6.CV_SEED)
        for fold, (train_idx, valid_idx) in enumerate(folds.split(labeled), start=1):
            training, validation = labeled.iloc[train_idx], labeled.iloc[valid_idx]
            X, state, columns = _fit_preprocessing(training)
            model = LinearRegressionGD(penalty="l2", alpha=0.01, max_iter=MAX_ITER)
            model.fit(X, training["target"].to_numpy(dtype=float))
            baseline[valid_idx] = model.predict(_matrix(validation, state, columns))
            candidate[valid_idx] = predict(fit(training), validation)
            for name, predictions in zip(models, (baseline, candidate)):
                records.append({"fold": fold, "model": name, "n": len(validation),
                                **_score(validation["target"], predictions[valid_idx])})
    return pd.DataFrame(records), v7.group_scores(labeled, baseline, candidate, models=models)


def run(output_path=OUTPUT_PATH, *, model_path=MODEL_PATH, evaluate=False):
    training = data_cleaning_bola(DATA_DIR / "train.csv", write=False)
    test = data_cleaning_bola(DATA_DIR / "test.csv", write=False)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"id": "string"})
    if not set(training["id"]).isdisjoint(test["id"]):
        raise ValueError("ID train dan test Kaggle beririsan.")
    if evaluate:
        folds, groups = cross_validate(training)
        print(folds.round(6).to_string(index=False))
        print(groups.round(6).to_string(index=False))
    with threadpool_limits(limits=1, user_api="blas"):
        bundle = fit(training)
        save_model(bundle, model_path)
        expected = predict(bundle, test)
        prediction = predict(load_model(model_path), test)
        np.testing.assert_array_equal(prediction, expected)

    submission = pd.DataFrame({"id": test["id"], "target": prediction})
    submission = submission.set_index("id").reindex(sample["id"]).reset_index()
    _validate_submission(submission, sample, test["id"])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False, float_format="%.17g", lineterminator="\n")
    persisted = pd.read_csv(output_path, dtype={"id": "string"}, float_precision="round_trip")
    _validate_submission(persisted, sample, test["id"])
    np.testing.assert_array_equal(persisted["target"], submission["target"])
    print(f"CSV terverifikasi di {output_path} ({len(persisted):,} baris).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--evaluate", action="store_true", help="Bandingkan L2 dasar dan V9 pada empat fold.")
    args = parser.parse_args()
    run(args.output, model_path=args.model, evaluate=args.evaluate)
