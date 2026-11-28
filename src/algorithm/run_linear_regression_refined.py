"""Generate a player-rating submission with refined features and NumPy ridge regression."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .run_linear_regression import DATA_DIR, ROOT, _score, _validate_submission
from .run_linear_regression_positions import KEEPER_SKILLS, POSITION_FEATURES
from .run_linear_regression_positions import _predict as predict_v2
from .utils import data_cleaning_bola, fit_bola_transformation, transform_bola_features


OUTPUT_PATH = ROOT / "src" / "kaggle_submission" / "submission_linear_regression_v3.csv"
VALIDATION_SEED = 28112026
RATING_ALPHA = 1e-5
MONEY = ["nilai_pasar", "gaji", "klausul_pelepasan"]
SKILLS_TO_IMPUTE = ["akselerasi", "kiper_posisi", "kiper_refleks"]
OUTFIELD_SKILLS = [name for name in POSITION_FEATURES
                   if name not in {"potensi", "usia", *MONEY, *KEEPER_SKILLS}]
AGE_KNOTS = (20, 23, 25, 27, 29, 33)
MIRRORED_POSITIONS = {
    "Bek Kiri": "Bek Kanan",
    "Gelandang Kiri": "Gelandang Kanan",
    "Penyerang Sayap Kiri": "Penyerang Sayap Kanan",
}
UNKNOWN = "Tidak diketahui"


def _fit_ridge(features, target, alpha):
    """Solve the L2 objective with NumPy, leaving the intercept unpenalized."""
    X = features.to_numpy(dtype=float)
    y = target.to_numpy(dtype=float)
    mean = X.mean(axis=0)
    centered = X - mean
    gram = centered.T @ centered
    gram[np.diag_indices_from(gram)] += len(X) * alpha
    weights = np.linalg.solve(gram, centered.T @ (y - y.mean()))
    return weights, y.mean() - mean @ weights


def _impute_skills(training, evaluation, state):
    """Estimate three missing skills from observed measurements in the fitting rows."""
    prepared = training.copy(), evaluation.copy()
    base = [transform_bola_features(frame, state) for frame in prepared]
    for skill in SKILLS_TO_IMPUTE:
        observed = training[skill].dropna()
        X = base[0].loc[observed.index].drop(columns=skill)
        weights, intercept = _fit_ridge(X, observed, alpha=4 / len(observed))
        for players, transformed in zip(prepared, base):
            missing = players[skill].isna()
            predictions = transformed.loc[missing, X.columns].to_numpy(dtype=float) @ weights + intercept
            players[skill] = players[skill].astype(float)
            players.loc[missing, skill] = predictions.clip(observed.min(), observed.max())
    return prepared


def _positions(players):
    position = players["posisi_utama"]
    keeper = players[KEEPER_SKILLS].median(axis=1).gt(30)
    return position.mask(position.isna() & keeper, "Kiper").fillna(UNKNOWN)


def _outfield_probabilities(training, train_base, eval_base):
    """Estimate outfield position probabilities using linear discriminant scores."""
    positions = training["posisi_utama"]
    known = positions.notna() & positions.ne("Kiper")
    X = train_base.loc[known, OUTFIELD_SKILLS].to_numpy(dtype=float)
    labels = positions.loc[known].replace(MIRRORED_POSITIONS)
    classes, codes = np.unique(labels, return_inverse=True)
    counts = np.bincount(codes)
    means = np.stack([X[codes == i].mean(axis=0) for i in range(len(classes))])
    residual = X - means[codes]
    covariance = (residual.T @ residual) / len(X)
    covariance[np.diag_indices_from(covariance)] += 0.01
    weights = np.linalg.solve(covariance, means.T)
    intercept = np.log(counts / len(X)) - 0.5 * (means * weights.T).sum(axis=1)
    scores = eval_base[OUTFIELD_SKILLS].to_numpy(dtype=float) @ weights + intercept
    normalized = np.exp(scores - scores.max(axis=1, keepdims=True))
    return pd.DataFrame(normalized / normalized.sum(axis=1, keepdims=True),
                        columns=classes, index=eval_base.index)


def _position_weights(position, probabilities=None):
    weights = pd.get_dummies(position, dtype=float)
    if probabilities is not None:
        outfield = probabilities.copy()
        # The classifier pools mirrored roles, so split their intercept weights equally.
        for left, right in MIRRORED_POSITIONS.items():
            if right in outfield:
                outfield[right] *= 0.5
                outfield[left] = outfield[right]
        weights = weights.reindex(columns=weights.columns.union(outfield.columns), fill_value=0.0)
        weights.loc[outfield.index, :] = outfield.reindex(columns=weights.columns, fill_value=0.0)
    return weights


def _age_and_money_features(players, base):
    age = base["usia"]
    variables = base[["potensi", "reaksi", *MONEY]]
    age_splines = pd.DataFrame({
        f"usia_setelah_{k}": (players["usia"] - k).clip(lower=0).fillna(0) / 5
        for k in AGE_KNOTS
    })
    financial = {
        f"{name}_lebih_dari_{k}": (base[name] - k).clip(lower=0)
        for name in MONEY for k in (-2, -1, 0, 1, 2, 3)
    }
    for first, second in combinations(MONEY, 2):
        financial[f"{first}_kali_{second}"] = base[first] * base[second]
        financial[f"{first}_ada_{second}"] = base[first] * players[second].notna()
        financial[f"{second}_ada_{first}"] = base[second] * players[first].notna()
    for name in MONEY:
        missing = players[name].isna()
        financial[f"usia_kosong_{name}"] = age * missing
        financial[f"potensi_kosong_{name}"] = base["potensi"] * missing
        financial[f"potensi_kali_{name}"] = base["potensi"] * base[name]
        financial[f"reaksi_kali_{name}"] = base["reaksi"] * base[name]
    return pd.concat([
        base[["usia", *variables.columns]].pow(2).add_suffix("_kuadrat"),
        age.pow(3).rename("usia_kubik"),
        variables.mul(age, axis=0).add_suffix("_kali_usia"),
        variables.mul(age.pow(2), axis=0).add_suffix("_kali_usia_kuadrat"),
        age_splines,
        age_splines.mul(base["potensi"], axis=0).add_suffix("_kali_potensi"),
        age_splines.mul(base["reaksi"], axis=0).add_suffix("_kali_reaksi"),
        pd.DataFrame(financial),
    ], axis=1)


def _keeper_features(base, keeper_weight):
    skills = base[KEEPER_SKILLS]
    features = pd.concat([
        skills.pow(2).add_suffix("_kuadrat"),
        skills.mul(base["usia"], axis=0).add_suffix("_kali_usia"),
        skills.mul(base["potensi"], axis=0).add_suffix("_kali_potensi"),
        skills.mul(base["reaksi"], axis=0).add_suffix("_kali_reaksi"),
        base[["usia", "potensi", "reaksi", *MONEY]].pow(2).add_suffix("_kuadrat"),
        base[["potensi", *MONEY]].mul(base["usia"], axis=0).add_suffix("_kali_usia"),
    ], axis=1)
    return features.mul(keeper_weight, axis=0).add_prefix("khusus_kiper__")


def _features(original, base, positions):
    base = base.loc[:, ~base.columns.str.startswith("posisi_utama_")]
    missing = original.drop(columns=["id", "target"], errors="ignore").isna()
    groups = positions.rename(columns=MIRRORED_POSITIONS).T.groupby(level=0).sum().T
    skills = base[list(POSITION_FEATURES)]
    interactions = [skills.mul(weight, axis=0).add_prefix(f"{name}__")
                    for name, weight in groups.items()]
    keeper_weight = positions.get("Kiper", pd.Series(0.0, index=positions.index))
    return pd.concat([
        base, missing.astype(float).add_prefix("kosong_"), positions.add_prefix("posisi_"),
        *interactions, _age_and_money_features(original, base), _keeper_features(base, keeper_weight),
    ], axis=1)


def _predict(training, evaluation):
    state = fit_bola_transformation(training)
    train_players, eval_players = _impute_skills(training, evaluation, state)
    train_base = transform_bola_features(train_players, state)
    eval_base = transform_bola_features(eval_players, state)
    train_positions = _positions(train_players)
    eval_positions = _positions(eval_players)
    unknown = eval_positions.eq(UNKNOWN)
    probabilities = _outfield_probabilities(training, train_base, eval_base.loc[unknown])
    train_features = _features(training, train_base, _position_weights(train_positions))
    eval_features = _features(evaluation, eval_base, _position_weights(eval_positions, probabilities))
    weights, intercept = _fit_ridge(train_features, training["target"], RATING_ALPHA)
    X = eval_features.reindex(columns=train_features.columns, fill_value=0.0)
    return X.to_numpy(dtype=float) @ weights + intercept


def _evaluate(labeled):
    validation = labeled.sample(frac=0.2, random_state=VALIDATION_SEED)
    training = labeled.drop(index=validation.index)
    baseline = predict_v2(training, validation)
    candidate = _predict(training, validation)
    groups = {
        "Semua": np.ones(len(validation), dtype=bool),
        "Kiper": validation["posisi_utama"].eq("Kiper").fillna(False).to_numpy(dtype=bool),
        "Posisi kosong": validation["posisi_utama"].isna().to_numpy(dtype=bool),
    }
    records = []
    for label, mask in groups.items():
        target = validation.loc[mask, "target"]
        for model, predictions in (("V2", baseline), ("V3", candidate)):
            records.append({"kelompok": label, "model": model, "n": len(target),
                            **_score(target, predictions[mask])})
    print(pd.DataFrame(records).round(6).to_string(index=False), flush=True)


def run(output_path=OUTPUT_PATH, *, evaluate=False):
    training = data_cleaning_bola(DATA_DIR / "train.csv", write=False)
    test = data_cleaning_bola(DATA_DIR / "test.csv", write=False)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"id": "string"})
    if set(training["id"]) & set(test["id"]):
        raise ValueError("ID train dan test Kaggle beririsan.")
    with threadpool_limits(limits=1, user_api="blas"):
        if evaluate:
            _evaluate(training)
        prediction = _predict(training, test)
    submission = pd.DataFrame({"id": test["id"], "target": prediction})
    submission = submission.set_index("id").reindex(sample["id"]).reset_index()
    _validate_submission(submission, sample, test["id"])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False, float_format="%.17g", lineterminator="\n")
    saved = pd.read_csv(output_path, dtype={"id": "string"})
    _validate_submission(saved, sample, test["id"])
    np.testing.assert_allclose(saved["target"], submission["target"], rtol=1e-15, atol=0)
    print(f"CSV terverifikasi di {output_path} ({len(saved):,} baris).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--evaluate", action="store_true", help="Bandingkan V2 dan V3 pada holdout.")
    args = parser.parse_args()
    run(args.output, evaluate=args.evaluate)
