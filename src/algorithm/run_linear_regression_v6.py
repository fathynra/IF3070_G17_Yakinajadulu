"""Improve player-rating regression with additional features and group calibration."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from . import run_linear_regression_calibrated as v4
from . import run_linear_regression_refined as v3
from .run_linear_regression import ROOT, _score
from .utils import transform_bola_features


OUTPUT_PATH = ROOT / "src" / "kaggle_submission" / "submission_linear_regression_v6.csv"
CV_SEED = 91723


def _financial_data(players):
    result = players.copy()
    result[v3.MONEY] = players[v3.MONEY].where(players[v3.MONEY].gt(0))
    return result


def _impute_skills(training, evaluation, state):
    prepared = v3._impute_skills(training, evaluation, state)
    original = (training, evaluation)
    groups = [v3._positions(frame).eq("Kiper") for frame in original]
    matrices = [transform_bola_features(frame, state) for frame in original]

    for skill in ("kiper_posisi", "kiper_refleks"):
        columns = [name for name in v3.KEEPER_SKILLS if name != skill]
        columns += [*v4.ROLE_CONTEXT, "reaksi", "tinggi_cm", "berat_kg", "lompatan", "kekuatan"]
        for is_keeper in (True, False):
            observed = training[skill].notna() & groups[0].eq(is_keeper)
            if not observed.any():
                continue
            target = training.loc[observed, skill]
            weights, intercept = v3._fit_ridge(matrices[0].loc[observed, columns], target, 4 / len(target))
            for frame, players, matrix, keeper in zip(original, prepared, matrices, groups):
                missing = frame[skill].isna() & keeper.eq(is_keeper)
                players.loc[missing, skill] = matrix.loc[missing, columns].to_numpy(dtype=float) @ weights + intercept
    return prepared


def _features(players, base, positions):
    age = players["usia"].astype(float)
    potential = base["potensi"]
    keeper = positions.get("Kiper", pd.Series(0.0, index=players.index))
    reputation = players["reputasi_internasional"]
    high_reputation = reputation.ge(3)
    extra = {f"reputasi_min_{level}": reputation.ge(level) for level in (2, 3, 4, 5)}
    extra["potensi_reputasi"] = potential * high_reputation
    for year in range(17, 36):
        at_age = age.eq(year)
        extra[f"usia_{year}"] = at_age
        extra[f"potensi_usia_{year}"] = potential * at_age

    for first, second in combinations(v3.MONEY, 2):
        extra[f"kosong_bersamaan_{first}_{second}"] = players[first].isna() & players[second].isna()
    for name in v3.MONEY:
        value = base[name]
        extra[f"kiper_{name}"] = keeper * value
        extra[f"kiper_kosong_{name}"] = keeper * players[name].isna()
        extra[f"kiper_usia_{name}"] = keeper * base["usia"] * value
        extra[f"reputasi_{name}"] = high_reputation * value
        extra[f"potensi_usia_{name}"] = potential * base["usia"] * value
        for knot in (-2, -1, 0, 1, 2):
            extra[f"kiper_{name}_setelah_{knot}"] = keeper * (value - knot).clip(lower=0)

    age_terms = [base["usia"], *[(age - year).clip(lower=0) / 5 for year in (18, 22, 25, 30, 34)]]
    market = base["nilai_pasar"]
    market_terms = [market, *[(market - knot).clip(lower=0) for knot in np.arange(-2, 3, 0.5)]]
    for i, age_term in enumerate(age_terms):
        for j, market_term in enumerate(market_terms):
            extra[f"usia_nilai_pasar_{i}_{j}"] = age_term * market_term

    extra["kiper_potensi_usia"] = keeper * potential * base["usia"]
    extra["kiper_potensi"] = keeper * potential
    extra["kiper_usia"] = keeper * base["usia"]
    for year in (18, 22, 25, 28, 31, 35):
        extra[f"kiper_usia_setelah_{year}"] = keeper * (age - year).clip(lower=0) / 5
    extra["reaksi_rendah"] = (-base["reaksi"] - 1.8).clip(lower=0)
    extra["reaksi_tinggi"] = (base["reaksi"] - 1.3).clip(lower=0)
    frame = pd.DataFrame(extra, index=players.index).astype(float).fillna(0)
    return pd.concat([v3._features(players, base, positions), frame], axis=1)


def _minimum_gap(training):
    gap = training["potensi"] - training["target"]
    by_age = gap.groupby(training["usia"])
    return by_age.quantile(0.005, interpolation="lower").clip(-1, 6).where(by_age.count().ge(25))


def _rating_log_masses(training, evaluation, estimate, scale):
    scale = scale[:, None]
    # Rating is integer valued. Use the logistic mass in each unit-width interval.
    candidates = np.rint(estimate)[:, None] + np.arange(-5, 6)
    distance = (candidates - estimate[:, None]) / scale
    log_mass = -np.logaddexp(0, distance - 0.5 / scale) - np.logaddexp(0, -distance - 0.5 / scale)

    gap = evaluation["potensi"].to_numpy(dtype=float)[:, None] - candidates
    lower = evaluation["usia"].map(_minimum_gap(training)).fillna(-1).to_numpy(dtype=float)[:, None]
    older = evaluation["usia"].ge(31).fillna(False).to_numpy()[:, None]
    outside = np.maximum(lower - gap, 0) + np.where(older, np.maximum(gap - 1, 0), 0)
    log_mass -= 3 * np.where(np.isfinite(gap), outside, 0)
    return candidates, log_mass


def _calibrate(training, evaluation, positions, estimate):
    known_outfield = positions.ne("Kiper") & positions.ne(v3.UNKNOWN)
    scale = np.where(known_outfield, 0.12, 0.19) + 0.05 * evaluation["nilai_pasar"].isna().to_numpy()
    candidates, log_mass = _rating_log_masses(training, evaluation, estimate, scale)
    probability = np.exp(log_mass - logsumexp(log_mass, axis=1, keepdims=True))
    return (probability * candidates).sum(axis=1)


def _validation_groups(players):
    positions = v3._positions(players)
    keeper = positions.eq("Kiper")
    return {
        "Semua": np.ones(len(players), dtype=bool),
        "Pemain lapangan, posisi diketahui": ~keeper & players["posisi_utama"].notna(),
        "Posisi kosong": players["posisi_utama"].isna(),
        "Pemain lapangan, posisi kosong": positions.eq(v3.UNKNOWN),
        "Semua kiper": keeper,
        "Kiper, statistik kosong": keeper & players[v3.KEEPER_SKILLS].isna().any(axis=1),
    }


def _predict(training, evaluation, *, baseline=None):
    train_money, eval_money = (_financial_data(players) for players in (training, evaluation))
    estimate, positions = v4._predict_uncalibrated(
        train_money, eval_money, impute_skills=_impute_skills, build_features=_features,
    )
    candidate = _calibrate(train_money, eval_money, positions, estimate)
    if baseline is None:
        baseline = v4._predict(training, evaluation)
    incomplete_keeper = positions.eq("Kiper") & evaluation[v3.KEEPER_SKILLS].isna().any(axis=1)
    weight = np.where(incomplete_keeper | positions.eq(v3.UNKNOWN), 0.80, 0.65)
    return (1 - weight) * baseline + weight * candidate


def group_scores(validation, baseline, candidate):
    rows = []
    for label, mask in _validation_groups(validation).items():
        count = int(mask.sum())
        if count == 0:
            continue
        y = validation.loc[mask, "target"].to_numpy(dtype=float)
        rows.append({
            "kelompok": label, "n": count,
            "RMSE V4": np.sqrt(np.mean((y - baseline[mask]) ** 2)),
            "RMSE V6": np.sqrt(np.mean((y - candidate[mask]) ** 2)),
        })
    return pd.DataFrame(rows)


def cross_validate(labeled):
    """Return per-fold scores and group scores on out-of-fold predictions."""
    baseline, candidate = np.empty(len(labeled)), np.empty(len(labeled))
    rows = []
    folds = KFold(n_splits=4, shuffle=True, random_state=CV_SEED)
    with threadpool_limits(limits=1, user_api="blas"):
        for fold, (train_idx, valid_idx) in enumerate(folds.split(labeled), start=1):
            training, validation = labeled.iloc[train_idx], labeled.iloc[valid_idx]
            baseline[valid_idx] = v4._predict(training, validation)
            candidate[valid_idx] = _predict(training, validation, baseline=baseline[valid_idx])
            for model, prediction in (("V4", baseline), ("V6", candidate)):
                rows.append({"fold": fold, "model": model, "n": len(validation),
                             **_score(validation["target"], prediction[valid_idx])})
    return pd.DataFrame(rows), group_scores(labeled, baseline, candidate)


def run(output_path=OUTPUT_PATH, *, evaluate=False):
    training, test, sample = v4._submission_inputs()
    if evaluate:
        folds, groups = cross_validate(training)
        print(folds.round(6).to_string(index=False))
        print(groups.round(6).to_string(index=False))
    with threadpool_limits(limits=1, user_api="blas"):
        prediction = _predict(training, test)
    v4._save_submission(output_path, prediction, test, sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--evaluate", action="store_true", help="Bandingkan V4 dan V6 pada empat fold.")
    args = parser.parse_args()
    run(args.output, evaluate=args.evaluate)
