"""Predict player ratings using financial evidence and uncertain positions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from . import run_linear_regression_calibrated as v4
from . import run_linear_regression_refined as v3
from . import run_linear_regression_v6 as v6
from . import run_linear_regression_v7 as v7
from .run_linear_regression import ROOT, _score
from .utils import fit_bola_transformation, transform_bola_features


OUTPUT_PATH = ROOT / "src" / "kaggle_submission" / "submission_linear_regression_v8.csv"
FINANCIAL_COLUMNS = (v7.MARKET, v7.RELEASE)


def _amount_features(players, rating):
    rating = np.asarray(rating, dtype=float)
    overall = (rating - 65) / 8
    age = players["usia"].fillna(25).to_numpy(dtype=float)
    years = (age - 25) / 5
    potential = (players["potensi"].fillna(69).to_numpy(dtype=float) - 69) / 8
    wage = np.log1p(players["gaji"].fillna(0).to_numpy(dtype=float)) / 3 - 2.5
    league = players["level_liga"].fillna(1).to_numpy(dtype=float) - 1
    reputation = players["reputasi_internasional"].fillna(1).to_numpy(dtype=float) - 1
    keeper = v3._positions(players).eq("Kiper").to_numpy(dtype=float)
    age_terms = [years, *[np.maximum(age - knot, 0) / 5 for knot in (18, 21, 24, 26, 28, 31, 34)]]
    rating_terms = [overall, *[np.maximum(rating - knot, 0) / 6 for knot in range(50, 90, 5)]]
    potential_terms = [potential, *[np.maximum(potential - knot, 0) for knot in (-1, 0, 1)]]

    columns = [
        potential, years, overall, wage, league, keeper, reputation,
        overall**2, years**2, potential**2,
        keeper * potential, keeper * overall, keeper * years, keeper * wage, keeper * reputation,
        potential * years, potential * overall, overall * reputation,
        years * league, overall * league, potential * league,
        overall * wage, years * wage, potential * wage,
        *age_terms, *rating_terms, *potential_terms,
    ]
    for first, second in (
        (age_terms, rating_terms), (age_terms, potential_terms), (rating_terms, potential_terms),
        ((keeper, wage, league), rating_terms),
    ):
        columns.extend(left * right for left in first for right in second)
    return pd.DataFrame(np.column_stack(columns), index=players.index)


def _amount_log_evidence(training, players, candidates, reference, column):
    observed = training.loc[training[column].notna()]
    if observed.empty:
        return np.zeros_like(candidates)
    features = _amount_features(observed, observed["target"])
    log_amount = np.log(observed[column].astype(float))
    weights, intercept = v3._fit_ridge(features, log_amount, alpha=0.0003)
    error = (log_amount - (features.to_numpy() @ weights + intercept)).abs()
    median_by_rating = error.groupby(observed["target"]).median()
    scale = 1.48 * np.interp(reference, median_by_rating.index, median_by_rating.to_numpy())
    minimum_scale = max(0.6 * 1.48 * float(error.median()), np.finfo(float).eps)
    scale = np.maximum(scale, minimum_scale)

    actual = np.log(players[column].to_numpy(dtype=float))
    expected = np.column_stack([
        _amount_features(players, ratings).to_numpy() @ weights + intercept for ratings in candidates.T
    ])
    distance = (actual[:, None] - expected) / scale[:, None]
    # A heavy-tailed likelihood gives unusual amounts limited influence.
    return -2.5 * np.log1p(np.square(distance) / 4)


def _financial_prediction(training, players):
    columns = dict.fromkeys(FINANCIAL_COLUMNS, np.nan)
    estimate, positions = v4._predict_uncalibrated(
        training.assign(**columns), players.assign(**columns),
        impute_skills=v6._impute_skills, build_features=v6._features,
    )
    scale = np.where(positions.isin(("Kiper", v3.UNKNOWN)), 0.25, 0.18)
    candidates, log_mass = v6._rating_log_masses(training, players, estimate, scale)
    market = players[v7.MARKET].notna().to_numpy()
    for column, mask in ((v7.MARKET, market), (v7.RELEASE, ~market)):
        if mask.any():
            evidence = _amount_log_evidence(training, players.loc[mask], candidates[mask], estimate[mask], column)
            log_mass[mask] += 1.8 * evidence
    probability = np.exp(log_mass - logsumexp(log_mass, axis=1, keepdims=True))
    return (probability * candidates).sum(axis=1)


def _predict_unknown_positions(training, players):
    outfield = training.loc[v3._positions(training).ne("Kiper")]
    predictions = np.empty(len(players))
    for missing, mask in v7._financial_groups(players).items():
        if not mask.any():
            continue
        required = [name for name in FINANCIAL_COLUMNS if name not in missing]
        data = outfield.loc[outfield[required].notna().all(axis=1)].assign(**dict.fromkeys(missing, np.nan))
        group = players.loc[mask]
        state = fit_bola_transformation(data)
        prepared_train, prepared_group = v6._impute_skills(data, group, state)
        train_base = transform_bola_features(prepared_train, state)
        group_base = transform_bola_features(prepared_group, state)
        log_probs = v4._outfield_log_probabilities(data, train_base, pd.concat([train_base, group_base]))
        # Split by row number because train and Kaggle test may have the same index labels.
        probabilities = np.exp(log_probs)
        train_positions = v3._position_weights(v3._positions(prepared_train), probabilities.iloc[:len(data)])
        group_positions = v3._position_weights(v3._positions(prepared_group), probabilities.iloc[len(data):])

        # Give the rating model the same type of position information during fit and prediction.
        train_input = data.assign(posisi_utama=None)
        group_input = group.assign(posisi_utama=None)
        build_features = v6._features if missing else v7._complete_features
        features = build_features(train_input, train_base, train_positions)
        matrix = build_features(group_input, group_base, group_positions)
        matrix = matrix.reindex(columns=features.columns, fill_value=0.0)
        weights, intercept = v4._fit_robust_ridge(features, data["target"])
        estimate = matrix.to_numpy(dtype=float) @ weights + intercept
        predictions[mask] = v6._calibrate(outfield, group_input, v3._positions(group_input), estimate)
    return predictions


def _predict(training, evaluation, *, baseline=None):
    if baseline is None:
        baseline = v7._predict(training, evaluation)
    predictions = baseline.copy()
    train_money, eval_money = map(v6._financial_data, (training, evaluation))
    positions = v3._positions(evaluation)
    available = eval_money[list(FINANCIAL_COLUMNS)].notna().any(axis=1)
    if available.any():
        players = eval_money.loc[available]
        estimate = _financial_prediction(train_money, players)
        weight = np.where(positions.loc[available].eq("Kiper"), 0.15,
                          np.where(players[v7.MARKET].notna(), 0.40, 0.25))
        predictions[available] += weight * (estimate - predictions[available])

    unknown = positions.eq(v3.UNKNOWN)
    if unknown.any():
        estimate = _predict_unknown_positions(train_money, eval_money.loc[unknown])
        predictions[unknown] = (predictions[unknown] + estimate) / 2
    return predictions


def cross_validate(labeled):
    models = ("V7", "V8")
    baseline, candidate = np.empty(len(labeled)), np.empty(len(labeled))
    scores = []
    folds = KFold(n_splits=4, shuffle=True, random_state=v6.CV_SEED)
    with threadpool_limits(limits=1, user_api="blas"):
        for fold, (train_idx, valid_idx) in enumerate(folds.split(labeled), start=1):
            training, validation = labeled.iloc[train_idx], labeled.iloc[valid_idx]
            baseline[valid_idx] = v7._predict(training, validation)
            candidate[valid_idx] = _predict(training, validation, baseline=baseline[valid_idx])
            for model, predictions in zip(models, (baseline, candidate)):
                scores.append({"fold": fold, "model": model, "n": len(validation),
                               **_score(validation["target"], predictions[valid_idx])})
    return pd.DataFrame(scores), v7.group_scores(labeled, baseline, candidate, models=models)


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
    parser.add_argument("--evaluate", action="store_true", help="Bandingkan V7 dan V8 pada empat fold.")
    args = parser.parse_args()
    run(args.output, evaluate=args.evaluate)
