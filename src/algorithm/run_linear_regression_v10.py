"""Generate player ratings with robust, age-conditioned financial regressions."""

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
from . import run_linear_regression_v8 as v8
from .run_linear_regression import ROOT, _score


OUTPUT_PATH = ROOT / "src" / "kaggle_submission" / "submission_linear_regression_v10.csv"
AGE_BINS = (0, 21, 24, 27, 30, 34, 100)


def _amount_features(players, rating, *, exact_rating):
    base = v8._amount_features(players, rating).to_numpy(dtype=float)
    age = players["usia"].fillna(25).to_numpy(dtype=float)
    potential = players["potensi"].fillna(69).to_numpy(dtype=float)
    keeper = v3._positions(players).eq("Kiper").to_numpy(dtype=float)
    league = players["level_liga"].fillna(1).to_numpy(dtype=float) - 1
    reputation = players["reputasi_internasional"].fillna(1).to_numpy(dtype=float) - 1
    wage = np.log1p(players["gaji"].fillna(0).to_numpy(dtype=float))
    rating = np.asarray(rating, dtype=float)
    gap = (potential - rating) / 8
    years = (age - 25) / 5
    overall = (rating - 65) / 8

    age_terms = [years, *[np.maximum(age - knot, 0) / 4 for knot in (18, 20, 23, 25, 27, 29, 31, 34, 38)]]
    rating_terms = [overall, *[np.maximum(rating - knot, 0) / 6 for knot in range(47, 88, 5)]]
    gap_terms = [gap, *[np.maximum(gap - knot, 0) for knot in (0, 0.25, 0.5, 0.9, 1.4, 2)]]
    extra = [
        gap**2, gap**3, np.maximum(-gap, 0), gap * reputation, gap * league,
        years * keeper * overall, years**2 * keeper * overall,
        np.round(league) * overall, np.round(league) * gap,
        wage**2 / 30, (wage - 8)**2 * overall / 8,
    ]
    gap_context = (years, years**2, overall, overall**2, keeper, league, (wage - 8) / 3)
    extra.extend(term * context for term in gap_terms for context in gap_context)
    extra.extend(keeper * a * b for a in age_terms[::2] for b in rating_terms[::2])
    extra.extend(gap * a * b for a in age_terms[::2] for b in rating_terms[::2])
    extra.extend(np.maximum(gap, 0)**2 * term for term in age_terms)
    if exact_rating:
        # The published target is an integer. Let adjacent ratings have distinct financial effects.
        extra.append(0.5 * (rating[:, None] == np.arange(47, 92)))
    return np.column_stack([base, *extra])


def _residual_scale(training, players, error, reference, *, by_age):
    median = error.groupby(training["target"]).median()
    scale = 1.48 * np.interp(reference, median.index, median.to_numpy())
    if by_age:
        train_age = pd.cut(training["usia"], AGE_BINS, labels=False).fillna(0)
        player_age = pd.cut(players["usia"], AGE_BINS, labels=False).fillna(0).to_numpy()
        for age_band in np.unique(player_age):
            seen, selected = train_age.eq(age_band), player_age == age_band
            local = error.loc[seen].groupby(training.loc[seen, "target"]).median()
            if len(local) > 4:
                local_scale = 1.48 * np.interp(reference[selected], local.index, local.to_numpy())
                scale[selected] = 0.6 * scale[selected] + 0.4 * local_scale
    return np.maximum(scale, max(0.9 * float(error.median()), np.finfo(float).eps))


def _amount_log_evidence(training, players, candidates, reference, column, *, conditional=False):
    observed = training.loc[training[column].notna()]
    if conditional:
        observed = observed.loc[observed[v7.MARKET].notna()]
    if observed.empty:
        return np.zeros_like(candidates)

    target = np.log(observed[column].astype(float))
    actual = np.log(players[column].to_numpy(dtype=float))
    if conditional:
        # Model the clause-to-market ratio when market value is already accounted for.
        target -= np.log(observed[v7.MARKET].astype(float))
        actual -= np.log(players[v7.MARKET].to_numpy(dtype=float))
    features = pd.DataFrame(
        _amount_features(observed, observed["target"], exact_rating=not conditional), index=observed.index,
    )
    weights, intercept = v4._fit_robust_ridge(
        features, target, alpha=0.0003 if conditional else 0.00008,
        threshold=0.13, max_iter=14, tolerance=0.0,
    )
    residual = (target - (features.to_numpy() @ weights + intercept)).abs()
    scale = _residual_scale(observed, players, residual, reference, by_age=not conditional)
    expected = np.column_stack([
        _amount_features(players, rating, exact_rating=not conditional) @ weights + intercept
        for rating in candidates.T
    ])
    distance = (actual[:, None] - expected) / scale[:, None]
    return -2.5 * np.log1p(np.square(distance) / 4)


def _financial_prediction(training, players):
    columns = dict.fromkeys(v8.FINANCIAL_COLUMNS, np.nan)
    estimate, positions = v4._predict_uncalibrated(
        training.assign(**columns), players.assign(**columns),
        impute_skills=v6._impute_skills, build_features=v6._features,
    )
    scale = np.where(positions.isin(("Kiper", v3.UNKNOWN)), 0.20, 0.13)
    candidates, log_mass = v6._rating_log_masses(training, players, estimate, scale)
    market = players[v7.MARKET].notna().to_numpy()
    for column, mask in ((v7.MARKET, market), (v7.RELEASE, ~market)):
        if mask.any():
            evidence = _amount_log_evidence(training, players.loc[mask], candidates[mask], estimate[mask], column)
            log_mass[mask] += 1.8 * evidence

    both = market & players[v7.RELEASE].notna().to_numpy()
    if both.any():
        evidence = _amount_log_evidence(
            training, players.loc[both], candidates[both], estimate[both], v7.RELEASE, conditional=True,
        )
        log_mass[both] += 0.4 * evidence
    probabilities = np.exp(log_mass - logsumexp(log_mass, axis=1, keepdims=True))
    return (probabilities * candidates).sum(axis=1)


def _predict(training, evaluation, *, baseline=None):
    if baseline is None:
        baseline = v7._predict(training, evaluation)
    predictions = baseline.copy()
    train_money, eval_money = map(v6._financial_data, (training, evaluation))
    positions = v3._positions(evaluation)
    available = eval_money[list(v8.FINANCIAL_COLUMNS)].notna().any(axis=1)
    if available.any():
        players = eval_money.loc[available]
        estimate = _financial_prediction(train_money, players)
        weight = np.where(players[v7.MARKET].notna(), 0.70, 0.50)
        weight[positions.loc[available].eq("Kiper").to_numpy()] = 0.15
        predictions[available] += weight * (estimate - predictions[available])

    unknown = positions.eq(v3.UNKNOWN)
    if unknown.any():
        estimate = v8._predict_unknown_positions(train_money, eval_money.loc[unknown])
        predictions[unknown] = (predictions[unknown] + estimate) / 2
    return predictions


def cross_validate(labeled):
    names = ("V8", "V10")
    baseline, candidate = np.empty(len(labeled)), np.empty(len(labeled))
    scores = []
    folds = KFold(n_splits=4, shuffle=True, random_state=v6.CV_SEED)
    with threadpool_limits(limits=1, user_api="blas"):
        for fold, (train_idx, valid_idx) in enumerate(folds.split(labeled), start=1):
            training, validation = labeled.iloc[train_idx], labeled.iloc[valid_idx]
            v7_prediction = v7._predict(training, validation)
            baseline[valid_idx] = v8._predict(training, validation, baseline=v7_prediction)
            candidate[valid_idx] = _predict(training, validation, baseline=v7_prediction)
            for model, predictions in zip(names, (baseline, candidate)):
                scores.append({"fold": fold, "model": model, "n": len(validation),
                               **_score(validation["target"], predictions[valid_idx])})
    return pd.DataFrame(scores), v7.group_scores(labeled, baseline, candidate, models=names)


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
    parser.add_argument("--evaluate", action="store_true", help="Bandingkan V8 dan V10 pada empat fold.")
    args = parser.parse_args()
    run(args.output, evaluate=args.evaluate)
