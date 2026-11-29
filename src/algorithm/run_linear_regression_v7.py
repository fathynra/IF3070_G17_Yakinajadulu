"""Generate player ratings with regressions matched to available financial data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from . import run_linear_regression_calibrated as v4
from . import run_linear_regression_refined as v3
from . import run_linear_regression_v6 as v6
from .run_linear_regression import ROOT, _score


OUTPUT_PATH = ROOT / "src" / "kaggle_submission" / "submission_linear_regression_v7.csv"
MARKET = "nilai_pasar"
RELEASE = "klausul_pelepasan"


def _financial_groups(players):
    market = players[MARKET].gt(0).fillna(False)
    release = players[RELEASE].gt(0).fillna(False)
    return {
        (): market & release,
        (MARKET,): ~market & release,
        (RELEASE,): market & ~release,
        (MARKET, RELEASE): ~market & ~release,
    }


def _complete_features(players, base, positions):
    age = base["usia"]
    potential = base["potensi"]
    reaction = base["reaksi"]
    keeper = positions.get("Kiper", pd.Series(0.0, index=players.index))
    present = players[v3.MONEY].notna()
    both = present[MARKET] & present[RELEASE]
    ratio = np.log(players[RELEASE].astype(float) / players[MARKET].astype(float))
    ratio = (ratio - 0.55).clip(-0.5, 0.65).fillna(0) * 3
    extra = {
        "rasio_klausul_pasar": ratio,
        "rasio_kuadrat": ratio.pow(2),
        "rasio_potensi": ratio * potential,
        "rasio_usia": ratio * age,
        "rasio_kiper": ratio * keeper,
    }
    for knot in (-0.6, 0, 0.5, 1):
        excess = (ratio - knot).clip(lower=0) * both
        extra[f"rasio_setelah_{knot}"] = excess
        extra[f"rasio_usia_setelah_{knot}"] = excess * age

    age_squared = age.pow(2)
    for name in v3.MONEY:
        value = base[name]
        extra[f"{name}_usia_kuadrat"] = value * age_squared
        for knot in (-1.5, -0.75, 0, 0.75, 1.5, 2.25):
            excess = (value - knot).clip(lower=0)
            extra[f"{name}_{knot}_usia_kuadrat"] = excess * age_squared
            extra[f"{name}_{knot}_potensi"] = excess * potential
            extra[f"{name}_{knot}_reaksi"] = excess * reaction
            extra[f"{name}_{knot}_terisi"] = excess * present[name]
        for other in (MARKET, RELEASE):
            if other != name:
                extra[f"{name}_usia_{other}_kosong"] = value * age * ~present[other]

    for year in (21, 24, 27, 31):
        age_excess = (players["usia"] - year).clip(lower=0) / 5
        for knot in (-1, 0, 1, 2):
            extra[f"klausul_setelah_{knot}_usia_{year}"] = (base[RELEASE] - knot).clip(lower=0) * age_excess
    extra_frame = pd.DataFrame(extra, index=players.index).astype(float).fillna(0)
    return pd.concat([v6._features(players, base, positions), extra_frame], axis=1)


def _predict(training, evaluation, *, baseline=None):
    train_money, eval_money = map(v6._financial_data, (training, evaluation))
    predictions = np.empty(len(evaluation), dtype=float)
    for missing, mask in _financial_groups(eval_money).items():
        if not mask.any():
            continue
        group = eval_money.loc[mask]
        # Every training row, including rows with observed values, uses the same columns as this group.
        matched_training = train_money.assign(**dict.fromkeys(missing, np.nan)) if missing else train_money
        features = v6._features if missing else _complete_features
        estimate, positions = v4._predict_uncalibrated(
            matched_training, group, impute_skills=v6._impute_skills, build_features=features,
        )
        candidate = v6._calibrate(matched_training, group, positions, estimate)
        if not missing:
            reference = v6._predict(training, evaluation) if baseline is None else baseline
            candidate = (reference[mask] + candidate) / 2
        predictions[mask] = candidate
    return predictions


def group_scores(validation, baseline, candidate, *, models=("V6", "V7")):
    availability = _financial_groups(validation)
    labels = {
        (): "Nilai pasar dan klausul tersedia",
        (MARKET,): "Nilai pasar kosong",
        (RELEASE,): "Klausul pelepasan kosong",
        (MARKET, RELEASE): "Nilai pasar dan klausul kosong",
    }
    groups = {**v6._validation_groups(validation), **{labels[key]: mask for key, mask in availability.items()}}
    groups["Reputasi internasional ≥ 3"] = validation["reputasi_internasional"].ge(3).fillna(False)
    rows = []
    for label, mask in groups.items():
        if mask.any():
            target = validation.loc[mask, "target"].to_numpy(dtype=float)
            rows.append({
                "kelompok": label, "n": len(target),
                f"RMSE {models[0]}": np.sqrt(np.mean(np.square(target - baseline[mask]))),
                f"RMSE {models[1]}": np.sqrt(np.mean(np.square(target - candidate[mask]))),
            })
    return pd.DataFrame(rows)


def cross_validate(labeled):
    """Evaluate V4, V6 and V7 on the same held-out rows in each fold."""
    predictions = {model: np.empty(len(labeled)) for model in ("V4", "V6", "V7")}
    scores = []
    folds = KFold(n_splits=4, shuffle=True, random_state=v6.CV_SEED)
    with threadpool_limits(limits=1, user_api="blas"):
        for fold, (train_idx, valid_idx) in enumerate(folds.split(labeled), start=1):
            training, validation = labeled.iloc[train_idx], labeled.iloc[valid_idx]
            baseline = v4._predict(training, validation)
            previous = v6._predict(training, validation, baseline=baseline)
            candidate = _predict(training, validation, baseline=previous)
            for model, prediction in zip(predictions, (baseline, previous, candidate)):
                predictions[model][valid_idx] = prediction
                scores.append({"fold": fold, "model": model, "n": len(validation),
                               **_score(validation["target"], prediction)})
    groups = group_scores(labeled, predictions["V6"], predictions["V7"])
    return pd.DataFrame(scores), groups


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
    parser.add_argument("--evaluate", action="store_true", help="Bandingkan V4, V6, dan V7 pada empat fold.")
    args = parser.parse_args()
    run(args.output, evaluate=args.evaluate)
