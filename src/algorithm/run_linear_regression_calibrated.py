"""Generate a player-rating submission using robust ridge and rating calibration."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from . import run_linear_regression_refined as v3
from .run_linear_regression import DATA_DIR, ROOT, _score, _validate_submission
from .utils import data_cleaning_bola, fit_bola_transformation, transform_bola_features


OUTPUT_PATH = ROOT / "src" / "kaggle_submission" / "submission_linear_regression_v4.csv"
VALIDATION_SEED = 29042026
HUBER_THRESHOLD = 0.7
ROLE_CONTEXT = [
    "usia", "potensi", *v3.MONEY, "level_liga",
    "kaki_lemah", "gerakan_skill", "reputasi_internasional",
]


def _fit_robust_ridge(
    features, target, *, alpha=v3.RATING_ALPHA, threshold=HUBER_THRESHOLD, max_iter=22, tolerance=1e-6,
):
    """Minimize Huber loss with an L2 penalty via reweighted least squares."""
    X = features.to_numpy(dtype=float)
    y = target.to_numpy(dtype=float)
    weights, intercept = v3._fit_ridge(features, target, alpha)
    for _ in range(max_iter):
        residual = np.abs(X @ weights + intercept - y)
        row_weights = threshold / np.maximum(residual, threshold)
        x_mean = row_weights @ X / row_weights.sum()
        y_mean = row_weights @ y / row_weights.sum()
        root_weights = np.sqrt(row_weights)
        centered = (X - x_mean) * root_weights[:, None]
        gram = centered.T @ centered
        gram[np.diag_indices_from(gram)] += len(X) * alpha
        updated = np.linalg.solve(gram, centered.T @ ((y - y_mean) * root_weights))
        new_intercept = y_mean - x_mean @ updated
        change = np.max(np.abs(X @ (updated - weights) + new_intercept - intercept))
        weights, intercept = updated, new_intercept
        if change < tolerance:
            break
    return weights, intercept


def _outfield_log_probabilities(training, train_base, eval_base):
    """Fit softmax on observed outfield roles with skill and context features."""
    positions = training["posisi_utama"]
    observed = positions.notna() & positions.ne("Kiper")
    columns = v3.OUTFIELD_SKILLS + ROLE_CONTEXT
    labels = positions.loc[observed].replace(v3.MIRRORED_POSITIONS)
    classes, codes = np.unique(labels, return_inverse=True)
    X = np.column_stack((np.ones(len(codes)), train_base.loc[observed, columns].to_numpy(dtype=float)))
    V = np.column_stack((np.ones(len(eval_base)), eval_base[columns].to_numpy(dtype=float)))
    one_hot = np.eye(len(classes))[codes]
    penalty = 1 / (0.3 * len(X))

    def objective(parameters):
        weights = parameters.reshape(X.shape[1], len(classes))
        scores = X @ weights
        log_probs = scores - logsumexp(scores, axis=1, keepdims=True)
        loss = -log_probs[np.arange(len(X)), codes].mean()
        gradient = X.T @ (np.exp(log_probs) - one_hot) / len(X)
        gradient[1:] += penalty * weights[1:]
        return loss + penalty * np.square(weights[1:]).sum() / 2, gradient.ravel()

    start = np.zeros(X.shape[1] * len(classes))
    solution = minimize(objective, start, method="L-BFGS-B", jac=True,
                        options={"maxiter": 300, "gtol": 1e-7, "ftol": 1e-11})
    if not solution.success:
        raise RuntimeError(f"Estimasi posisi belum konvergen. {solution.message}")
    scores = V @ solution.x.reshape(X.shape[1], len(classes))
    log_probs = scores - logsumexp(scores, axis=1, keepdims=True)
    return pd.DataFrame(log_probs, index=eval_base.index, columns=classes)


def _predict_missing_positions(training, original, train_base, eval_base, positions, estimate):
    log_probabilities = _outfield_log_probabilities(training, train_base, eval_base)
    conditional = []
    for position in log_probabilities.columns:
        choice = pd.DataFrame(1.0, index=positions.index, columns=[position])
        conditional.append(estimate(original, eval_base, v3._position_weights(positions, choice)))
    by_position = np.column_stack(conditional)

    # Position-free economic evidence favors roles whose rating is consistent with it.
    columns = ROLE_CONTEXT + ["reaksi"]
    reference_train = pd.concat([train_base[columns], v3._age_and_money_features(training, train_base)], axis=1)
    reference_eval = pd.concat([eval_base[columns], v3._age_and_money_features(original, eval_base)], axis=1)
    weights, intercept = v3._fit_ridge(reference_train, training["target"], alpha=1e-4)
    expected = reference_eval.to_numpy(dtype=float) @ weights + intercept
    log_compatibility = -0.5 * np.square((by_position - expected[:, None]) / 1.25)
    log_posterior = log_probabilities.to_numpy() + log_compatibility
    posterior = np.exp(log_posterior - logsumexp(log_posterior, axis=1, keepdims=True))
    return (posterior * by_position).sum(axis=1)


def _calibrate(evaluation, positions, prediction):
    outfield = evaluation["posisi_utama"].notna() & positions.ne("Kiper")
    amplitude = np.where(outfield, 0.10, 0.02)
    prediction = prediction - amplitude * np.sin(2 * np.pi * prediction)
    potential = evaluation["potensi"].to_numpy(dtype=float)
    older = evaluation["usia"].ge(31).fillna(False).to_numpy()
    bounded = np.minimum(prediction, potential + 1)
    bounded = np.where(older, np.maximum(bounded, potential - 1), bounded)
    return np.where(np.isfinite(potential), bounded, prediction)


def _predict_uncalibrated(training, evaluation, *, impute_skills=v3._impute_skills, build_features=v3._features):
    state = fit_bola_transformation(training)
    prepared_train, prepared_eval = impute_skills(training, evaluation, state)
    train_base = transform_bola_features(prepared_train, state)
    eval_base = transform_bola_features(prepared_eval, state)
    train_positions = v3._positions(prepared_train)
    eval_positions = v3._positions(prepared_eval)
    features = build_features(training, train_base, v3._position_weights(train_positions))
    weights, intercept = _fit_robust_ridge(features, training["target"])

    def estimate(original, base, positions):
        matrix = build_features(original, base, positions)
        matrix = matrix.reindex(columns=features.columns, fill_value=0.0)
        return matrix.to_numpy(dtype=float) @ weights + intercept

    prediction = estimate(evaluation, eval_base, v3._position_weights(eval_positions))
    missing = eval_positions.eq(v3.UNKNOWN)
    if missing.any():
        prediction[missing.to_numpy()] = _predict_missing_positions(
            training, evaluation.loc[missing], train_base, eval_base.loc[missing],
            eval_positions.loc[missing], estimate,
        )
    return prediction, eval_positions


def _predict(training, evaluation):
    prediction, positions = _predict_uncalibrated(training, evaluation)
    return _calibrate(evaluation, positions, prediction)


def _evaluate(labeled):
    validation = labeled.sample(frac=0.2, random_state=VALIDATION_SEED)
    training = labeled.drop(index=validation.index)
    target = validation["target"]
    results = {
        "V3": _score(target, v3._predict(training, validation)),
        "V4": _score(target, _predict(training, validation)),
    }
    print(f"Holdout {len(validation):,} pemain")
    print(pd.DataFrame.from_dict(results, orient="index").round(6).to_string())


def _submission_inputs():
    training = data_cleaning_bola(DATA_DIR / "train.csv", write=False)
    test = data_cleaning_bola(DATA_DIR / "test.csv", write=False)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"id": "string"})
    if set(training["id"]) & set(test["id"]):
        raise ValueError("ID train dan test Kaggle beririsan.")
    return training, test, sample


def _save_submission(output_path, prediction, test, sample):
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


def run(output_path=OUTPUT_PATH, *, evaluate=False):
    training, test, sample = _submission_inputs()
    with threadpool_limits(limits=1, user_api="blas"):
        if evaluate:
            _evaluate(training)
        prediction = _predict(training, test)
    _save_submission(output_path, prediction, test, sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--evaluate", action="store_true", help="Bandingkan V3 dan V4 pada holdout.")
    args = parser.parse_args()
    run(args.output, evaluate=args.evaluate)
