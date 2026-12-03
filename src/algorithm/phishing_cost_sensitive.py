from copy import deepcopy
from typing import Callable, TypedDict

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from naive_bayes import NaiveBayes, fit_gaussian_nb, nb_probabilities


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
FoldPredictor = Callable[[pd.DataFrame, IntArray, pd.DataFrame], FloatArray]
Decision = tuple[str, float, BoolArray]

COST_FP: int = 1
COST_FN: int = 2
THEORETICAL_THRESHOLD: float = COST_FP / (COST_FP + COST_FN)


class NBCostResult(TypedDict):
    comparison: pd.DataFrame
    oof_probabilities: FloatArray
    threshold: float


def _oof_probabilities(
    features: pd.DataFrame, labels: IntArray, folds: StratifiedKFold, predict_fold: FoldPredictor,
) -> FloatArray:
    """Score each training row with a model fit on the other folds."""
    probabilities: FloatArray = np.full(len(labels), np.nan)
    for fit_index, holdout_index in folds.split(features, labels):
        probabilities[holdout_index] = predict_fold(
            features.iloc[fit_index], labels[fit_index], features.iloc[holdout_index],
        )
    if not np.isfinite(probabilities).all():
        raise ValueError('Prediksi OOF belum lengkap atau mengandung probabilitas nonfinite.')
    return probabilities


def _costs(labels: IntArray, probabilities: FloatArray, thresholds: FloatArray) -> IntArray:
    predicted: BoolArray = probabilities[None, :] >= thresholds[:, None]
    fp: IntArray = (predicted & (labels[None, :] == 0)).sum(axis=1)
    fn: IntArray = (~predicted & (labels[None, :] == 1)).sum(axis=1)
    return COST_FP * fp + COST_FN * fn


def _comparison(labels: IntArray, decisions: tuple[Decision, ...]) -> pd.DataFrame:
    rows: list[dict[str, str | float | int]] = []
    for name, threshold, predicted in decisions:
        _, fp, fn, _ = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
        rows.append({
            'keputusan': name, 'threshold': threshold, 'fp': int(fp), 'fn': int(fn),
            'total_cost': float(COST_FP * fp + COST_FN * fn),
            'accuracy': float(accuracy_score(labels, predicted)),
            'precision_phishing': float(precision_score(labels, predicted, zero_division=0)),
            'recall_phishing': float(recall_score(labels, predicted, zero_division=0)),
        })
    return pd.DataFrame(rows)


def evaluate_nb_costs(
    training_features: pd.DataFrame, training_labels: IntArray, validation_labels: IntArray,
    validation_values: FloatArray, validation_probabilities: FloatArray, model: NaiveBayes,
    make_pipeline: Callable[[], Pipeline], relative_smoothing: float,
    macro_f1_threshold: float, folds: StratifiedKFold,
) -> NBCostResult:
    """Select the cost threshold on OOF predictions and compare decision rules on validation."""
    def predict_fold(train: pd.DataFrame, labels: IntArray, holdout: pd.DataFrame) -> FloatArray:
        pipeline: Pipeline = make_pipeline()
        values: FloatArray = np.asarray(pipeline.fit_transform(train), dtype=np.float64)
        holdout_values: FloatArray = np.asarray(pipeline.transform(holdout), dtype=np.float64)
        return nb_probabilities(fit_gaussian_nb(values, labels, relative_smoothing), holdout_values)

    oof_probabilities: FloatArray = _oof_probabilities(training_features, training_labels, folds, predict_fold)
    candidates: FloatArray = np.unique(np.quantile(oof_probabilities, np.linspace(0.0, 1.0, 2001)))
    threshold: float = float(candidates[np.argmin(_costs(training_labels, oof_probabilities, candidates))])

    theoretical: BoolArray = validation_probabilities >= THEORETICAL_THRESHOLD
    weighted_model: NaiveBayes = deepcopy(model)
    positive_index: int = int(np.flatnonzero(weighted_model.classes == 1)[0])
    weighted_model.class_log_prior_[positive_index] += np.log(COST_FN / COST_FP)
    weighted: BoolArray = weighted_model.predict(validation_values, None) == 1
    np.testing.assert_array_equal(theoretical, weighted, err_msg='Prior phishing ×2 harus setara dengan threshold 1/3.')

    decisions: tuple[Decision, ...] = (
        ('Tanpa cost-sensitive (0,5)', 0.5, validation_probabilities >= 0.5),
        ('Threshold teoretis C_FP/(C_FP+C_FN)', THEORETICAL_THRESHOLD, theoretical),
        ('Bobot kelas: prior phishing x2', THEORETICAL_THRESHOLD, weighted),
        ('Threshold macro-F1 OOF (pembanding)', macro_f1_threshold, validation_probabilities >= macro_f1_threshold),
        ('Threshold biaya minimum OOF', threshold, validation_probabilities >= threshold),
    )
    return {
        'comparison': _comparison(validation_labels, decisions),
        'oof_probabilities': oof_probabilities, 'threshold': threshold,
    }


def plot_nb_costs(
    training_labels: IntArray, validation_labels: IntArray,
    validation_probabilities: FloatArray, result: NBCostResult,
) -> Figure:
    """Show the score distribution and cost per site at different thresholds."""
    figure: Figure = Figure(figsize=(14, 4.5))
    score_axis, cost_axis = figure.subplots(1, 2)
    bins: FloatArray = np.linspace(0.3, 0.8, 51)
    score_axis.hist(validation_probabilities[validation_labels == 0], bins=bins, alpha=0.6, label='legitimate')
    score_axis.hist(validation_probabilities[validation_labels == 1], bins=bins, alpha=0.6, label='phishing')
    for value, style, name in ((0.5, ':', '0,5'), (THEORETICAL_THRESHOLD, '--', '1/3'), (result['threshold'], '-', 'biaya min OOF')):
        score_axis.axvline(value, color='black', linestyle=style, label=f'threshold {name}')
    score_axis.set(title='Sebaran P(phishing) validation', xlabel='P(phishing)', ylabel='Jumlah situs', xlim=(0.3, 0.8))
    score_axis.legend(fontsize=8)

    thresholds: FloatArray = np.linspace(0.3, 0.8, 501)
    training_cost: FloatArray = _costs(training_labels, result['oof_probabilities'], thresholds) / len(training_labels)
    validation_cost: FloatArray = _costs(validation_labels, validation_probabilities, thresholds) / len(validation_labels)
    cost_axis.plot(thresholds, training_cost, label='OOF training')
    cost_axis.plot(thresholds, validation_cost, label='validation')
    cost_axis.axvline(result['threshold'], color='black', label='threshold biaya min OOF')
    cost_axis.set(title='Biaya rata-rata per situs (FP=1, FN=2)', xlabel='Threshold', ylabel='Biaya / situs')
    cost_axis.legend(fontsize=8)
    figure.tight_layout()
    return figure
