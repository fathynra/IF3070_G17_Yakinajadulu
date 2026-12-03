from typing import TypedDict

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .decision_tree import DTLModel, DTLSettings, TreeNode, fit_dtl, information_gain
from .phishing_preprocessing import (
    PhishingPreprocessingParameters, fit_phishing_preprocessing,
    prepare_all_cleaned, transform_phishing_features,
)


class FeatureGainRecord(TypedDict):
    feature: str
    original_order: int
    information_gain: float
    best_threshold: float | None
    single_feature_auc: float
    oriented_auc: float

def rank_dtl_feature_gains(features: pd.DataFrame, labels: NDArray[np.int64], settings: DTLSettings) -> pd.DataFrame:
    """Rank marginal target relevance by the best valid ID3 threshold for each feature."""
    if settings['max_depth'] != 1:
        raise ValueError('Ranking information gain memerlukan pohon depth 1.')
    records: list[FeatureGainRecord] = []
    for feature_index, feature_name in enumerate(features.columns):
        values: NDArray[np.float64] = features.loc[:, [feature_name]].to_numpy(dtype=np.float64)
        stump: DTLModel = fit_dtl(values, labels, (str(feature_name),), ('numeric',), settings)
        root: TreeNode = stump['tree']
        gain: float
        threshold: float | None
        if root['kind'] == 'leaf':
            gain = 0.0
            threshold = None
        elif root['kind'] == 'numeric':
            threshold = root['threshold']
            left_mask: NDArray[np.bool_] = values[:, 0] <= threshold
            gain = information_gain(labels, (labels[left_mask], labels[~left_mask]))
        else:
            raise TypeError(f'Fitur {feature_name} seharusnya menghasilkan split numerik.')
        auc: float = float(roc_auc_score(labels, values[:, 0]))
        record: FeatureGainRecord = {'feature': str(feature_name), 'original_order': feature_index, 'information_gain': gain, 'best_threshold': threshold, 'single_feature_auc': auc, 'oriented_auc': max(auc, 1.0 - auc)}
        records = [*records, record]
    ranking: pd.DataFrame = pd.DataFrame(records).sort_values(['information_gain', 'original_order'], ascending=[False, True], kind='stable').reset_index(drop=True)
    return ranking.assign(rank=np.arange(1, len(ranking) + 1))

class FeatureSelectionCandidate(TypedDict):
    candidate: str
    feature_names: tuple[str, ...]

def build_dtl_feature_candidates(ranking: pd.DataFrame, original_names: tuple[str, ...], feature_counts: tuple[int, ...], removed_features: tuple[str, ...]) -> tuple[FeatureSelectionCandidate, ...]:
    """Return prespecified ranked subsets and single-feature ablations in original order."""
    if set(ranking['feature']) != set(original_names) or ranking['feature'].duplicated().any():
        raise ValueError('Ranking harus memiliki tepat satu baris untuk setiap fitur asli.')
    if any((count < 1 or count > len(original_names) for count in feature_counts)):
        raise ValueError(f'Jumlah fitur kandidat tidak valid: {feature_counts}.')
    missing: set[str] = set(removed_features) - set(original_names)
    if missing:
        raise ValueError(f'Fitur ablation tidak ada pada data: {sorted(missing)}.')
    ranked_sets: dict[int, set[str]] = {count: set(ranking.head(count)['feature']) for count in feature_counts}
    candidates: tuple[FeatureSelectionCandidate, ...] = tuple(({'candidate': f'gain_top_{count}', 'feature_names': tuple((name for name in original_names if name in ranked_sets[count]))} for count in feature_counts))
    ablations: tuple[FeatureSelectionCandidate, ...] = tuple(({'candidate': 'without_' + removed, 'feature_names': tuple((name for name in original_names if name != removed))} for removed in removed_features))
    return (*candidates, *ablations)


class SharedPhishingParameters(TypedDict):
    cleaning: PhishingPreprocessingParameters
    selected_feature_names: tuple[str, ...]
    feature_ranking: pd.DataFrame
    selection_settings: DTLSettings
    scaler: StandardScaler


class SharedPhishingFold(TypedDict):
    fold: int
    training_features: pd.DataFrame
    validation_features: pd.DataFrame
    training_labels: NDArray[np.int64]
    validation_labels: NDArray[np.int64]
    parameters: SharedPhishingParameters


def fit_shared_phishing_preprocessing(
    features: pd.DataFrame,
    labels: NDArray[np.int64],
    feature_count: int,
    selection_settings: DTLSettings,
) -> SharedPhishingParameters:
    """Learn shared cleaning, supervised selection and scaling from training rows only.

    All classifiers receive the same selected columns in original dataset order.
    Selection settings describe the ranking stump, independently of each final
    classifier's parameters. Validation and test must use the returned parameters.
    """
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError(
            f"Label training harus satu dimensi dan sejajar dengan fitur; "
            f"shape fitur={features.shape}, shape label={labels.shape}."
        )
    if not np.issubdtype(labels.dtype, np.integer) or set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("Pipeline phishing bersama memerlukan label integer 0 dan 1 pada training.")
    cleaned: pd.DataFrame = prepare_all_cleaned(features)
    cleaning: PhishingPreprocessingParameters = fit_phishing_preprocessing(cleaned)
    imputed: pd.DataFrame = transform_phishing_features(cleaned, cleaning)
    ranking: pd.DataFrame = rank_dtl_feature_gains(imputed, labels, selection_settings)
    candidates: tuple[FeatureSelectionCandidate, ...] = build_dtl_feature_candidates(
        ranking, tuple(imputed.columns), (feature_count,), (),
    )
    selected: tuple[str, ...] = candidates[0]["feature_names"]
    scaler: StandardScaler = StandardScaler(copy=True, with_mean=True, with_std=True)
    scaler.fit(imputed.loc[:, list(selected)])
    return {
        "cleaning": cleaning, "selected_feature_names": selected,
        "feature_ranking": ranking, "selection_settings": selection_settings.copy(), "scaler": scaler,
    }


def transform_shared_phishing_features(
    features: pd.DataFrame,
    parameters: SharedPhishingParameters,
) -> pd.DataFrame:
    """Apply saved training cleaning, column selection and scaling without refitting."""
    imputed: pd.DataFrame = transform_phishing_features(prepare_all_cleaned(features), parameters["cleaning"])
    selected: tuple[str, ...] = parameters["selected_feature_names"]
    if not selected or len(set(selected)) != len(selected) or not set(selected).issubset(imputed.columns):
        raise ValueError(f"Daftar fitur terpilih tidak valid untuk skema input: {selected}.")
    scaled: NDArray[np.float64] = np.asarray(
        parameters["scaler"].transform(imputed.loc[:, list(selected)]), dtype=np.float64,
    )
    if not np.isfinite(scaled).all():
        raise ValueError("Hasil preprocessing bersama masih memiliki NaN atau infinity.")
    return pd.DataFrame(scaled, columns=list(selected), index=features.index)


def prepare_shared_phishing_fold(
    training_features: pd.DataFrame,
    training_labels: NDArray[np.int64],
    validation_features: pd.DataFrame,
    validation_labels: NDArray[np.int64],
    feature_count: int,
    selection_settings: DTLSettings,
    fold_number: int,
) -> SharedPhishingFold:
    """Prepare one cached CV fold for every classifier using training-only parameters."""
    if validation_labels.ndim != 1 or len(validation_labels) != len(validation_features):
        raise ValueError("Label validation fold harus satu dimensi dan sejajar dengan baris fitur.")
    if fold_number < 1:
        raise ValueError(f"Nomor fold harus positif, ditemukan {fold_number}.")
    parameters: SharedPhishingParameters = fit_shared_phishing_preprocessing(
        training_features, training_labels, feature_count, selection_settings,
    )
    return {
        "fold": fold_number,
        "training_features": transform_shared_phishing_features(training_features, parameters),
        "validation_features": transform_shared_phishing_features(validation_features, parameters),
        "training_labels": training_labels.copy(), "validation_labels": validation_labels.copy(),
        "parameters": parameters,
    }
