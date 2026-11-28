from __future__ import annotations

from typing import Literal, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray


FeatureType: TypeAlias = Literal["numeric", "categorical"]
Category: TypeAlias = str | int | float
FeatureMatrix: TypeAlias = NDArray[np.float64] | NDArray[np.object_]


class DTLSettings(TypedDict):
    max_depth: int
    min_samples_split: int
    min_samples_leaf: int
    min_gain: float


class LeafNode(TypedDict):
    kind: Literal["leaf"]
    prediction: int
    counts: tuple[int, ...]
    samples: int


class NumericNode(TypedDict):
    kind: Literal["numeric"]
    prediction: int
    counts: tuple[int, ...]
    samples: int
    feature_index: int
    threshold: float
    fill_value: float
    left: TreeNode
    right: TreeNode


class CategoricalNode(TypedDict):
    kind: Literal["categorical"]
    prediction: int
    counts: tuple[int, ...]
    samples: int
    feature_index: int
    fill_value: Category
    branches: dict[Category, TreeNode]


TreeNode: TypeAlias = LeafNode | NumericNode | CategoricalNode


class DTLModel(TypedDict):
    tree: TreeNode
    classes: tuple[int, ...]
    feature_names: tuple[str, ...]
    feature_types: tuple[FeatureType, ...]
    settings: DTLSettings


class NumericSplit(TypedDict):
    kind: Literal["numeric"]
    feature_index: int
    gain: float
    threshold: float
    fill_value: float
    left_mask: NDArray[np.bool_]


class CategoricalSplit(TypedDict):
    kind: Literal["categorical"]
    feature_index: int
    gain: float
    fill_value: Category
    groups: tuple[tuple[Category, NDArray[np.bool_]], ...]


Split: TypeAlias = NumericSplit | CategoricalSplit


def entropy(labels: NDArray[np.int64]) -> float:
    """Return Shannon entropy in bits for a nonempty vector of integer labels."""
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Entropy requires a nonempty, one-dimensional label vector.")
    _, counts = np.unique(labels, return_counts=True)
    probabilities: NDArray[np.float64] = counts.astype(np.float64) / labels.size
    return float(-np.sum(probabilities * np.log2(probabilities)))


def information_gain(
    parent_labels: NDArray[np.int64],
    child_labels: tuple[NDArray[np.int64], ...],
) -> float:
    """Return entropy reduction for a complete partition into nonempty children."""
    if len(child_labels) < 2 or any(child.size == 0 for child in child_labels):
        raise ValueError("Information gain requires at least two nonempty children.")
    if sum(child.size for child in child_labels) != parent_labels.size:
        raise ValueError("Child sample counts must sum to the parent sample count.")
    if not np.array_equal(np.sort(np.concatenate(child_labels)), np.sort(parent_labels)):
        raise ValueError("Child labels do not form a partition of the parent labels.")
    weighted_entropy: float = sum(
        child.size / parent_labels.size * entropy(child) for child in child_labels
    )
    return entropy(parent_labels) - weighted_entropy


def _numeric_column(values: NDArray[np.object_], feature_index: int) -> NDArray[np.float64]:
    """Convert a numeric column, allowing NaN/None but rejecting infinity or bad values."""
    try:
        numeric: NDArray[np.float64] = values.astype(np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Feature {feature_index} must contain numbers or nulls: {error}") from error
    if np.isinf(numeric).any():
        raise ValueError(f"Feature {feature_index} contains infinity; correct the input values.")
    return numeric


def _category(value: object, feature_index: int) -> Category | None:
    """Normalize a category scalar and represent None/NaN as missing."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric: float = float(value)
        if np.isnan(numeric):
            return None
        if not np.isfinite(numeric):
            raise ValueError(f"Categorical feature {feature_index} contains infinity.")
        return numeric
    raise TypeError(
        f"Categorical feature {feature_index} contains unsupported value {value!r}; "
        "use string/numeric categories, None, or NaN."
    )


def _row_entropies(counts: NDArray[np.int64]) -> NDArray[np.float64]:
    """Calculate entropy independently for rows of positive-total class counts."""
    probabilities: NDArray[np.float64] = counts / counts.sum(axis=1, keepdims=True)
    logarithms: NDArray[np.float64] = np.zeros_like(probabilities)
    np.log2(probabilities, out=logarithms, where=probabilities > 0)
    return -np.sum(probabilities * logarithms, axis=1)


def _numeric_split(
    values: NDArray[np.object_],
    targets: NDArray[np.int64],
    feature_index: int,
    class_count: int,
    parent_entropy: float,
    min_samples_leaf: int,
) -> NumericSplit | None:
    """Find the maximum-gain valid numeric midpoint using cumulative class counts."""
    numeric: NDArray[np.float64] = _numeric_column(values, feature_index)
    observed: NDArray[np.float64] = numeric[~np.isnan(numeric)]
    if observed.size == 0:
        return None
    unique_values, value_counts = np.unique(observed, return_counts=True)
    fill_value: float = float(unique_values[np.argmax(value_counts)])
    filled: NDArray[np.float64] = np.where(np.isnan(numeric), fill_value, numeric)
    order: NDArray[np.int64] = np.argsort(filled, kind="stable")
    sorted_values: NDArray[np.float64] = filled[order]
    positions: NDArray[np.int64] = np.flatnonzero(sorted_values[:-1] < sorted_values[1:]) + 1
    positions = positions[(positions >= min_samples_leaf) & (len(targets) - positions >= min_samples_leaf)]
    if positions.size == 0:
        return None

    indicators: NDArray[np.bool_] = targets[order, None] == np.arange(class_count)[None, :]
    cumulative: NDArray[np.int64] = np.cumsum(indicators, axis=0, dtype=np.int64)
    left_counts: NDArray[np.int64] = cumulative[positions - 1]
    right_counts: NDArray[np.int64] = cumulative[-1] - left_counts
    gains: NDArray[np.float64] = parent_entropy - (
        positions / len(targets) * _row_entropies(left_counts)
        + (len(targets) - positions) / len(targets) * _row_entropies(right_counts)
    )
    best_index: int = int(np.argmax(gains))
    position: int = int(positions[best_index])
    lower: float = float(sorted_values[position - 1])
    upper: float = float(sorted_values[position])
    # Keep the rounded midpoint below the upper value, including adjacent floats.
    threshold: float = float(min(lower / 2 + upper / 2, np.nextafter(upper, lower)))
    if not lower <= threshold < upper:
        raise FloatingPointError(
            f"Cannot represent a midpoint for feature {feature_index}: lower={lower}, upper={upper}."
        )
    return {
        "kind": "numeric", "feature_index": feature_index,
        "gain": float(gains[best_index]), "threshold": threshold,
        "fill_value": fill_value, "left_mask": filled <= threshold,
    }


def _categorical_split(
    values: NDArray[np.object_],
    targets: NDArray[np.int64],
    feature_index: int,
    parent_entropy: float,
    min_samples_leaf: int,
) -> CategoricalSplit | None:
    """Find an ID3 multiway categorical split with node-local mode imputation."""
    categories: tuple[Category | None, ...] = tuple(_category(value, feature_index) for value in values)
    counts: dict[Category, int] = {}
    for value in categories:
        if value is not None:
            counts = {**counts, value: counts.get(value, 0) + 1}
    if len(counts) < 2:
        return None
    ordered: tuple[Category, ...] = tuple(sorted(counts, key=lambda value: (type(value).__name__, str(value))))
    fill_value: Category = max(ordered, key=counts.__getitem__)
    filled: tuple[Category, ...] = tuple(fill_value if value is None else value for value in categories)
    groups: tuple[tuple[Category, NDArray[np.bool_]], ...] = tuple(
        (value, np.fromiter((sample == value for sample in filled), dtype=np.bool_))
        for value in ordered
    )
    if any(int(mask.sum()) < min_samples_leaf for _, mask in groups):
        return None
    gain: float = parent_entropy - sum(
        int(mask.sum()) / len(targets) * entropy(targets[mask]) for _, mask in groups
    )
    return {
        "kind": "categorical", "feature_index": feature_index, "gain": gain,
        "fill_value": fill_value, "groups": groups,
    }


def _best_split(
    features: NDArray[np.object_],
    targets: NDArray[np.int64],
    feature_types: tuple[FeatureType, ...],
    class_count: int,
    min_samples_leaf: int,
) -> Split | None:
    """Choose the largest information gain, retaining feature order for exact ties."""
    parent_entropy: float = entropy(targets)
    best: Split | None = None
    candidate: Split | None
    for feature_index, feature_type in enumerate(feature_types):
        if feature_type == "numeric":
            candidate = _numeric_split(
                features[:, feature_index], targets, feature_index,
                class_count, parent_entropy, min_samples_leaf,
            )
        else:
            candidate = _categorical_split(
                features[:, feature_index], targets, feature_index,
                parent_entropy, min_samples_leaf,
            )
        if candidate is not None and (best is None or candidate["gain"] > best["gain"]):
            best = candidate
    return best


def _build_tree(
    features: NDArray[np.object_],
    targets: NDArray[np.int64],
    classes: tuple[int, ...],
    feature_types: tuple[FeatureType, ...],
    settings: DTLSettings,
    depth: int,
) -> TreeNode:
    """Return a fresh subtree, stopping at purity, size, depth or insufficient gain."""
    counts: NDArray[np.int64] = np.bincount(targets, minlength=len(classes))
    prediction: int = classes[int(np.argmax(counts))]
    leaf: LeafNode = {
        "kind": "leaf", "prediction": prediction,
        "counts": tuple(int(count) for count in counts), "samples": len(targets),
    }
    if (
        np.count_nonzero(counts) == 1 or depth >= settings["max_depth"]
        or len(targets) < settings["min_samples_split"]
        or len(targets) < 2 * settings["min_samples_leaf"]
    ):
        return leaf
    split: Split | None = _best_split(
        features, targets, feature_types, len(classes), settings["min_samples_leaf"],
    )
    if split is None or split["gain"] <= settings["min_gain"]:
        return leaf
    if split["kind"] == "numeric":
        left_mask: NDArray[np.bool_] = split["left_mask"]
        return {
            "kind": "numeric", "prediction": prediction, "counts": leaf["counts"],
            "samples": len(targets), "feature_index": split["feature_index"],
            "threshold": split["threshold"], "fill_value": split["fill_value"],
            "left": _build_tree(features[left_mask], targets[left_mask], classes, feature_types, settings, depth + 1),
            "right": _build_tree(features[~left_mask], targets[~left_mask], classes, feature_types, settings, depth + 1),
        }
    return {
        "kind": "categorical", "prediction": prediction, "counts": leaf["counts"],
        "samples": len(targets), "feature_index": split["feature_index"],
        "fill_value": split["fill_value"],
        "branches": {
            category: _build_tree(features[mask], targets[mask], classes, feature_types, settings, depth + 1)
            for category, mask in split["groups"]
        },
    }


def _validate_features(features: FeatureMatrix, feature_types: tuple[FeatureType, ...]) -> NDArray[np.object_]:
    """Validate the feature schema and values and return an independent object matrix."""
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError(f"DTL requires a nonempty 2-D feature matrix; received shape {features.shape}.")
    if features.shape[1] != len(feature_types):
        raise ValueError(f"Expected {len(feature_types)} features; received {features.shape[1]}.")
    result: NDArray[np.object_] = np.array(features, dtype=object, copy=True)
    for feature_index, feature_type in enumerate(feature_types):
        if feature_type == "numeric":
            _numeric_column(result[:, feature_index], feature_index)
        elif feature_type == "categorical":
            for value in result[:, feature_index]:
                _category(value, feature_index)
        else:
            raise ValueError(f"Unknown feature type {feature_type!r} at index {feature_index}.")
    return result


def fit_dtl(
    features: FeatureMatrix,
    labels: NDArray[np.int64],
    feature_names: tuple[str, ...],
    feature_types: tuple[FeatureType, ...],
    settings: DTLSettings,
) -> DTLModel:
    """Learn an ID3 classifier without changing features, labels or settings.

    Categorical columns may contain strings or numeric codes. None and numeric
    NaN values are imputed using a node-local mode when a split is learned.
    Entirely missing or constant columns cannot supply a split. Terminal class
    ties use the smallest integer label. No random state or global state is used.
    """
    validated: NDArray[np.object_] = _validate_features(features, feature_types)
    if len(feature_names) != validated.shape[1] or len(set(feature_names)) != len(feature_names):
        raise ValueError("Provide one unique feature name for every input column.")
    if labels.ndim != 1 or len(labels) != len(validated) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Labels must be a one-dimensional integer array matching the feature row count.")
    if (
        settings["max_depth"] < 0 or settings["min_samples_split"] < 2
        or settings["min_samples_leaf"] < 1 or not np.isfinite(settings["min_gain"])
        or settings["min_gain"] < 0
    ):
        raise ValueError(f"Invalid DTL settings: {settings}.")
    class_values, encoded = np.unique(labels, return_inverse=True)
    classes: tuple[int, ...] = tuple(int(value) for value in class_values)
    return {
        "tree": _build_tree(validated, encoded, classes, feature_types, settings, 0),
        "classes": classes, "feature_names": feature_names,
        "feature_types": feature_types, "settings": settings.copy(),
    }


def _leaf_for_row(row: NDArray[np.object_], node: TreeNode) -> LeafNode:
    """Traverse learned branches, applying the saved node-level null rule."""
    if node["kind"] == "leaf":
        return node
    feature_index: int = node["feature_index"]
    if node["kind"] == "numeric":
        value: float = float(_numeric_column(row[feature_index:feature_index + 1], feature_index)[0])
        observed_value: float = node["fill_value"] if np.isnan(value) else value
        child: TreeNode = node["left"] if observed_value <= node["threshold"] else node["right"]
        return _leaf_for_row(row, child)
    category: Category | None = _category(row[feature_index], feature_index)
    branch: Category = node["fill_value"] if category is None else category
    if branch not in node["branches"]:
        raise ValueError(
            f"Unseen category {branch!r} for feature index {feature_index}; "
            f"trained categories are {tuple(node['branches'])}."
        )
    return _leaf_for_row(row, node["branches"][branch])


def predict_dtl(model: DTLModel, features: FeatureMatrix) -> NDArray[np.int64]:
    """Return class predictions for features in the model's saved column order.

    New non-null categorical values raise an explicit error; they are not silently
    mapped to a majority class. Numeric thresholds accept previously unseen values.
    """
    validated: NDArray[np.object_] = _validate_features(features, model["feature_types"])
    return np.fromiter(
        (_leaf_for_row(row, model["tree"])["prediction"] for row in validated), dtype=np.int64,
    )


def predict_proba_dtl(model: DTLModel, features: FeatureMatrix) -> NDArray[np.float64]:
    """Return unsmoothed leaf class frequencies in model['classes'] order.

    These frequencies are not calibrated probabilities. Pure leaves can output
    zero or one, which can matter when evaluation uses log loss.
    """
    validated: NDArray[np.object_] = _validate_features(features, model["feature_types"])
    counts: NDArray[np.float64] = np.array(
        [_leaf_for_row(row, model["tree"])["counts"] for row in validated], dtype=np.float64,
    )
    return counts / counts.sum(axis=1, keepdims=True)


def tree_depth(node: TreeNode) -> int:
    """Return edge depth, with a root leaf having depth zero."""
    if node["kind"] == "leaf":
        return 0
    if node["kind"] == "numeric":
        return 1 + max(tree_depth(node["left"]), tree_depth(node["right"]))
    return 1 + max(tree_depth(child) for child in node["branches"].values())


def tree_leaf_count(node: TreeNode) -> int:
    """Count terminal prediction nodes."""
    if node["kind"] == "leaf":
        return 1
    if node["kind"] == "numeric":
        return tree_leaf_count(node["left"]) + tree_leaf_count(node["right"])
    return sum(tree_leaf_count(child) for child in node["branches"].values())
