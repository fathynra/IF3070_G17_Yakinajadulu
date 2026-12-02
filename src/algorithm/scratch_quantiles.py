# Quantile dan jarak Manhattan pakai NumPy.

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


class UniformQuantiles(TypedDict):
    references: FloatArray
    knots: FloatArray


def fit_uniform_quantiles(values: FloatArray, quantile_count: int) -> UniformQuantiles:
    # Simpan kuantil dari training ([27], _dense_fit).
    # Sumber: https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/preprocessing/_data.py
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError(f"Quantile fitting requires a nonempty finite matrix: shape={values.shape}.")
    if quantile_count < 2:
        raise ValueError(f"Quantile count must be at least two, received {quantile_count}.")
    references: FloatArray = np.linspace(0.0, 1.0, min(quantile_count, len(values)), endpoint=True)
    knots: FloatArray = np.maximum.accumulate(np.percentile(values, references * 100.0, axis=0), axis=0)
    return {"references": references, "knots": knots}


def transform_uniform_quantiles(values: FloatArray, parameters: UniformQuantiles) -> FloatArray:
    # Ubah nilai ke peringkat kuantil ([27], _transform_col).
    knots: FloatArray = parameters["knots"]
    references: FloatArray = parameters["references"]
    if values.ndim != 2 or values.shape[1] != knots.shape[1] or not np.isfinite(values).all():
        raise ValueError(f"Quantile transformation requires finite columns matching fitted knots: shape={values.shape}, expected_columns={knots.shape[1]}.")
    columns: list[FloatArray] = []
    for index in range(values.shape[1]):
        column: FloatArray = values[:, index]
        feature_knots: FloatArray = knots[:, index]
        ascending: FloatArray = np.interp(column, feature_knots, references)
        descending: FloatArray = -np.interp(-column, -feature_knots[::-1], -references[::-1])
        ranks: FloatArray = (ascending + descending) / 2.0
        bounded: FloatArray = np.where(column == feature_knots[0], 0.0, np.where(column == feature_knots[-1], 1.0, ranks))
        columns = [*columns, bounded]
    return np.column_stack(columns)


def manhattan_neighbors(training: FloatArray, queries: FloatArray, k: int) -> tuple[FloatArray, IntArray]:
    # Cari k tetangga terdekat dengan jarak Manhattan.
    if training.ndim != 2 or queries.ndim != 2 or training.shape[1] != queries.shape[1]:
        raise ValueError(f"Neighbor matrices must have matching columns: training={training.shape}, queries={queries.shape}.")
    if not np.isfinite(training).all() or not np.isfinite(queries).all() or not 1 <= k <= len(training):
        raise ValueError(f"Neighbors require finite values and 1 <= k <= training rows: k={k}, rows={len(training)}.")
    if len(queries) == 0:
        raise ValueError("Neighbor prediction requires at least one query row.")
    distance_parts: list[FloatArray] = []
    index_parts: list[IntArray] = []
    for start in range(0, len(queries), 16):
        differences: FloatArray = queries[start:start + 16, None, :] - training[None, :, :]
        distances: FloatArray = np.abs(differences).sum(axis=2)
        indices: IntArray = np.argsort(distances, axis=1)[:, :k]
        distance_parts = [*distance_parts, np.take_along_axis(distances, indices, axis=1)]
        index_parts = [*index_parts, indices]
    return np.concatenate(distance_parts), np.concatenate(index_parts)
