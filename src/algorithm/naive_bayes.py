import pickle
from pathlib import Path
import numpy as np


class GaussianNaiveBayes:

    def __init__(self, var_smoothing: float = 1e-9):
        # Pastikan nilai var_smoothing > 0 agar tidak terjadi pembagian nol
        if var_smoothing <= 0:
            raise ValueError("var_smoothing harus lebih besar dari 0.")
        self.var_smoothing = var_smoothing
        self.classes = None
        self.log_class_prior = None
        self.feature_mean = None
        self.feature_variance = None
        self.n_features = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X harus berupa data dua dimensi.")
        if y.ndim != 1:
            raise ValueError("y harus berupa data satu dimensi.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("Jumlah data X dan y harus sama.")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("Data training tidak boleh kosong.")
        if not np.all(np.isfinite(X)):
            raise ValueError("X masih mengandung nilai kosong atau tidak valid.")
        if not np.all(np.isfinite(y)):
            raise ValueError("y mengandung nilai yang tidak valid.")

        self.classes, class_counts = np.unique(y, return_counts=True)

        n_classes = len(self.classes)
        self.n_features = X.shape[1]
        self.log_class_prior = np.log(class_counts / len(y))
        self.feature_mean = np.zeros(
            (n_classes, self.n_features), dtype=np.float64
        )
        self.feature_variance = np.zeros(
            (n_classes, self.n_features), dtype=np.float64
        )

        max_feature_variance = np.var(X, axis=0).max()
        smoothing_value = (
            self.var_smoothing * max_feature_variance
            if max_feature_variance > 0
            else self.var_smoothing
        )

        for class_idx, class_label in enumerate(self.classes):
            class_data = X[y == class_label]
            self.feature_mean[class_idx, :] = np.mean(
                class_data, axis=0
            )
            self.feature_variance[class_idx, :] = (
                np.var(class_data, axis=0) + smoothing_value
            )
        return self

    def _calculate_log_posterior(self, X):
        if self.classes is None:
            raise ValueError(
                "Model harus dilatih menggunakan fit() terlebih dahulu."
            )

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("X harus berupa data dua dimensi.")
        if X.shape[1] != self.n_features:
            raise ValueError(
                "Jumlah fitur X tidak sesuai dengan data training."
            )
        if X.shape[0] == 0:
            raise ValueError("Data prediksi tidak boleh kosong.")
        if not np.all(np.isfinite(X)):
            raise ValueError(
                "X mengandung nilai kosong atau tidak valid."
            )

        n_samples = X.shape[0]
        n_classes = len(self.classes)

        class_scores = np.zeros(
            (n_samples, n_classes), dtype=np.float64
        )

        for class_idx in range(n_classes):
            prior = self.log_class_prior[class_idx]
            mean = self.feature_mean[class_idx, :]
            variance = self.feature_variance[class_idx, :]

            log_constant = -0.5 * np.sum(
                np.log(2.0 * np.pi * variance)
            )

            log_squared_difference = -0.5 * np.sum(
                ((X - mean) ** 2) / variance,
                axis=1
            )
            log_likelihood = log_constant + log_squared_difference
            class_scores[:, class_idx] = prior + log_likelihood
        return class_scores

    def predict_proba(self, X):
        class_scores = self._calculate_log_posterior(X)
        max_scores = np.max(class_scores, axis=1, keepdims=True)
        unnormalized_probs = np.exp(class_scores - max_scores)
        probabilities = (
            unnormalized_probs /
            np.sum(unnormalized_probs, axis=1, keepdims=True)
        )
        return probabilities

    def predict(self, X):
        class_scores = self._calculate_log_posterior(X)
        best_class_indices = np.argmax(class_scores, axis=1)
        return self.classes[best_class_indices]

    def save(self, filepath):
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath):
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File model tidak ditemukan: {filepath}")
        with open(filepath, "rb") as f:
            model = pickle.load(f)
        if not isinstance(model, cls):
            raise TypeError(f"Objek yang dimuat bukan instance dari {cls.__name__}.")
        return model