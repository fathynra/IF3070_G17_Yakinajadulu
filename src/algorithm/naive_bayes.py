"""
Implementasi Gaussian Naive Bayes from Scratch untuk Klasifikasi

Referensi:
[1] N. U. Maulidevi, "Bayes Net," IF3170 Inteligensi Artifisial, Edunex ITB, 2024.
[2] N. U. Maulidevi, "Introduction to Learning and Supervised Learning," IF3170 Inteligensi Artifisial, Edunex ITB, 2026.
[3] T. M. Mitchell, "Machine Learning," McGraw-Hill, 1997, Chapter 6: Bayesian Learning.

Rumus Matematis:
1. Teorema Bayes:
   P(Y = c | X) = (P(Y = c) * P(X | Y = c)) / P(X)
   Karena asumsi conditional independence:
   P(X | Y = c) = prod_{j=1}^d P(X_j | Y = c)

2. Gaussian Likelihood:
   P(X_j = x_j | Y = c) = (1 / sqrt(2 * pi * sigma_{cj}^2)) * exp(- (x_j - mu_{cj})^2 / (2 * sigma_{cj}^2))

3. Log-Posterior (untuk stabilitas numerik & mencegah underflow):
   ln P(Y = c | X) prop ln P(Y = c) - 0.5 * sum_{j=1}^d ln(2 * pi * sigma_{cj}^2) - 0.5 * sum_{j=1}^d ((X_j - mu_{cj})^2 / sigma_{cj}^2)

4. Variance Smoothing:
   sigma_{cj}^2 = sigma_{cj}^2 + (var_smoothing * max(variance_X))
"""

import os
import pickle
from pathlib import Path
from typing import Self
import numpy as np


class GaussianNaiveBayes:
    """
    Model Gaussian Naive Bayes untuk fitur kontinu.

    Parameter:
    -----------
    var_smoothing : float, default=1e-9
        Porsi variansi terbesar dari semua fitur yang ditambahkan ke variansi
        fitur untuk perhitungan stabilitas numerik (mencegah pembagian nol).
    """

    def __init__(self, var_smoothing: float = 1e-9):
        if var_smoothing <= 0:
            raise ValueError("var_smoothing harus lebih besar dari 0.")
        self.var_smoothing = var_smoothing
        self.classes: np.ndarray | None = None
        self.log_class_prior: np.ndarray | None = None
        self.feature_mean: np.ndarray | None = None
        self.feature_variance: np.ndarray | None = None
        self.n_features: int | None = None

    def fit(self, X, y) -> Self:
        """
        Melatih model Gaussian Naive Bayes dengan menghitung mean, variansi,
        dan log-prior untuk tiap kelas.

        Parameter:
        -----------
        X : array-like berukuran (n_samples, n_features)
            Data fitur masukan kontinu.
        y : array-like berukuran (n_samples,)
            Label kelas target.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        # Validasi dimensi dan integritas data
        if X.ndim != 2:
            raise ValueError("X harus berupa data dua dimensi.")
        if y.ndim != 1:
            raise ValueError("y harus berupa data satu dimensi.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("Jumlah baris data X dan target y harus sama.")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("Data training tidak boleh kosong.")
        if not np.all(np.isfinite(X)):
            raise ValueError("X masih mengandung nilai kosong (NaN) atau tidak terhingga (Inf).")
        if not np.all(np.isfinite(y)):
            raise ValueError("y mengandung nilai yang tidak valid.")

        self.classes, class_counts = np.unique(y, return_counts=True)
        n_classes = len(self.classes)
        self.n_features = X.shape[1]

        # 1. Menghitung Log Prior: ln P(Y = c) = ln(N_c / N)
        self.log_class_prior = np.log(class_counts / len(y))

        # Inisialisasi parameter mean dan variansi
        self.feature_mean = np.zeros((n_classes, self.n_features), dtype=np.float64)
        self.feature_variance = np.zeros((n_classes, self.n_features), dtype=np.float64)

        # Menghitung variance smoothing absolut untuk stabilitas
        max_feature_variance = np.var(X, axis=0).max()
        smoothing_value = (
            self.var_smoothing * max_feature_variance
            if max_feature_variance > 0
            else self.var_smoothing
        )

        # 2. Menghitung mu_{cj} dan sigma_{cj}^2 untuk tiap kelas
        for class_idx, class_label in enumerate(self.classes):
            class_data = X[y == class_label]
            self.feature_mean[class_idx, :] = np.mean(class_data, axis=0)
            self.feature_variance[class_idx, :] = (
                np.var(class_data, axis=0) + smoothing_value
            )

        return self

    def _calculate_log_posterior(self, X) -> np.ndarray:
        """
        Menghitung unnormalized log-posterior score untuk setiap kelas:
        ln P(Y = c | X) prop ln P(Y = c) + ln P(X | Y = c)
        """
        if self.classes is None:
            raise ValueError("Model harus dilatih menggunakan fit() terlebih dahulu sebelum inferensi.")

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("X harus berupa data dua dimensi.")
        if X.shape[1] != self.n_features:
            raise ValueError(
                f"Jumlah fitur X ({X.shape[1]}) tidak sesuai dengan data training ({self.n_features})."
            )
        if X.shape[0] == 0:
            raise ValueError("Data prediksi tidak boleh kosong.")
        if not np.all(np.isfinite(X)):
            raise ValueError("X mengandung nilai kosong (NaN) atau tidak terhingga (Inf).")

        n_samples = X.shape[0]
        n_classes = len(self.classes)
        class_scores = np.zeros((n_samples, n_classes), dtype=np.float64)

        # Vektorisasi perhitungan log-likelihood Gaussian untuk setiap kelas
        for class_idx in range(n_classes):
            prior = self.log_class_prior[class_idx]
            mean = self.feature_mean[class_idx, :]
            variance = self.feature_variance[class_idx, :]

            # Konstanta normalisasi: -0.5 * sum(ln(2 * pi * sigma^2))
            log_constant = -0.5 * np.sum(np.log(2.0 * np.pi * variance))

            # Komponen eksponen: -0.5 * sum((x - mu)^2 / sigma^2)
            log_squared_diff = -0.5 * np.sum(((X - mean) ** 2) / variance, axis=1)

            # Log-Likelihood = log_constant + log_squared_diff
            log_likelihood = log_constant + log_squared_diff
            class_scores[:, class_idx] = prior + log_likelihood

        return class_scores

    def predict_proba(self, X) -> np.ndarray:
        """
        Menghitung probabilitas posterior P(Y = c | X) menggunakan Softmax /
        Log-Sum-Exp trick untuk mencegah underflow numerik.
        """
        class_scores = self._calculate_log_posterior(X)
        max_scores = np.max(class_scores, axis=1, keepdims=True)
        unnormalized_probs = np.exp(class_scores - max_scores)
        probabilities = unnormalized_probs / np.sum(unnormalized_probs, axis=1, keepdims=True)
        return probabilities

    def predict(self, X) -> np.ndarray:
        """
        Memprediksi kelas dengan log-posterior maksimum (Maximum A Posteriori / MAP).
        """
        class_scores = self._calculate_log_posterior(X)
        best_class_indices = np.argmax(class_scores, axis=1)
        return self.classes[best_class_indices]

    def save(self, filepath: str | Path) -> None:
        """
        Menyimpan model ke dalam berkas pickle (Spesifikasi Poin 6).
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath: str | Path) -> "GaussianNaiveBayes":
        """
        Memuat model dari berkas pickle (Spesifikasi Poin 6).
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Berkas model tidak ditemukan di: {filepath}")
        with open(filepath, "rb") as f:
            model = pickle.load(f)
        if not isinstance(model, cls):
            raise TypeError(f"Objek yang dimuat bukan instans dari {cls.__name__}")
        return model
