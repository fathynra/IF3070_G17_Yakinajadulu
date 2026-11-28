"""Regresi linear berganda menggunakan NumPy dan gradien batch penuh."""

import numpy as np


class LinearRegressionGD:
    """Minimalkan J = ||Xw + b - y||²/(2n) + penalti(w).

    Penalti adalah 0, alpha * ||w||²/2 (L2), atau alpha * ||w||_1 (L1).
    Alpha mengatur kekuatan penalti dan bias b selalu bebas penalti.
    Learning rate adalah besar langkah; None memilih kebalikan eigenvalue
    terbesar Hessian bagian halus. Berhenti jika perubahan maksimum parameter
    dibagi learning rate <= tol, atau setelah max_iter langkah.
    loss_history_[0] adalah loss awal; elemen berikutnya dicatat tiap langkah.
    """

    def __init__(self, penalty=None, alpha=0.0, learning_rate=None, max_iter=50000, tol=1e-7):
        if penalty not in (None, "l2", "l1"):
            raise ValueError("penalty harus None, 'l2', atau 'l1'.")
        if not np.isfinite(alpha) or alpha < 0 or (penalty is None and alpha != 0):
            raise ValueError("alpha harus hingga dan nonnegatif, serta 0 jika tanpa penalti.")
        if learning_rate is not None and (not np.isfinite(learning_rate) or learning_rate <= 0):
            raise ValueError("learning_rate harus hingga dan positif.")
        if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError("max_iter harus berupa bilangan bulat positif.")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol harus hingga dan nonnegatif.")
        self.penalty = penalty
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or min(X.shape) == 0 or y.shape != (len(X),):
            raise ValueError("X harus matriks (n, p) tak kosong dan y harus vektor (n,).")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X dan y harus berisi nilai hingga.")

        n, p = X.shape
        design = np.column_stack((X, np.ones(n)))
        y_mean = y.mean()
        centered_y = y - y_mean

        # Gradien batch D.T @ (D @ theta - centered_y) / n dapat dihitung
        # dari dua hasil kali tetap agar setiap iterasi tidak membaca ulang D.
        # Parikh & Boyd (2014), §7.1.1: https://web.stanford.edu/~boyd/papers/pdf/prox_algs.pdf
        hessian = design.T @ design / n
        cross = design.T @ centered_y / n
        if self.penalty == "l2":
            indices = np.arange(p)
            hessian[indices, indices] += self.alpha

        step = self.learning_rate
        if step is None:
            step = 1.0 / np.linalg.eigvalsh(hessian)[-1]
        threshold = step * self.alpha if self.penalty == "l1" else 0.0
        theta = np.zeros(p + 1)
        initial_loss = 0.5 * np.mean(centered_y**2)
        history = [initial_loss]

        for iteration in range(1, self.max_iter + 1):
            next_theta = theta - step * (hessian @ theta - cross)
            if threshold:
                # Langkah proximal gradient (ISTA) memakai soft-thresholding.
                weights = next_theta[:-1]
                weights[:] = np.sign(weights) * np.maximum(np.abs(weights) - threshold, 0)

            # Ekspansi kuadrat J; hessian sudah memuat penalti L2 bila dipakai.
            loss = initial_loss + next_theta @ (0.5 * (hessian @ next_theta) - cross)
            if self.penalty == "l1":
                loss += self.alpha * np.abs(next_theta[:-1]).sum()
            if not np.isfinite(loss):
                raise FloatingPointError("Loss tidak hingga. Coba learning_rate yang lebih kecil.")
            history.append(max(0.0, loss))  # Galat pembulatan dekat solusi eksak.
            update_size = np.max(np.abs(next_theta - theta)) / step
            theta = next_theta
            if update_size <= self.tol:
                break

        self.coef_ = theta[:-1]
        self.intercept_ = float(y_mean + theta[-1])
        self.learning_rate_ = float(step)
        self.n_iter_ = iteration
        self.converged_ = bool(update_size <= self.tol)
        self.loss_history_ = np.asarray(history)
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("Panggil fit sebelum predict.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.coef_) or not np.isfinite(X).all():
            raise ValueError("X harus matriks hingga dengan jumlah fitur yang sama seperti saat fit.")
        return X @ self.coef_ + self.intercept_
