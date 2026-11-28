import numpy as np
from utils import save_model, load_model


#linear regression from scratch
#cari garis yang paling mendekati data training
#prediksi dihitung dari intercept + bobot * fitur
class LinearRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000,
                 regularization=None, alpha=0.01, batch_size=None):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.alpha = alpha
        self.batch_size = batch_size

        self.weights = None
        self.intercept = 0
        self.mean = None
        self.std = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        #standardisasi fitur numerik
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)
        self.std[self.std == 0] = 1
        X = (X - self.mean) / self.std

        n_samples, n_features = X.shape

        #inisialisasi bobot dan intercept
        self.weights = np.zeros(n_features)
        self.intercept = 0

        #tentukan jumlah data dalam setiap batch
        batch_size = self.batch_size
        if batch_size is None:
            batch_size = n_samples

        batch_size = min(batch_size, n_samples)

        #gradient descent untuk mencari bobot terbaik
        rng = np.random.default_rng(42)

        for _ in range(self.n_iterations):
            #acak urutan data untuk mini-batch
            indices = rng.permutation(n_samples)

            for start in range(0, n_samples, batch_size):
                batch_indices = indices[start:start + batch_size]

                X_batch = X[batch_indices]
                y_batch = y[batch_indices]

                #hitung prediksi dan error
                predictions = X_batch @ self.weights + self.intercept
                errors = predictions - y_batch

                #hitung gradient bobot dan intercept
                dw = 2 * (X_batch.T @ errors) / len(y_batch)
                db = 2 * np.sum(errors) / len(y_batch)

                #tambahkan regularisasi pada bobot
                if self.regularization == "l1":
                    dw += self.alpha * np.sign(self.weights)
                elif self.regularization == "l2":
                    dw += 2 * self.alpha * self.weights

                #update bobot dan intercept
                #intercept tidak ikut regularisasi
                self.weights -= self.learning_rate * dw
                self.intercept -= self.learning_rate * db

        return self

    #prediksi nilai dari data baru
    def predict(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        #standardisasi menggunakan data training
        X = (X - self.mean) / self.std

        return X @ self.weights + self.intercept

    #hitung R-squared
    def score(self, X, y):
        y = np.asarray(y, dtype=float).reshape(-1)
        predictions = self.predict(X)

        ss_res = np.sum((y - predictions) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)

        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0

        return 1 - (ss_res / ss_tot)

    def save(self, filepath):
        save_model(self, filepath)

    @classmethod
    def load(cls, filepath):
        return load_model(filepath)


#linear regression dengan scikit-learn
from sklearn.linear_model import (
    LinearRegression as SklearnLinearRegression,
    Ridge,
    Lasso
)


class LinearRegressionScikitLearn(SklearnLinearRegression):
    def __init__(self):
        super().__init__()


class RidgeScikitLearn(Ridge):
    def __init__(self, alpha=1.0):
        super().__init__(alpha=alpha)


class LassoScikitLearn(Lasso):
    def __init__(self, alpha=1.0, max_iter=1000):
        super().__init__(alpha=alpha, max_iter=max_iter)