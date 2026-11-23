import numpy as np


class GaussianNaiveBayes:

    def __init__(self, var_smoothing: float = 1e-9): #pastiin dulu kalau nilai smoothing < 0 
        if var_smoothing <= 0:
            raise ValueError("var_smoothing harus lebih besar dari 0.")
        self.var_smoothing = var_smoothing #Menyimpan parameter var_smoothing ke dalam objek model, supaya nilainya bisa dipakai saat training (fit())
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

