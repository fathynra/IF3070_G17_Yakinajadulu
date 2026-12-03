import numpy as np
from sklearn.naive_bayes import GaussianNB

# penyelesaiannya dibikin numerik 
# 
# Implementasi Mixed Naive Bayes (Gaussian + Categorical) from scratch
class NaiveBayes:
    def __init__(self, alpha=1.0, var_smoothing=1e-9, weighted=False):
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.weighted = weighted
        self.classes = None

    # Referensi Bonus #5: Lee et al., "Calculating Feature Weights in Naive Bayes with Kullback-Leibler Measure", IEEE ICDM 2011
    def _compute_mi_weights(self, X_num, X_cat, y, n_bins=10):
        _, y_idx = np.unique(y, return_inverse=True)
        py = np.bincount(y_idx) / len(y)

        cols = [
            np.digitize(X_num[:, j], np.histogram_bin_edges(X_num[:, j], bins=n_bins)[:-1])
            for j in range(X_num.shape[1])
        ]
        cols += [
            np.unique(X_cat[:, j], return_inverse=True)[1]
            for j in range(X_cat.shape[1])
        ]

        weights = []
        for col in cols:
            _, x_idx = np.unique(col, return_inverse=True)
            px = np.bincount(x_idx) / len(y)
            joint = np.zeros((len(px), len(py)))
            np.add.at(joint, (x_idx, y_idx), 1.0 / len(y))
            mask = joint > 0
            mi = np.sum(joint[mask] * np.log(
                joint[mask] / (px[:, None] * py[None, :])[mask]
            ))
            weights.append(max(mi, 1e-6))

        if not weights:
            return np.ones(0)
        weights = np.array(weights)
        return weights / np.mean(weights)

    # Hitung prior kelas serta parameter distribusi fitur numerik dan kategorikal
    def fit(self, X_num, X_cat, y):
        y = np.asarray(y)
        X_num = np.asarray(X_num, dtype=float) if X_num is not None else np.empty((len(y), 0))
        X_cat = np.asarray(X_cat) if X_cat is not None else np.empty((len(y), 0))
        self.classes = np.unique(y)
        self.class_count_ = np.array([np.sum(y == c) for c in self.classes])
        self.class_log_prior_ = np.log(self.class_count_ / len(y))

        if X_num.shape[1] > 0:
            self.theta_ = np.array([X_num[y == c].mean(axis=0) for c in self.classes])
            self.var_ = np.array([X_num[y == c].var(axis=0) for c in self.classes])
            self.var_ += self.var_smoothing

        self.cat_cats_, self.cat_log_prob_ = [], []
        for j in range(X_cat.shape[1]):
            cats = np.unique(X_cat[:, j])
            self.cat_cats_.append(cats)
            probs = np.array([
                (np.array([np.sum(X_cat[y == c, j] == cat) for cat in cats]) + self.alpha)
                / (np.sum(y == c) + self.alpha * len(cats))
                for c in self.classes
            ])
            self.cat_log_prob_.append(np.log(probs))

        n_feat = X_num.shape[1] + X_cat.shape[1]
        self.feature_weights_ = (
            self._compute_mi_weights(X_num, X_cat, y)
            if self.weighted else np.ones(n_feat)
        )
        return self

    # Jumlahkan log-prior dan log-likelihood terboboti untuk setiap kelas
    def _joint_log_likelihood(self, X_num, X_cat):
        X_num = np.asarray(X_num, dtype=float) if X_num is not None else np.empty((len(X_cat), 0))
        X_cat = np.asarray(X_cat) if X_cat is not None else np.empty((len(X_num), 0))
        n = len(X_num) if X_num.shape[1] > 0 else len(X_cat)
        jll = np.tile(self.class_log_prior_, (n, 1))

        if X_num.shape[1] > 0:
            w_num = self.feature_weights_[:X_num.shape[1]]
            for i in range(len(self.classes)):
                log_p = -0.5 * (
                    np.log(2 * np.pi * self.var_[i])
                    + ((X_num - self.theta_[i]) ** 2) / self.var_[i]
                )
                jll[:, i] += log_p @ w_num

        w_cat = self.feature_weights_[X_num.shape[1]:]
        for j in range(X_cat.shape[1]):
            cats, log_p = self.cat_cats_[j], self.cat_log_prob_[j]
            class_counts = self.class_count_
            unseen_log_prob = np.log(
                self.alpha / (class_counts + self.alpha * len(cats))
            )
            category_map = {cat: idx for idx, cat in enumerate(cats)}
            idx = np.array([category_map.get(value, -1) for value in X_cat[:, j]])
            for i in range(len(self.classes)):
                values = np.full(len(idx), unseen_log_prob[i])
                known = idx >= 0
                values[known] = log_p[i, idx[known]]
                jll[:, i] += w_cat[j] * values
        return jll

    # Konversi joint log-likelihood menjadi probabilitas menggunakan log-sum-exp
    def predict_proba(self, X_num, X_cat):
        jll = self._joint_log_likelihood(X_num, X_cat)
        max_log = np.max(jll, axis=1, keepdims=True)
        log_norm = max_log + np.log(np.sum(np.exp(jll - max_log), axis=1, keepdims=True))
        return np.exp(jll - log_norm)

    # Pilih kelas dengan nilai joint log-likelihood tertinggi (predict -> sumbisi kaggle)
    def predict(self, X_num, X_cat):
        return self.classes[np.argmax(self._joint_log_likelihood(X_num, X_cat), axis=1)]


# scikit-learn dipakai pada Gaussian NB
class NaiveBayesScikitLearn(GaussianNB):
    def __init__(self, priors=None, var_smoothing=1e-9):
        super().__init__(
            priors=priors,
            var_smoothing=var_smoothing,
        )