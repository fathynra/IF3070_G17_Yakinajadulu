import numpy as np
from utils import save_model, load_model
from sklearn.naive_bayes import GaussianNB

# naive bayes from scratch
# dipakai untuk ngitung peluang tiap kelas berdasarkan kemunculan fitur (pakai log biar ga underflow) 
# fit, _joint_log_likelihood, predict_proba, predict: menangani fitur numerik dan kategorikal
class NaiveBayes:
    def __init__(self, alpha=1.0, var_smoothing=1e-9, weighted=False):
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.weighted = weighted
        self.classes = None

    # bonus #5: hitung bobot fitur pakai Mutual Information (fitur yang lebih ngaruh ke target bobotnya lebih besar)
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
            m = joint > 0
            mi = np.sum(joint[m] * np.log(joint[m] / (px[:, None] * py[None, :])[m]))
            weights.append(max(mi, 1e-6))

        w = np.array(weights)
        return w / np.mean(w)

    # hitung prior tiap kelas + parameter distribusi fitur (mean & varians untuk numerik, peluang untuk kategorikal)
    def fit(self, X_num, X_cat, y):
        X_num = np.asarray(X_num, dtype=float) if X_num is not None else np.empty((len(y), 0))
        X_cat = np.asarray(X_cat) if X_cat is not None else np.empty((len(y), 0))
        y = np.asarray(y)
        self.classes = np.unique(y)
        self.class_log_prior_ = np.log([np.mean(y == c) for c in self.classes])
        # distribusi Gaussian untuk fitur numerik
        if X_num.shape[1] > 0:
            self.theta_ = np.array([X_num[y == c].mean(axis=0) for c in self.classes])
            self.var_ = np.array([X_num[y == c].var(axis=0) for c in self.classes]) + self.var_smoothing

        # distribusi Categorical + Laplace smoothing untuk fitur kategorikal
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

        # kalau weighted=True pakai bobot MI, kalau False semua fitur bobotnya 1 (standar)
        n_feat = X_num.shape[1] + X_cat.shape[1]
        self.feature_weights_ = self._compute_mi_weights(X_num, X_cat, y) if self.weighted else np.ones(n_feat)
        return self

    # jumlahin log-prior + log-likelihood tiap fitur buat data baru
    def _joint_log_likelihood(self, X_num, X_cat):
        X_num = np.asarray(X_num, dtype=float) if X_num is not None else np.empty((len(X_cat), 0))
        X_cat = np.asarray(X_cat) if X_cat is not None else np.empty((len(X_num), 0))
        n = len(X_num) if X_num.shape[1] > 0 else len(X_cat)
        jll = np.tile(self.class_log_prior_, (n, 1))

        if X_num.shape[1] > 0:
            w_num = self.feature_weights_[:X_num.shape[1]]
            for i in range(len(self.classes)):
                log_p = -0.5 * (np.log(2 * np.pi * self.var_[i]) + ((X_num - self.theta_[i]) ** 2) / self.var_[i])
                jll[:, i] += log_p @ w_num

        w_cat = self.feature_weights_[X_num.shape[1]:]
        for j in range(X_cat.shape[1]):
            cats, log_p = self.cat_cats_[j], self.cat_log_prob_[j]
            unseen = np.log(self.alpha / (len(cats) * self.alpha + 1.0))
            cmap = {cat: idx for idx, cat in enumerate(cats)}
            idx = np.array([cmap.get(v, -1) for v in X_cat[:, j]])
            for i in range(len(self.classes)):
                jll[:, i] += w_cat[j] * np.where(idx >= 0, log_p[i, idx], unseen)
        return jll

    # konversi log-likelihood jadi probabilitas (pakai log-sum-exp biar stabil)
    def predict_proba(self, X_num, X_cat):
        jll = self._joint_log_likelihood(X_num, X_cat)
        m = np.max(jll, axis=1, keepdims=True)
        return np.exp(jll - (m + np.log(np.sum(np.exp(jll - m), axis=1, keepdims=True))))

    # pilih kelas dengan peluang paling besar
    def predict(self, X_num, X_cat):
        return self.classes[np.argmax(self._joint_log_likelihood(X_num, X_cat), axis=1)]

# pembanding naive bayes with scikit learn
class NaiveBayesScikitLearn(GaussianNB):
    def __init__(self, priors=None, var_smoothing=1e-9):
        super().__init__(
            priors=priors,
            var_smoothing=var_smoothing,
        )