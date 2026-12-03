import numpy as np
from numpy.typing import NDArray
from sklearn.naive_bayes import GaussianNB

class NaiveBayes:
    def __init__(self, alpha=1.0, var_smoothing=1e-9):
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.classes = None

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

        return self

    def _joint_log_likelihood(self, X_num, X_cat):
        X_num = np.asarray(X_num, dtype=float) if X_num is not None else np.empty((len(X_cat), 0))
        X_cat = np.asarray(X_cat) if X_cat is not None else np.empty((len(X_num), 0))
        n = len(X_num) if X_num.shape[1] > 0 else len(X_cat)
        jll = np.tile(self.class_log_prior_, (n, 1))

        if X_num.shape[1] > 0:
            for i in range(len(self.classes)):
                log_p = -0.5 * (
                    np.log(2 * np.pi * self.var_[i])
                    + ((X_num - self.theta_[i]) ** 2) / self.var_[i]
                )
                jll[:, i] += log_p.sum(axis=1)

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
                jll[:, i] += values
        return jll

    def predict_proba(self, X_num, X_cat):
        jll = self._joint_log_likelihood(X_num, X_cat)
        max_log = np.max(jll, axis=1, keepdims=True)
        log_norm = max_log + np.log(np.sum(np.exp(jll - max_log), axis=1, keepdims=True))
        return np.exp(jll - log_norm)

    def predict(self, X_num, X_cat):
        return self.classes[np.argmax(self._joint_log_likelihood(X_num, X_cat), axis=1)]


class NaiveBayesScikitLearn(GaussianNB):
    def __init__(self, priors=None, var_smoothing=1e-9):
        super().__init__(
            priors=priors,
            var_smoothing=var_smoothing,
        )


def fit_gaussian_nb(
    values: NDArray[np.float64], labels: NDArray[np.int64], relative_smoothing: float,
) -> NaiveBayes:
    """Convert relative smoothing to an absolute variance before fitting."""
    maximum_variance: float = float(np.var(values, axis=0).max())
    if not np.isfinite(values).all() or maximum_variance <= 0 or relative_smoothing <= 0:
        raise ValueError('Gaussian NB memerlukan matriks finite, variansi positif dan smoothing positif.')
    model: NaiveBayes = NaiveBayes(alpha=1.0, var_smoothing=relative_smoothing * maximum_variance)
    return model.fit(values.copy(), None, labels.copy())


def nb_probabilities(model: NaiveBayes, values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the probability of phishing for each row."""
    positive_index: int = int(np.flatnonzero(model.classes == 1)[0])
    return np.asarray(model.predict_proba(values, None)[:, positive_index], dtype=np.float64)
