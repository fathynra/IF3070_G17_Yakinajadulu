import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from algorithm.utils import save_model, load_model

#knn from scratch
#intinya kan cari yang mirip sama data lain yang ada
class KNN:
    # KNN dari scratch. Referensi [4], hlm. 9/11/14; [21].
    # Sumber: https://arxiv.org/html/2004.04523v2

    def __init__(self, n_neighbors=5, weighted=False, metric="euclidean", p=2):
        self.n_neighbors = n_neighbors
        self.weighted = weighted
        self.metric = metric
        self.p = p
        self.X_train = None
        self.y_train = None
        self.classes = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.X_train = X
        self.y_train = y
        self.classes = np.unique(y)
        return self

#cari nilai k/jumlah tetangga terdekat
    def get_neighbors(self, x):
        distances = self.calculate_distances(x)
        k = min(self.n_neighbors, len(self.X_train))
        indices = np.argsort(distances)[:k]
        return indices, distances[indices]

#hitung jarak data baru dengan data lama
    def calculate_distances(self, x):
        diff = self.X_train - x

        if self.metric == "manhattan":
            return np.sum(np.abs(diff), axis=1)
        elif self.metric == "minkowski":
            return np.sum(np.abs(diff) ** self.p, axis=1) ** (1 / self.p)
        else:
            return np.sqrt(np.sum(diff ** 2, axis=1))

#cari tetangga, yang jarak paling kecil
    def pred_prob(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        probabilities = []

        for x in X:
            indices, distances = self.get_neighbors(x)
            labels = self.y_train[indices]

#voting nanti masuk kategori mana
            if self.weighted:
                if np.any(distances == 0):
                    weights = (distances == 0).astype(float)
                else:
                    weights = 1 / distances
            else:
                weights = np.ones(len(indices))

            class_weights = []

            for label in self.classes:
                class_weights.append(np.sum(weights[labels == label]))

            class_weights = np.array(class_weights)
            probabilities.append(class_weights / np.sum(class_weights))

        return np.array(probabilities)

#baru bisa prediksi
    def predict(self, X):
        probabilities = self.pred_prob(X)
        return self.classes[np.argmax(probabilities, axis=1)]

    def score(self, X, y):
        return np.mean(self.predict(X) == np.asarray(y))

    def save(self, filepath):
        save_model(self, filepath)

    @classmethod
    def load(cls, filepath):
        return load_model(filepath)


#knn with scikit learn
class KNNScikitLearn(KNeighborsClassifier):
    def __init__(self, n_neighbors=5, weights="uniform", metric="minkowski", p=2):
        super().__init__(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            p=p,
        )
