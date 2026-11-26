import numpy as np
from utils import save_model, load_model
from sklearn.neighbors import KNeighborsClassifier

#knn from scratch
#intinya kan cari yang mirip sama data lain yang ada
class KNN:
    def __init__(self, n_neighbors=5, weighted=False, metric="euclidean", p=2):
        self.n_neighbors = n_neighbors
        self.weighted = weighted
        self.metric = metric
        self.p = p
        self.X_train = None
        self.y_train = None
        self.classes = None

    def fit(self, X, y):
        self.X_train = np.array(X, dtype=float)
        self.y_train = np.array(y)
        self.classes = np.unique(y)
        return self
#cari nilai k/jumlah tetangga terdekat
#hitung jarak data baru dengan data lama
#cari tetangga, yang jarak paling kecil
#voting nanti masuk kategori mana
#baru bisa prediksi

#knn with scikit learn
class KNNScikitLearn(KNeighborsClassifier):
    def __init__(self, n_neighbors=5, weights="uniform", metric="minkowski", p=2):
        super().__init__(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            p=p,
        )
