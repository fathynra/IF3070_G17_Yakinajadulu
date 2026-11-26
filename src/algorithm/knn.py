#knn from scratch

#knn with scikit learn
from sklearn.neighbors import KNeighborsClassifier


class KNNScikitLearn(KNeighborsClassifier):
    def __init__(self, n_neighbors=5, weights="uniform", metric="minkowski", p=2):
        super().__init__(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            p=p,
        )
