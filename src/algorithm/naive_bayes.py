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
