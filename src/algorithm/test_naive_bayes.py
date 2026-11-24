import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR if CURRENT_DIR.name == "src" else CURRENT_DIR.parent

for candidate_dir in [CURRENT_DIR, CURRENT_DIR / "algorithm", SRC_DIR, SRC_DIR / "algorithm"]:
    if (candidate_dir / "naive_bayes.py").exists() and str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))

from naive_bayes import GaussianNaiveBayes

RANDOM_SEED = 42
TEST_RATIO = 0.20
TARGET_COL = "target"
ID_COL = "id"
DATASET_FILE = SRC_DIR / "dataset" / "klasifikasi_phishing" / "train.csv"


def load_phishing_data() -> tuple[pd.DataFrame, pd.Series]:
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"File dataset tidak ditemukan di: {DATASET_FILE}")

    data = pd.read_csv(DATASET_FILE)
    if TARGET_COL not in data.columns:
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ada di dataset.")

    drop_cols = [TARGET_COL]
    if ID_COL in data.columns:
        drop_cols.append(ID_COL)

    X = data.drop(columns=drop_cols).select_dtypes(include=[np.number])
    y = data[TARGET_COL]

    if X.empty or X.shape[1] == 0:
        raise ValueError("Tidak ada fitur numerik yang bisa dipakai.")
    if y.isna().any():
        raise ValueError("Masih ada nilai kosong di kolom target.")
    if y.nunique() < 2:
        raise ValueError("Target harus punya minimal 2 kelas.")

    print("=== INFO DATASET ===")
    print(f"Total baris : {len(data)}")
    print(f"Jumlah fitur: {X.shape[1]}")
    print(f"Sebaran target:\n{y.value_counts().sort_index()}\n")
    return X, y


def split_train_test(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    print("=== SPLIT DATA ===")
    print(f"Train: {len(X_train)} baris | Test: {len(X_test)} baris\n")
    return X_train, X_test, y_train, y_test


def preprocess_separate(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    all_nan_cols = [col for col in X_train.columns if X_train[col].isna().all()]
    if all_nan_cols:
        raise ValueError(f"Ada kolom yang seluruhnya NaN di X_train: {all_nan_cols}")

    imputer = SimpleImputer(strategy="median")
    X_train_processed = np.asarray(imputer.fit_transform(X_train), dtype=np.float64)
    X_test_processed = np.asarray(imputer.transform(X_test), dtype=np.float64)

    print("=== PREPROCESSING ===")
    print("Missing value diisi pakai median X_train saja (train & test dipisah).\n")
    return X_train_processed, X_test_processed


def verify_save_load(model: GaussianNaiveBayes, X_test: np.ndarray, expected_proba: np.ndarray) -> bool:
    temp_model_file = CURRENT_DIR / "temp_nb_model.pkl"
    try:
        with open(temp_model_file, "wb") as f:
            pickle.dump(model, f)
        with open(temp_model_file, "rb") as f:
            loaded_model = pickle.load(f)
        return bool(np.allclose(expected_proba, loaded_model.predict_proba(X_test)))
    finally:
        if temp_model_file.exists():
            os.remove(temp_model_file)


def run_evaluation(X_train: np.ndarray, y_train, X_test: np.ndarray, y_test):
    y_train_arr = np.asarray(y_train).ravel()
    y_test_arr = np.asarray(y_test).ravel()

    nb_scratch = GaussianNaiveBayes().fit(X_train, y_train_arr)
    nb_sklearn = SklearnGaussianNB().fit(X_train, y_train_arr)

    pred_scratch = nb_scratch.predict(X_test)
    pred_sklearn = nb_sklearn.predict(X_test)
    proba_scratch = nb_scratch.predict_proba(X_test)
    proba_sklearn = nb_sklearn.predict_proba(X_test)

    pred_agreement = np.mean(np.asarray(pred_scratch) == np.asarray(pred_sklearn))
    proba_close = np.allclose(proba_scratch, proba_sklearn)

    print("=== HASIL EVALUASI ===")
    print(f"Akurasi Scratch         : {accuracy_score(y_test_arr, pred_scratch):.6f}")
    print(f"Akurasi Sklearn         : {accuracy_score(y_test_arr, pred_sklearn):.6f}")
    print(f"Kecocokan Prediksi      : {pred_agreement * 100:.2f}%")
    print(f"Probabilitas Mirip (allclose): {proba_close}")

    classes = np.asarray(nb_scratch.classes)
    if len(classes) == 2 and proba_scratch.ndim == 2 and proba_scratch.shape[1] == 2:
        pos_class = classes[1]
        y_test_binary = (y_test_arr == pos_class).astype(int)
        if np.unique(y_test_binary).size == 2:
            print(f"ROC AUC Scratch ({pos_class}) : {roc_auc_score(y_test_binary, proba_scratch[:, 1]):.6f}")
            print(f"ROC AUC Sklearn ({pos_class}) : {roc_auc_score(y_test_binary, proba_sklearn[:, 1]):.6f}")

    print("\nClassification Report (Scratch):")
    print(classification_report(y_test_arr, pred_scratch, zero_division=0))

    is_identical = verify_save_load(nb_scratch, X_test, proba_scratch)
    print(f"Cek save/load identik   : {is_identical}")


def main():
    X, y = load_phishing_data()
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    X_train_clean, X_test_clean = preprocess_separate(X_train, X_test)
    run_evaluation(X_train_clean, y_train, X_test_clean, y_test)


if __name__ == "__main__":
    main()