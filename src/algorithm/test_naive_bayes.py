import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR if CURRENT_DIR.name == "src" else CURRENT_DIR.parent
ROOT_DIR = SRC_DIR.parent
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for candidate_dir in [CURRENT_DIR, SRC_DIR, SRC_DIR / "algorithm", SRC_DIR / "utils"]:
    if str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))

from naive_bayes import GaussianNaiveBayes
from utils import evaluate_classifier, compare_models, save_model, load_model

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
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ditemukan di dataset.")

    drop_cols = [TARGET_COL]
    if ID_COL in data.columns:
        drop_cols.append(ID_COL)

    X = data.drop(columns=drop_cols).select_dtypes(include=[np.number])
    y = data[TARGET_COL]

    if X.empty or X.shape[1] == 0:
        raise ValueError("Tidak ada fitur numerik yang dapat digunakan.")
    if y.isna().any():
        raise ValueError("Terdapat nilai kosong pada kolom target.")
    if y.nunique() < 2:
        raise ValueError("Target harus memiliki minimal 2 kelas.")

    print("=== INFORMASI DATASET PHISHING ===")
    print(f"Lokasi File        : {DATASET_FILE}")
    print(f"Total Sampel       : {len(data)} baris")
    print(f"Jumlah Fitur       : {X.shape[1]} kolom")
    print(f"Distribusi Target  :\n{y.value_counts().sort_index()}\n")
    return X, y


def split_train_test(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    print("=== TRAIN - TEST SPLIT ===")
    print(f"Train Set : {len(X_train)} baris")
    print(f"Test Set  : {len(X_test)} baris\n")
    return X_train, X_test, y_train, y_test


def preprocess_separate(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    all_nan_cols = [col for col in X_train.columns if X_train[col].isna().all()]
    if all_nan_cols:
        raise ValueError(f"Terdapat kolom yang seluruhnya NaN di train set: {all_nan_cols}")

    imputer = SimpleImputer(strategy="median")
    X_train_processed = np.asarray(imputer.fit_transform(X_train), dtype=np.float64)
    X_test_processed = np.asarray(imputer.transform(X_test), dtype=np.float64)

    print("=== PREPROCESSING ===")
    print("Imputasi missing values dilakukan menggunakan median train set secara terpisah.\n")
    return X_train_processed, X_test_processed


def run_pipeline():
    X, y = load_phishing_data()
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    X_train_clean, X_test_clean = preprocess_separate(X_train, X_test)

    nb_scratch = GaussianNaiveBayes()
    nb_sklearn = SklearnGaussianNB()

    res_scratch = evaluate_classifier(
        nb_scratch,
        X_train_clean,
        y_train,
        X_test_clean,
        y_test,
        model_name="GaussianNB (From Scratch)",
        pos_label=1,
    )

    res_sklearn = evaluate_classifier(
        nb_sklearn,
        X_train_clean,
        y_train,
        X_test_clean,
        y_test,
        model_name="GaussianNB (Scikit-Learn)",
        pos_label=1,
    )

    df_compare = compare_models([res_scratch, res_sklearn])
    print("\n=== TABEL PERBANDINGAN MODEL ===")
    print(df_compare.to_string(index=False))

    pred_agreement = np.mean(res_scratch["y_pred"] == res_sklearn["y_pred"])
    proba_allclose = np.allclose(res_scratch["y_proba"], res_sklearn["y_proba"])
    print(f"\nPersentase Kesamaan Prediksi : {pred_agreement * 100:.2f}%")
    print(f"Probabilitas Posterior Identik : {proba_allclose}")

    model_save_path = OUTPUT_DIR / "gaussian_naive_bayes_model.pkl"
    nb_scratch.save(model_save_path)
    loaded_nb = GaussianNaiveBayes.load(model_save_path)
    loaded_proba = loaded_nb.predict_proba(X_test_clean)
    is_save_load_valid = bool(np.allclose(res_scratch["y_proba"], loaded_proba))
    print(f"Verifikasi Save/Load Berhasil & Identik: {is_save_load_valid}")


if __name__ == "__main__":
    run_pipeline()
