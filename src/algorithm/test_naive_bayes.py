import sys, time, numpy as np, pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR if CURRENT_DIR.name == "src" else CURRENT_DIR.parent
ROOT_DIR = SRC_DIR.parent
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for candidate_dir in [CURRENT_DIR, SRC_DIR, SRC_DIR / "algorithm", SRC_DIR / "models", SRC_DIR / "utils"]:
    if str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))

from naive_bayes import NaiveBayes, NaiveBayesScikitLearn
from utils import save_model, load_model

RANDOM_SEED = 42
TEST_RATIO = 0.20
TARGET_COL = "target"
ID_COL = "id"

DATASET_DIR = SRC_DIR / "dataset" / "klasifikasi_phishing"
TRAIN_FILE = DATASET_DIR / "train.csv"
TEST_FILE = DATASET_DIR / "test.csv"
SAMPLE_SUB_FILE = DATASET_DIR / "sample_submission.csv"


def load_phishing_data() -> tuple[pd.DataFrame, pd.Series]:
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"File train dataset tidak ditemukan di: {TRAIN_FILE}")

    data = pd.read_csv(TRAIN_FILE)
    if TARGET_COL not in data.columns:
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ditemukan di dataset.")

    drop_cols = [c for c in (TARGET_COL, ID_COL) if c in data.columns]
    X = data.drop(columns=drop_cols)
    y = data[TARGET_COL]

    if X.empty or X.shape[1] == 0:
        raise ValueError("Tidak ada fitur yang dapat digunakan.")
    if y.isna().any():
        raise ValueError("Terdapat nilai kosong pada kolom target.")
    if y.nunique() < 2:
        raise ValueError("Target harus memiliki minimal 2 kelas.")

    print("=== INFORMASI DATASET PHISHING ===")
    print(f"Lokasi File       : {TRAIN_FILE}")
    print(f"Total Sampel      : {len(data)} baris")
    print(f"Jumlah Fitur      : {X.shape[1]} kolom")
    print(f"Distribusi Target :\n{y.value_counts().sort_index()}\n")
    return X, y


def preprocess_features(X_train: pd.DataFrame, X_eval: pd.DataFrame, verbose: bool = True):
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    # Imputasi fitur numerik (fit hanya di train, transform di eval/test)
    if num_cols:
        num_imputer = SimpleImputer(strategy="median")
        X_train_num = np.asarray(num_imputer.fit_transform(X_train[num_cols]), dtype=np.float64)
        X_eval_num = np.asarray(num_imputer.transform(X_eval[num_cols]), dtype=np.float64)
    else:
        X_train_num = np.empty((len(X_train), 0), dtype=np.float64)
        X_eval_num = np.empty((len(X_eval), 0), dtype=np.float64)

    # Imputasi fitur kategorikal (fit hanya di train, transform di eval/test)
    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X_train_cat = cat_imputer.fit_transform(X_train[cat_cols])
        X_eval_cat = cat_imputer.transform(X_eval[cat_cols])

        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_train_sk = np.hstack([X_train_num, enc.fit_transform(X_train_cat)])
        X_eval_sk = np.hstack([X_eval_num, enc.transform(X_eval_cat)])
    else:
        X_train_cat = np.empty((len(X_train), 0), dtype=object)
        X_eval_cat = np.empty((len(X_eval), 0), dtype=object)
        X_train_sk = X_train_num
        X_eval_sk = X_eval_num

    if verbose:
        print("=== PREPROCESSING ===")
        print(f"Fitur Numerik     : {len(num_cols)} kolom")
        print(f"Fitur Kategorikal : {len(cat_cols)} kolom\n")

    return (X_train_num, X_train_cat, X_train_sk), (X_eval_num, X_eval_cat, X_eval_sk)


def evaluate_metrics(name: str, y_true, y_pred, y_proba, train_time: float) -> dict:
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "F1-Score": round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_true, y_proba), 4),
        "Train Time (s)": round(train_time, 4),
    }


def generate_kaggle_submission(X_full: pd.DataFrame, y_full: pd.Series):
    if not TEST_FILE.exists():
        raise FileNotFoundError(f"File test Kaggle tidak ditemukan di: {TEST_FILE}")

    test_df = pd.read_csv(TEST_FILE)

    # Ambil ID dari test.csv (atau gunakan index jika kolom id tidak ada)
    if ID_COL in test_df.columns:
        test_ids = test_df[ID_COL]
    else:
        test_ids = np.arange(len(test_df))

    # Pastikan urutan kolom fitur test.csv sama persis dengan X_full
    X_kaggle_test = test_df[X_full.columns]

    # Preprocessing terpisah: fit di full train, transform di Kaggle test
    (X_full_num, X_full_cat, _), (X_ktest_num, X_ktest_cat, _) = preprocess_features(
        X_full, X_kaggle_test, verbose=False
    )

    # Latih model from scratch terbaik (Bonus #5: Weighted Naive Bayes) pada seluruh data train
    nb_final = NaiveBayes(alpha=1.0, weighted=True).fit(X_full_num, X_full_cat, y_full)

    # Simpan & muat ulang model (Wajib #6 & #7: Reproducibility)
    model_save_path = OUTPUT_DIR / "naive_bayes_kaggle_final.pkl"
    save_model(nb_final, model_save_path)
    loaded_nb = load_model(model_save_path)

    # Prediksi data test Kaggle
    preds = loaded_nb.predict(X_ktest_num, X_ktest_cat)

    # Sesuaikan nama kolom & tipe data dengan sample_submission.csv jika tersedia
    if SAMPLE_SUB_FILE.exists():
        sample_sub = pd.read_csv(SAMPLE_SUB_FILE)
        id_col_name, target_col_name = sample_sub.columns[0], sample_sub.columns[1]
        submission = pd.DataFrame({
            id_col_name: test_df[id_col_name] if id_col_name in test_df.columns else test_ids,
            target_col_name: preds.astype(sample_sub[target_col_name].dtype),
        })
    else:
        submission = pd.DataFrame({
            ID_COL: test_ids,
            TARGET_COL: preds,
        })

    sub_path = OUTPUT_DIR / "submission_naive_bayes.csv"
    submission.to_csv(sub_path, index=False)

    print("\n=== KAGGLE SUBMISSION BERHASIL DIBUAT ===")
    print(f"File Model Tersimpan : {model_save_path}")
    print(f"File CSV Submisi     : {sub_path}")
    print(f"Jumlah Baris         : {len(submission)} baris")
    print(f"Distribusi Prediksi  :\n{submission.iloc[:, 1].value_counts().sort_index()}")
    print(f"\nPreview 5 Baris Pertama:\n{submission.head()}")


def run_pipeline():
    X, y = load_phishing_data()
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_RATIO, random_state=RANDOM_SEED, stratify=y
    )
    print(f"=== TRAIN - VALIDATION SPLIT ===\nTrain: {len(X_train)} | Val: {len(X_val)}\n")

    (X_train_num, X_train_cat, X_train_sk), (X_val_num, X_val_cat, X_val_sk) = preprocess_features(X_train, X_val)

    # 1. Wajib #3: Naive Bayes Standar (From Scratch)
    t0 = time.time()
    nb_base = NaiveBayes(alpha=1.0, weighted=False).fit(X_train_num, X_train_cat, y_train)
    t_base = time.time() - t0
    pred_base = nb_base.predict(X_val_num, X_val_cat)
    proba_base = nb_base.predict_proba(X_val_num, X_val_cat)[:, 1]

    # 2. Bonus #5: Feature-Weighted Naive Bayes (Mutual Information)
    t0 = time.time()
    nb_opt = NaiveBayes(alpha=1.0, weighted=True).fit(X_train_num, X_train_cat, y_train)
    t_opt = time.time() - t0
    pred_opt = nb_opt.predict(X_val_num, X_val_cat)
    proba_opt = nb_opt.predict_proba(X_val_num, X_val_cat)[:, 1]

    # 3. Wajib #4: Pembanding Scikit-Learn
    t0 = time.time()
    nb_sk = NaiveBayesScikitLearn().fit(X_train_sk, y_train)
    t_sk = time.time() - t0
    pred_sk = nb_sk.predict(X_val_sk)
    proba_sk = nb_sk.predict_proba(X_val_sk)[:, 1]

    df_compare = pd.DataFrame([
        evaluate_metrics("NaiveBayes (Baseline)", y_val, pred_base, proba_base, t_base),
        evaluate_metrics("NaiveBayes (Weighted - Bonus #5)", y_val, pred_opt, proba_opt, t_opt),
        evaluate_metrics("NaiveBayesScikitLearn", y_val, pred_sk, proba_sk, t_sk),
    ])
    print("=== TABEL PERBANDINGAN MODEL ===")
    print(df_compare.to_string(index=False))

    # 4. Wajib #6 & #7: Latih ulang di full train, save/load model, dan buat CSV Kaggle
    generate_kaggle_submission(X, y)


if __name__ == "__main__":
    run_pipeline()