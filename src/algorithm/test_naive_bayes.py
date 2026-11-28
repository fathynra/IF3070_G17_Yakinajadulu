from functools import partial
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectPercentile, VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, PowerTransformer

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
MI_PERCENTILE = 80
C_FP = 1
C_FN = 2

DATASET_DIR = SRC_DIR / "dataset" / "klasifikasi_phishing"
TRAIN_FILE = DATASET_DIR / "train.csv"
TEST_FILE = DATASET_DIR / "test.csv"
SAMPLE_SUB_FILE = DATASET_DIR / "sample_submission.csv"


def load_phishing_data():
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
    print(f"Jumlah Fitur Awal : {X.shape[1]} kolom")
    print(f"Distribusi Target :\n{y.value_counts().sort_index()}\n")
    return X, y


def preprocess_features(X_train, y_train, X_eval, percentile=MI_PERCENTILE, verbose=True):
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    n_num_awal = len(num_cols)
    n_num_var = 0
    n_num_skew = 0

    if num_cols:
        # 1. Imputasi missing values numerik pakai median train
        num_imputer = SimpleImputer(strategy="median")
        X_train_num = np.asarray(num_imputer.fit_transform(X_train[num_cols]), dtype=np.float64)
        X_eval_num = np.asarray(num_imputer.transform(X_eval[num_cols]), dtype=np.float64)

        # 2. Hapus fitur numerik yang variansnya nol (konstan di train)
        var_selector = VarianceThreshold(threshold=0.0)
        X_train_num = var_selector.fit_transform(X_train_num)
        X_eval_num = var_selector.transform(X_eval_num)
        n_num_var = X_train_num.shape[1]

        # 3. Transformasi Yeo-Johnson pada fitur numerik yang skewed agar mendekati Gaussian
        skew_vals = pd.DataFrame(X_train_num).skew().abs().to_numpy()
        skew_mask = skew_vals > 0.75
        n_num_skew = int(np.sum(skew_mask))
        if np.any(skew_mask):
            pt = PowerTransformer(method="yeo-johnson", standardize=True)
            X_train_num[:, skew_mask] = pt.fit_transform(X_train_num[:, skew_mask])
            X_eval_num[:, skew_mask] = pt.transform(X_eval_num[:, skew_mask])

        # 4. Seleksi fitur numerik terbaik berdasarkan Mutual Information terhadap y_train
        mi_num = SelectPercentile(
            score_func=partial(mutual_info_classif, random_state=RANDOM_SEED),
            percentile=percentile,
        )
        X_train_num = mi_num.fit_transform(X_train_num, y_train)
        X_eval_num = mi_num.transform(X_eval_num)
    else:
        X_train_num = np.empty((len(X_train), 0), dtype=np.float64)
        X_eval_num = np.empty((len(X_eval), 0), dtype=np.float64)

    if cat_cols:
        # Imputasi fitur kategorikal pakai modus train
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X_train_cat = cat_imputer.fit_transform(X_train[cat_cols])
        X_eval_cat = cat_imputer.transform(X_eval[cat_cols])

        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_train_cat_enc = enc.fit_transform(X_train_cat)
        X_eval_cat_enc = enc.transform(X_eval_cat)

        # Hapus fitur kategorikal konstan lalu pilih berdasarkan Mutual Information
        var_cat = VarianceThreshold(threshold=0.0)
        keep_var_cat = var_cat.fit(X_train_cat_enc).get_support()
        X_train_cat = X_train_cat[:, keep_var_cat]
        X_eval_cat = X_eval_cat[:, keep_var_cat]
        X_train_cat_enc = X_train_cat_enc[:, keep_var_cat]
        X_eval_cat_enc = X_eval_cat_enc[:, keep_var_cat]

        mi_cat = SelectPercentile(
            score_func=partial(mutual_info_classif, discrete_features=True, random_state=RANDOM_SEED),
            percentile=percentile,
        )
        keep_mi_cat = mi_cat.fit(X_train_cat_enc, y_train).get_support()
        X_train_cat = X_train_cat[:, keep_mi_cat]
        X_eval_cat = X_eval_cat[:, keep_mi_cat]
        X_train_sk = np.hstack([X_train_num, X_train_cat_enc[:, keep_mi_cat]])
        X_eval_sk = np.hstack([X_eval_num, X_eval_cat_enc[:, keep_mi_cat]])
    else:
        X_train_cat = np.empty((len(X_train), 0), dtype=object)
        X_eval_cat = np.empty((len(X_eval), 0), dtype=object)
        X_train_sk = X_train_num
        X_eval_sk = X_eval_num

    if verbose:
        print("=== PREPROCESSING (FIT DI TRAIN ONLY) ===")
        print(f"Numerik Awal               : {n_num_awal} kolom")
        print(f"Lolos VarianceThreshold    : {n_num_var} kolom")
        print(f"Ditransformasi (Skewed)    : {n_num_skew} kolom")
        print(f"Terpilih MI ({percentile}%)          : {X_train_num.shape[1]} numerik, {X_train_cat.shape[1]} kategorikal\n")

    return (X_train_num, X_train_cat, X_train_sk), (X_eval_num, X_eval_cat, X_eval_sk)


def evaluate_metrics(name, y_true, y_pred, y_proba, train_time):
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "F1-Score": round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_true, y_proba), 4),
        "Train Time (s)": round(train_time, 4),
    }


def evaluate_cost_threshold(y_true, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    fp = np.sum((y_true == 0) & (pred == 1))
    fn = np.sum((y_true == 1) & (pred == 0))
    return {
        "Threshold": round(threshold, 4),
        "Total Cost": int(C_FP * fp + C_FN * fn),
        "Accuracy": round(accuracy_score(y_true, pred), 4),
        "Precision": round(precision_score(y_true, pred, pos_label=1, zero_division=0), 4),
        "Recall": round(recall_score(y_true, pred, pos_label=1, zero_division=0), 4),
        "F1-Score": round(f1_score(y_true, pred, pos_label=1, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_true, probabilities), 4),
    }


def generate_kaggle_submission(X_full, y_full):
    if not TEST_FILE.exists():
        raise FileNotFoundError(f"File test Kaggle tidak ditemukan di: {TEST_FILE}")

    test_df = pd.read_csv(TEST_FILE)
    test_ids = test_df[ID_COL] if ID_COL in test_df.columns else np.arange(len(test_df))
    X_kaggle_test = test_df[X_full.columns]

    # Preprocessing terpisah: seluruh parameter di-fit di full train, lalu transform ke test
    (X_full_num, X_full_cat, _), (X_ktest_num, X_ktest_cat, _) = preprocess_features(
        X_full, y_full, X_kaggle_test, percentile=MI_PERCENTILE, verbose=False
    )

    # Latih model from scratch terbaik (Bonus #5) pada seluruh data train
    nb_final = NaiveBayes(alpha=1.0, weighted=True).fit(X_full_num, X_full_cat, y_full)

    # Simpan dan muat ulang model via utils.py agar reproducible
    model_save_path = OUTPUT_DIR / "naive_bayes_kaggle_final.pkl"
    save_model(nb_final, model_save_path)
    loaded_nb = load_model(model_save_path)

    preds = loaded_nb.predict(X_ktest_num, X_ktest_cat)

    if SAMPLE_SUB_FILE.exists():
        sample_sub = pd.read_csv(SAMPLE_SUB_FILE)
        id_col_name, target_col_name = sample_sub.columns[:2]
        submission = pd.DataFrame({
            id_col_name: test_df[id_col_name] if id_col_name in test_df.columns else test_ids,
            target_col_name: preds.astype(sample_sub[target_col_name].dtype),
        })
    else:
        submission = pd.DataFrame({ID_COL: test_ids, TARGET_COL: preds})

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

    (X_train_num, X_train_cat, X_train_sk), (X_val_num, X_val_cat, X_val_sk) = preprocess_features(
        X_train, y_train, X_val, percentile=MI_PERCENTILE, verbose=True
    )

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

    # 4. Bonus #6: Evaluasi Cost-Sensitive (C_FN = 2 * C_FP)
    opt_threshold = C_FP / (C_FP + C_FN)
    df_cost = pd.DataFrame([
        evaluate_cost_threshold(y_val, proba_opt, 0.5),
        evaluate_cost_threshold(y_val, proba_opt, opt_threshold),
    ], index=["Threshold Standar (0.5)", "Threshold Optimal Biaya (0.3333)"])
    print(f"\n=== ANALISIS COST-SENSITIVE (C_FN={C_FN}, C_FP={C_FP}) ===")
    print(df_cost.to_string())

    # 5. Wajib #6 & #7: Latih ulang di full train, save/load model, dan buat CSV Kaggle
    generate_kaggle_submission(X, y)


if __name__ == "__main__":
    run_pipeline()