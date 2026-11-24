"""
Modul Utilitas Bersama untuk Evaluasi Model, Perbandingan Metrik, dan Penyimpanan Model.
Dapat digunakan untuk seluruh model klasifikasi (DTL, KNN, Logistic Regression, Naive Bayes).
"""

import os
import pickle
import time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def save_model(model: Any, filepath: str | Path) -> None:
    """
    Menyimpan model pembelajaran mesin ke berkas disk (Spesifikasi Poin 6).
    Mendukung model custom (from scratch) maupun model scikit-learn.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"[Model Saved] Berhasil disimpan di: {path}")


def load_model(filepath: str | Path) -> Any:
    """
    Memuat model pembelajaran mesin dari berkas disk (Spesifikasi Poin 6).
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Berkas model tidak ditemukan di: {path}")
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"[Model Loaded] Berhasil dimuat dari: {path}")
    return model


def evaluate_classifier(
    model: Any,
    X_train: np.ndarray | pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    X_test: np.ndarray | pd.DataFrame,
    y_test: np.ndarray | pd.Series,
    model_name: str = "Classifier",
    pos_label: int | str = 1,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Mengevaluasi model klasifikasi secara komprehensif:
    - Mengukur durasi training (fit) dan inferensi (predict) dengan time.perf_counter().
    - Menghitung metrik Accuracy, Precision, Recall, F1-Score, dan ROC AUC.
    - Menghitung Confusion Matrix (TN, FP, FN, TP).
    - Menghasilkan classification report.

    Parameter:
    -----------
    model : Estimator yang memiliki method fit dan predict (serta opsional predict_proba)
    X_train, y_train : Data latih
    X_test, y_test : Data uji
    model_name : Nama model untuk pelaporan
    pos_label : Label kelas positif (default=1)
    verbose : Apakah akan mencetak hasil ke konsol

    Return:
    --------
    dict berisi ringkasan metrik dan objek evaluasi.
    """
    X_train_arr = np.asarray(X_train)
    y_train_arr = np.asarray(y_train).ravel()
    X_test_arr = np.asarray(X_test)
    y_test_arr = np.asarray(y_test).ravel()

    # 1. Pengukuran Waktu Training (Fit)
    t_start_fit = time.perf_counter()
    model.fit(X_train_arr, y_train_arr)
    t_end_fit = time.perf_counter()
    fit_time = t_end_fit - t_start_fit

    # 2. Pengukuran Waktu Inferensi (Predict)
    t_start_pred = time.perf_counter()
    y_pred = model.predict(X_test_arr)
    t_end_pred = time.perf_counter()
    predict_time = t_end_pred - t_start_pred

    # 3. Probabilitas untuk ROC AUC (jika tersedia)
    roc_auc = None
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test_arr)
            # Menentukan kolom kelas positif
            classes = getattr(model, "classes", None)
            if classes is not None:
                classes_list = list(classes)
                if pos_label in classes_list:
                    pos_idx = classes_list.index(pos_label)
                else:
                    pos_idx = 1 if len(classes_list) > 1 else 0
            else:
                pos_idx = 1 if (y_proba.ndim == 2 and y_proba.shape[1] > 1) else 0

            # Hitung ROC AUC jika biner
            unique_classes = np.unique(y_test_arr)
            if len(unique_classes) == 2 and y_proba.ndim == 2 and y_proba.shape[1] >= 2:
                y_test_binary = (y_test_arr == pos_label).astype(int)
                roc_auc = float(roc_auc_score(y_test_binary, y_proba[:, pos_idx]))
        except Exception:
            roc_auc = None

    # 4. Perhitungan Metrik Evaluasi
    acc = float(accuracy_score(y_test_arr, y_pred))
    prec_binary = float(precision_score(y_test_arr, y_pred, pos_label=pos_label, zero_division=0))
    rec_binary = float(recall_score(y_test_arr, y_pred, pos_label=pos_label, zero_division=0))
    f1_binary = float(f1_score(y_test_arr, y_pred, pos_label=pos_label, zero_division=0))

    prec_macro = float(precision_score(y_test_arr, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test_arr, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test_arr, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_test_arr, y_pred)
    tn, fp, fn, tp = (None, None, None, None)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    report = classification_report(y_test_arr, y_pred, zero_division=0)

    results = {
        "model_name": model_name,
        "fit_time_sec": fit_time,
        "predict_time_sec": predict_time,
        "accuracy": acc,
        "precision": prec_binary,
        "recall": rec_binary,
        "f1_score": f1_binary,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "classification_report": report,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }

    if verbose:
        print(f"==================================================")
        print(f" Hasil Evaluasi Model: {model_name}")
        print(f"==================================================")
        print(f"Durasi Training (fit)    : {fit_time:.6f} detik")
        print(f"Durasi Inferensi (pred) : {predict_time:.6f} detik")
        print(f"Akurasi                  : {acc:.6f}")
        print(f"Precision (Class {pos_label})    : {prec_binary:.6f}")
        print(f"Recall (Class {pos_label})       : {rec_binary:.6f}")
        print(f"F1-Score (Class {pos_label})     : {f1_binary:.6f}")
        if roc_auc is not None:
            print(f"ROC AUC Score            : {roc_auc:.6f}")
        if tn is not None:
            print(f"Confusion Matrix [2x2]   : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        print("\nClassification Report:")
        print(report)

    return results


def compare_models(results_list: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Menggabungkan daftar hasil evaluasi model ke dalam DataFrame untuk tabel perbandingan.
    """
    rows = []
    for r in results_list:
        rows.append({
            "Model": r["model_name"],
            "Accuracy": r["accuracy"],
            "ROC AUC": r["roc_auc"] if r["roc_auc"] is not None else np.nan,
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1-Score": r["f1_score"],
            "Fit Time (s)": r["fit_time_sec"],
            "Predict Time (s)": r["predict_time_sec"],
        })
    df_compare = pd.DataFrame(rows)
    return df_compare
