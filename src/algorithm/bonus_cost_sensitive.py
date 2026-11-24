"""
Implementasi Bonus Cost-Sensitive Classification (Spesifikasi Bonus 6, 3 poin)
Kasus: Klasifikasi Phishing Website
Rasio Biaya: False Negative (FN) bernilai 2x False Positive (FP) -> Biaya FN = 2, Biaya FP = 1.

Analisis Teoretis Ambang Batas (Bayesian Decision Theory):
Untuk meminimalkan ekspektasi kerugian (risk):
Predict Class 1 (Phishing) jika:
  Cost(FP) * P(Y=0|X) < Cost(FN) * P(Y=1|X)
  1 * (1 - P(Y=1|X)) < 2 * P(Y=1|X)
  1 < 3 * P(Y=1|X)
  P(Y=1|X) > 1 / (1 + 2) = 1/3 approx 0.3333

Threshold default = 0.5000
Threshold cost-optimal teoretis = 0.3333
"""

import os
import sys
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".mpl_cache")

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR if CURRENT_DIR.name == "src" else CURRENT_DIR.parent
ROOT_DIR = SRC_DIR.parent
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for candidate_dir in [CURRENT_DIR, SRC_DIR, SRC_DIR / "algorithm"]:
    if str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))

from naive_bayes import GaussianNaiveBayes

DATASET_FILE = SRC_DIR / "dataset" / "klasifikasi_phishing" / "train.csv"
COST_FN = 2.0  # Biaya phishing lolos
COST_FP = 1.0  # Biaya alarm palsu


def run_cost_sensitive_experiment():
    print("=== EKSPERIMEN COST-SENSITIVE CLASSIFICATION (FN:FP = 2:1) ===")
    
    # 1. Muat data dan pisahkan train-test
    df = pd.read_csv(DATASET_FILE)
    drop_cols = ["target"]
    if "id" in df.columns:
        drop_cols.append("id")
    X = df.drop(columns=drop_cols).select_dtypes(include=[np.number])
    y = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    imputer = SimpleImputer(strategy="median")
    X_train_proc = imputer.fit_transform(X_train)
    X_test_proc = imputer.transform(X_test)

    # 2. Latih Gaussian Naive Bayes from scratch
    nb = GaussianNaiveBayes()
    nb.fit(X_train_proc, y_train)

    # Dapatkan probabilitas posterior untuk kelas 1 (Phishing)
    # classes: [0, 1]
    classes = list(nb.classes)
    pos_idx = classes.index(1)
    proba_phishing = nb.predict_proba(X_test_proc)[:, pos_idx]

    # 3. Evaluasi serangkaian threshold probabilitas
    thresholds = sorted(list(np.linspace(0.05, 0.95, 19)) + [1.0 / 3.0, 0.50])
    results = []

    for th in thresholds:
        y_pred = (proba_phishing >= th).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        
        total_cost = (COST_FN * fn) + (COST_FP * fp)
        recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        acc = accuracy_score(y_test, y_pred)

        results.append({
            "threshold": th,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Total_Cost": total_cost,
            "Recall_Phishing": recall,
            "Precision_Phishing": precision,
            "F1_Score": f1,
            "Accuracy": acc,
        })

    res_df = pd.DataFrame(results).sort_values("threshold").reset_index(drop=True)

    # Cari threshold terbaik (minimum cost)
    best_row = res_df.loc[res_df["Total_Cost"].idxmin()]
    default_row = res_df[np.isclose(res_df["threshold"], 0.50)].iloc[0]
    theory_row = res_df[np.isclose(res_df["threshold"], 1.0 / 3.0)].iloc[0]

    print("\n--- PERBANDINGAN TIGA THRESHOLD UTAMA ---")
    summary_comparison = pd.DataFrame([
        {
            "Strategi": "Default Threshold (0.50)",
            "Threshold": 0.50,
            "FP (Cost 1)": int(default_row["FP"]),
            "FN (Cost 2)": int(default_row["FN"]),
            "Total Cost": int(default_row["Total_Cost"]),
            "Recall Phishing": f"{default_row['Recall_Phishing'] * 100:.2f}%",
            "Precision": f"{default_row['Precision_Phishing'] * 100:.2f}%",
            "Akurasi": f"{default_row['Accuracy'] * 100:.2f}%",
        },
        {
            "Strategi": "Teoretis Bayes (1/(1+2) ~ 0.333)",
            "Threshold": 1.0 / 3.0,
            "FP (Cost 1)": int(theory_row["FP"]),
            "FN (Cost 2)": int(theory_row["FN"]),
            "Total Cost": int(theory_row["Total_Cost"]),
            "Recall Phishing": f"{theory_row['Recall_Phishing'] * 100:.2f}%",
            "Precision": f"{theory_row['Precision_Phishing'] * 100:.2f}%",
            "Akurasi": f"{theory_row['Accuracy'] * 100:.2f}%",
        },
        {
            "Strategi": f"Empiris Optimal ({best_row['threshold']:.3f})",
            "Threshold": float(best_row["threshold"]),
            "FP (Cost 1)": int(best_row["FP"]),
            "FN (Cost 2)": int(best_row["FN"]),
            "Total Cost": int(best_row["Total_Cost"]),
            "Recall Phishing": f"{best_row['Recall_Phishing'] * 100:.2f}%",
            "Precision": f"{best_row['Precision_Phishing'] * 100:.2f}%",
            "Akurasi": f"{best_row['Accuracy'] * 100:.2f}%",
        },
    ])
    print(summary_comparison.to_string(index=False))

    cost_reduction = (default_row["Total_Cost"] - theory_row["Total_Cost"]) / default_row["Total_Cost"] * 100
    print(f"\nPenghematan Biaya dengan Threshold Teoretis (0.333 vs 0.50): {cost_reduction:.2f}%")
    fn_reduction = int(default_row["FN"]) - int(theory_row["FN"])
    print(f"Penurunan Jumlah Phishing Lolos (FN): berkurang {fn_reduction} kasus!")

    # Simpan tabel ke CSV
    csv_path = OUTPUT_DIR / "cost_sensitive_threshold_results.csv"
    res_df.to_csv(csv_path, index=False)
    print(f"[Data CSV] Disimpan ke: {csv_path}")

    # 4. Visualisasi Grafik Analisis Biaya & Trade-off Metrik
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Subplot 1: Total Biaya vs Threshold
    ax1.plot(res_df["threshold"], res_df["Total_Cost"], marker="o", color="#2B6CB0", linewidth=2, label="Total Cost (2*FN + 1*FP)")
    ax1.axvline(x=0.50, color="#E53E3E", linestyle="--", linewidth=1.8, label=f"Default Threshold (0.50) -> Cost={int(default_row['Total_Cost'])}")
    ax1.axvline(x=1.0/3.0, color="#38A169", linestyle="-.", linewidth=1.8, label=f"Teoretis Bayes (0.333) -> Cost={int(theory_row['Total_Cost'])}")
    ax1.scatter([best_row["threshold"]], [best_row["Total_Cost"]], color="#D69E2E", s=130, zorder=5, label=f"Min Cost ({best_row['threshold']:.2f}) -> Cost={int(best_row['Total_Cost'])}")

    ax1.set_title("Kurva Total Biaya Kesalahan vs Decision Threshold", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Decision Threshold (Probabilitas Phishing)", fontsize=10)
    ax1.set_ylabel("Total Biaya Kesalahan (Penalty Units)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=9, loc="upper center")

    # Subplot 2: Trade-off Metrik (Recall Phishing vs Precision vs Accuracy)
    ax2.plot(res_df["threshold"], res_df["Recall_Phishing"], marker="s", color="#38A169", label="Recall Phishing (Deteksi)")
    ax2.plot(res_df["threshold"], res_df["Precision_Phishing"], marker="^", color="#DD6B20", label="Precision Phishing")
    ax2.plot(res_df["threshold"], res_df["Accuracy"], marker="d", color="#4A5568", linestyle=":", label="Akurasi")
    ax2.axvline(x=1.0/3.0, color="#38A169", linestyle="-.", linewidth=1.5, alpha=0.7)

    ax2.set_title("Trade-off Metrik Evaluasi vs Decision Threshold", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Decision Threshold (Probabilitas Phishing)", fontsize=10)
    ax2.set_ylabel("Skor Metrik (0.0 - 1.0)", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=9, loc="lower center")

    plt.suptitle("Analisis Cost-Sensitive Classification: Bobot Kerugian FN : FP = 2 : 1", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    plot_path = OUTPUT_DIR / "cost_sensitive_analysis.png"
    plt.savefig(plot_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[Grafik Analisis] Berhasil disimpan ke: {plot_path}")

    return res_df, summary_comparison


if __name__ == "__main__":
    run_cost_sensitive_experiment()
