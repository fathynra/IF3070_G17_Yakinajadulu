import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR if CURRENT_DIR.name == "src" else CURRENT_DIR.parent
ROOT_DIR = SRC_DIR.parent
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for folder in [CURRENT_DIR, SRC_DIR, SRC_DIR / "models"]:
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from naive_bayes import GaussianNaiveBayes

DATASET_PATH = SRC_DIR / "dataset" / "klasifikasi_phishing" / "train.csv"
COST_FN = 2.0  # Penalti jika situs phishing lolos terdeteksi aman
COST_FP = 1.0  # Penalti jika situs aman salah terdeteksi phishing


def evaluate_cost_sensitive():
    df = pd.read_csv(DATASET_PATH)
    drop_cols = [c for c in ("id", "target") if c in df.columns]
    X = df.drop(columns=drop_cols).select_dtypes(include=[np.number])
    y = df["target"].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    imputer = SimpleImputer(strategy="median")
    X_train_clean = imputer.fit_transform(X_train)
    X_val_clean = imputer.transform(X_val)

    model = GaussianNaiveBayes()
    model.fit(X_train_clean, y_train)

    pos_idx = list(model.classes).index(1)
    proba_phishing = model.predict_proba(X_val_clean)[:, pos_idx]

    # Uji rentang threshold beserta threshold default (0.5) dan teoretis (1/3)
    thresholds = sorted(set(np.round(np.linspace(0.05, 0.95, 19), 4)).union({round(1.0 / 3.0, 4), 0.50}))
    rows = []

    for th in thresholds:
        y_pred = (proba_phishing >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
        total_cost = (COST_FN * fn) + (COST_FP * fp)

        rows.append({
            "threshold": th,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "total_cost": total_cost,
            "recall": recall_score(y_val, y_pred, pos_label=1, zero_division=0),
            "precision": precision_score(y_val, y_pred, pos_label=1, zero_division=0),
            "f1_score": f1_score(y_val, y_pred, pos_label=1, zero_division=0),
            "accuracy": accuracy_score(y_val, y_pred),
        })

    res_df = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)
    best_row = res_df.loc[res_df["total_cost"].idxmin()]
    default_row = res_df[np.isclose(res_df["threshold"], 0.50)].iloc[0]
    theory_row = res_df[np.isclose(res_df["threshold"], round(1.0 / 3.0, 4))].iloc[0]

    summary = pd.DataFrame([
        {
            "Strategi": "Default (0.50)",
            "Threshold": 0.50,
            "FP": int(default_row["FP"]),
            "FN": int(default_row["FN"]),
            "Total Cost": int(default_row["total_cost"]),
            "Recall": f"{default_row['recall'] * 100:.2f}%",
            "Precision": f"{default_row['precision'] * 100:.2f}%",
            "Akurasi": f"{default_row['accuracy'] * 100:.2f}%",
        },
        {
            "Strategi": "Teoretis Bayes (0.333)",
            "Threshold": round(1.0 / 3.0, 4),
            "FP": int(theory_row["FP"]),
            "FN": int(theory_row["FN"]),
            "Total Cost": int(theory_row["total_cost"]),
            "Recall": f"{theory_row['recall'] * 100:.2f}%",
            "Precision": f"{theory_row['precision'] * 100:.2f}%",
            "Akurasi": f"{theory_row['accuracy'] * 100:.2f}%",
        },
        {
            "Strategi": f"Empiris Terbaik ({best_row['threshold']:.2f})",
            "Threshold": float(best_row["threshold"]),
            "FP": int(best_row["FP"]),
            "FN": int(best_row["FN"]),
            "Total Cost": int(best_row["total_cost"]),
            "Recall": f"{best_row['recall'] * 100:.2f}%",
            "Precision": f"{best_row['precision'] * 100:.2f}%",
            "Akurasi": f"{best_row['accuracy'] * 100:.2f}%",
        },
    ])

    print("\nPerbandingan Evaluasi Cost-Sensitive (FN:FP = 2:1):")
    print(summary.to_string(index=False))

    res_df.to_csv(OUTPUT_DIR / "cost_sensitive_results.csv", index=False)

    # Plot kurva biaya dan trade-off metrik
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    ax1.plot(res_df["threshold"], res_df["total_cost"], marker="o", color="#2B6CB0", label="Total Cost (2*FN + FP)")
    ax1.axvline(0.50, color="#E53E3E", linestyle="--", label=f"Default 0.50 (Cost={int(default_row['total_cost'])})")
    ax1.axvline(1.0 / 3.0, color="#38A169", linestyle="-.", label=f"Teoretis 0.333 (Cost={int(theory_row['total_cost'])})")
    ax1.scatter([best_row["threshold"]], [best_row["total_cost"]], color="#D69E2E", s=110, zorder=5, label=f"Min Cost {best_row['threshold']:.2f}")
    ax1.set_title("Total Biaya Kesalahan vs Threshold", fontweight="bold")
    ax1.set_xlabel("Threshold Probabilitas Phishing")
    ax1.set_ylabel("Total Cost")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.5)

    ax2.plot(res_df["threshold"], res_df["recall"], marker="s", color="#38A169", label="Recall")
    ax2.plot(res_df["threshold"], res_df["precision"], marker="^", color="#DD6B20", label="Precision")
    ax2.plot(res_df["threshold"], res_df["accuracy"], marker="d", color="#4A5568", linestyle=":", label="Accuracy")
    ax2.axvline(1.0 / 3.0, color="#38A169", linestyle="-.", alpha=0.7)
    ax2.set_title("Trade-off Metrik Evaluasi vs Threshold", fontweight="bold")
    ax2.set_xlabel("Threshold Probabilitas Phishing")
    ax2.set_ylabel("Skor Metrik")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.5)

    plt.suptitle("Analisis Cost-Sensitive Gaussian Naive Bayes (FN : FP = 2 : 1)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cost_sensitive_analysis.png", bbox_inches="tight", dpi=300)
    plt.close()


if __name__ == "__main__":
    evaluate_cost_sensitive()