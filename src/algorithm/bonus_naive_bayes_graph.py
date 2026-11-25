import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

# Pastikan path bekerja dari direktori mana pun
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.algorithm.naive_bayes import GaussianNaiveBayes


def wrap_name(name: str, width: int = 11) -> str:
    return "\n".join(textwrap.wrap(name.replace("_", " "), width=width))


def plot_naive_bayes_graph_and_eval(
    csv_path: Path = PROJECT_ROOT / "src" / "dataset" / "klasifikasi_phishing" / "train.csv",
    model_path: Path = PROJECT_ROOT / "output" / "gnb_graph_model.pkl",
    top_n_features: int = 10,
    output_path: Path = PROJECT_ROOT / "output" / "naive_bayes_graph.png",
):
    # 1. Muat dataset & pisahkan fitur numerik (konsisten dengan pipeline utama)
    df = pd.read_csv(csv_path)
    feature_df = df.drop(columns=["id", "target"], errors="ignore").select_dtypes(include=[np.number])
    feature_names = list(feature_df.columns)
    y = df["target"].values

    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        feature_df, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Imputasi median di-fit hanya pada train (mencegah data leakage & konsisten 0.8024)
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train_raw)
    X_val = imputer.transform(X_val_raw)

    # 3. Latih model & simpan ke berkas .pkl khusus agar tidak menimpa model utama
    model = GaussianNaiveBayes(var_smoothing=1e-9)
    model.fit(X_train, y_train)
    model.save(str(model_path))

    loaded_model = GaussianNaiveBayes.load(str(model_path))
    y_probs = loaded_model.predict_proba(X_val)[:, 1]
    fpr, tpr, _ = roc_curve(y_val, y_probs)
    auc_score = roc_auc_score(y_val, y_probs)

    # 4. Hitung Fisher Discriminant Ratio (S) dari parameter model terlatih
    mean_diff = np.abs(loaded_model.feature_mean[1] - loaded_model.feature_mean[0])
    var_sum = loaded_model.feature_variance[1] + loaded_model.feature_variance[0]
    fisher_score = mean_diff / (np.sqrt(var_sum) + 1e-9)

    top_indices = np.argsort(fisher_score)[::-1][:top_n_features]

    # 5. Buat visualisasi 2 panel
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.2), dpi=300)

    # --- PANEL 1: Subgraf DAG Bayesian Network (Y -> X_j) ---
    ax1.set_xlim(-4.6, 4.6)
    ax1.set_ylim(-4.6, 4.6)
    ax1.axis("off")

    radius = 3.15
    for i, feat_idx in enumerate(top_indices):
        angle = 2 * np.pi * i / top_n_features
        fx, fy = radius * np.cos(angle), radius * np.sin(angle)

        ax1.annotate(
            "",
            xy=(fx * 0.75, fy * 0.75),
            xytext=(fx * 0.24, fy * 0.24),
            arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=1.6, mutation_scale=16),
            zorder=1,
        )

        label_text = f"{wrap_name(feature_names[feat_idx])}\n(S={fisher_score[feat_idx]:.2f})"
        ax1.scatter(fx, fy, s=5200, color="#2B6CB0", edgecolors="#1A365D", linewidths=1.5, zorder=2)
        ax1.text(
            fx, fy, label_text,
            ha="center", va="center", color="white", fontsize=6.6, fontweight="bold", zorder=3
        )

    ax1.scatter(0, 0, s=6800, color="#C53030", edgecolors="#742A2A", linewidths=2.2, zorder=4)
    ax1.text(
        0, 0, "Target (Y)\nPhishing / Aman",
        ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=5
    )
    ax1.set_title(
        "Subgraf Bayesian Network (Top-10 dari 81 Fitur)\n"
        r"$P(Y, X_1, \dots, X_d) = P(Y) \prod_{j=1}^d P(X_j \mid Y)$",
        fontsize=11, fontweight="bold", pad=10
    )
    ax1.text(
        0, -4.35,
        r"$S = |\mu_1 - \mu_0| / \sqrt{\sigma_1^2 + \sigma_0^2}$ (skor daya pisah individual per fitur)",
        ha="center", fontsize=8.2, color="#2D3748"
    )

    # --- PANEL 2: Kurva ROC ---
    ax2.plot(fpr, tpr, color="#2B6CB0", lw=2.5, label=f"Gaussian NB (AUC = {auc_score:.4f})")
    ax2.plot([0, 1], [0, 1], color="#A0AEC0", lw=1.5, linestyle="--", label="Random Classifier (AUC = 0.5000)")
    ax2.fill_between(fpr, tpr, alpha=0.12, color="#3182CE")
    ax2.set_title("Kurva ROC Evaluasi Model Terlatih", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax2.set_ylabel("True Positive Rate (Recall)", fontsize=10)
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Model graf disimpan ke: {model_path}")
    print(f"Graf Bayesian Network berhasil disimpan ke: {out_file} (ROC-AUC: {auc_score:.4f})")


if __name__ == "__main__":
    plot_naive_bayes_graph_and_eval()