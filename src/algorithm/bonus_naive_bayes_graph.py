"""
Bonus 4: Visualisasi Graf Bayesian Network (Naive Bayes)
Menampilkan relasi antara variabel kelas (Target) dan fitur-fitur prediktor.
"""

from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parents[1] if CURRENT_DIR.name == "algorithm" else CURRENT_DIR.parent
DATASET_PATH = ROOT_DIR / "src" / "dataset" / "klasifikasi_phishing" / "train.csv"
OUTPUT_PATH = ROOT_DIR / "output" / "naive_bayes_graph.png"


def plot_naive_bayes_graph(top_n: int = 12, corr_thresh: float = 0.3):
    df = pd.read_csv(DATASET_PATH)
    features = df.drop(columns=["id", "target"], errors="ignore").select_dtypes(include=[np.number])
    
    # Pilih 12 fitur dengan variansi tertinggi agar representatif
    top_cols = list(features.var().nlargest(top_n).index)
    X = features[top_cols].fillna(features[top_cols].median()).values
    corr = np.corrcoef(X, rowvar=False)

    # Tata letak melingkar otomatis (Target di pusat, Fitur di sekeliling)
    pos = {"Target": (0.0, 0.0)}
    radius = 3.0
    for idx, name in enumerate(top_cols):
        angle = 2 * np.pi * idx / top_n
        pos[name] = (radius * np.cos(angle), radius * np.sin(angle))

    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)
    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(-4.2, 4.2)
    ax.axis("off")

    # 1. Gambar panah dari Target ke masing-masing Fitur (Asumsi Naive Bayes)
    tx, ty = pos["Target"]
    for name in top_cols:
        fx, fy = pos[name]
        ax.annotate(
            "", xy=(fx, fy), xytext=(tx, ty),
            arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=1.2, mutation_scale=12, shrinkA=28, shrinkB=22)
        )

    # 2. Gambar garis antarfitur yang berkorelasi (|r| >= 0.3)
    for i in range(top_n):
        for j in range(i + 1, top_n):
            if abs(corr[i, j]) >= corr_thresh:
                ax.annotate(
                    "", xy=pos[top_cols[j]], xytext=pos[top_cols[i]],
                    arrowprops=dict(
                        arrowstyle="-", color="#E53E3E" if corr[i, j] < 0 else "#3182CE",
                        lw=1.5, linestyle="--", shrinkA=22, shrinkB=22
                    )
                )

    # 3. Gambar simpul Fitur
    for name in top_cols:
        x, y = pos[name]
        ax.scatter(x, y, s=2800, color="#63B3ED", edgecolors="#2B6CB0", lw=1.5, zorder=3)
        label = "\n".join(name.split("_")[:2]).title()
        ax.text(x, y, label, ha="center", va="center", fontsize=8, fontweight="bold", color="#1A202C", zorder=4)

    # 4. Gambar simpul Target di pusat
    ax.scatter(tx, ty, s=5500, color="#FEB2B2", edgecolors="#9B2C2C", lw=2.5, zorder=3)
    ax.text(tx, ty, "Target\n(Phishing)", ha="center", va="center", fontsize=10, fontweight="bold", color="#742A2A", zorder=4)

    plt.title(
        "Struktur Graf Bayesian Network (Naive Bayes)\nHubungan Target ke Fitur dan Dependensi Antarfitur (|r| ≥ 0.3)",
        fontsize=12, fontweight="bold", pad=15
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[Sukses] Graf Naive Bayes minimal berhasil disimpan ke: {OUTPUT_PATH}")


if __name__ == "__main__":
    plot_naive_bayes_graph()
