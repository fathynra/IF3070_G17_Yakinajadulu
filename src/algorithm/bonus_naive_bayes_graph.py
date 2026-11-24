from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_naive_bayes_graph(
    csv_path="src/dataset/klasifikasi_phishing/train.csv",
    top_n_features=16,
    output_path="output/naive_bayes_graph.png",
):
    df = pd.read_csv(csv_path, nrows=10)
    feature_cols = [c for c in df.columns if c not in ("id", "target")][:top_n_features]

    fig, ax = plt.subplots(figsize=(11, 11), dpi=300)
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(-3.8, 3.8)
    ax.axis("off")

    center = (0.0, 0.0)
    radius = 2.7
    n_feat = len(feature_cols)

    for idx, feat in enumerate(feature_cols):
        angle = 2 * np.pi * idx / n_feat
        fx, fy = radius * np.cos(angle), radius * np.sin(angle)

        ax.annotate(
            "",
            xy=(fx * 0.84, fy * 0.84),
            xytext=(fx * 0.22, fy * 0.22),
            arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=1.4, mutation_scale=15),
            zorder=1,
        )

        label_text = f"X{idx+1}\n{feat[:15]}"
        ax.scatter(fx, fy, s=2600, color="#3182CE", edgecolors="#2B6CB0", linewidths=1.5, zorder=2)
        ax.text(fx, fy, label_text, ha="center", va="center", color="white", fontsize=7.5, fontweight="bold", zorder=3)

    ax.scatter(*center, s=6200, color="#E53E3E", edgecolors="#9B2C2C", linewidths=2.2, zorder=4)
    ax.text(
        0, 0, "Target (Y)\nPhishing / Aman",
        ha="center", va="center", color="white", fontsize=10, fontweight="bold", zorder=5
    )

    plt.title(
        "Struktur Graf Bayesian Network (Naive Bayes)\n"
        r"$P(Y, X_1, \dots, X_d) = P(Y) \prod_{j=1}^d P(X_j \mid Y)$",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Graf Naive Bayes berhasil disimpan ke: {out_file}")


if __name__ == "__main__":
    plot_naive_bayes_graph()