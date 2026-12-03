from pathlib import Path
import textwrap
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from naive_bayes import NaiveBayes

SRC_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = SRC_DIR / "dataset" / "klasifikasi_phishing" / "train.csv"
OUT_PATH = SRC_DIR.parent / "output" / "naive_bayes_graph.png"

#GRAPH NB
# Visualisasi graf probabilistik terinspirasi dari Nature Scientific Reports (https://www.nature.com/articles/s41598-025-10291-9)
def plot_bayesian_network():
    data = pd.read_csv(DATA_PATH)
    features = data.drop(columns=["id", "target"], errors="ignore")
    features = features.select_dtypes(include=[np.number])
    labels = data["target"].to_numpy()
    X_train_raw, _, y_train, _ = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train_raw)
    X_cat = np.empty((len(X_train), 0), dtype=object)

    model = NaiveBayes(var_smoothing=1e-9).fit(X_train, X_cat, y_train)
    negative_idx = np.where(model.classes == 0)[0][0]
    positive_idx = np.where(model.classes == 1)[0][0]

    fisher = np.abs(model.theta_[positive_idx] - model.theta_[negative_idx]) / (
        np.sqrt(model.var_[positive_idx] + model.var_[negative_idx]) + 1e-9
    )
    top_idx = np.argsort(fisher)[::-1][:min(12, len(fisher))]
    top_names = [features.columns[i] for i in top_idx]

    p_values = []
    for i in top_idx:
        column = X_train[:, i]
        positive_values = column[y_train == 1]
        if set(np.unique(column)).issubset({0, 1}):
            p_values.append(float(np.mean(positive_values == 1)))
        else:
            p_values.append(float(np.mean(positive_values > np.median(column))))
    correlation = np.atleast_2d(np.corrcoef(X_train[:, top_idx], rowvar=False))

    def get_category(name):
        if any(word in name for word in ("url", "hostname", "kata", "path", "panjang")):
            return "URL"
        if any(word in name for word in ("domain", "lalu_lintas", "registrasi", "usia")):
            return "Domain"
        return "Konten"

    positions = {}
    for i, name in enumerate(top_names):
        angle = 2 * np.pi * i / max(len(top_names), 1) - np.pi / 2
        positions[name] = (3.8 * np.cos(angle), 3.0 * np.sin(angle))
    positions["Target"] = (0, 0)
    colors = {"URL": "#90EE90", "Konten": "#FFA500", "Domain": "#D3D3D3", "Target": "#F5F5DC"}

    fig, ax = plt.subplots(figsize=(14, 10), dpi=300)
    ax.set_xlim(-5.4, 5.4)
    ax.set_ylim(-4.4, 4.4)
    ax.axis("off")

    for name in top_names:
        ax.annotate(
            "", xy=positions["Target"], xytext=positions[name],
            arrowprops=dict(
                arrowstyle="-|>", color="#555555", lw=1.0, alpha=0.65,
                shrinkA=32, shrinkB=38, mutation_scale=13
            ), zorder=1
        )

    for a in range(len(top_names)):
        for b in range(a + 1, len(top_names)):
            value = correlation[a, b]
            if np.isfinite(value) and abs(value) >= 0.25:
                ax.annotate(
                    "", xy=positions[top_names[a]], xytext=positions[top_names[b]],
                    arrowprops=dict(
                        arrowstyle="-|>", color="#1A365D" if value > 0 else "#C53030",
                        lw=1.5, alpha=0.8, shrinkA=32, shrinkB=32,
                        connectionstyle="arc3,rad=0.12", mutation_scale=13
                    ), zorder=2
                )

    for name, probability in zip(top_names, p_values):
        x, y = positions[name]
        label = "\n".join(textwrap.wrap(name.replace("_", " ").title(), width=15))
        ax.scatter(
            x, y, s=3600, color=colors[get_category(name)],
            edgecolors="#333333", lw=1.2, zorder=3
        )
        ax.text(x, y + 0.12, label, ha="center", va="center", fontsize=8, fontweight="bold", zorder=4)
        ax.text(x, y - 0.5, f"P = {probability:.2f}", ha="center", va="center", fontsize=8, zorder=4)

    ax.scatter(0, 0, s=5200, color=colors["Target"], edgecolors="#8B0000", lw=2, zorder=3)
    ax.text(0, 0.1, "Target\n(Phishing)", ha="center", va="center", fontsize=9, fontweight="bold", color="#8B0000", zorder=4)
    ax.text(0, -0.55, f"P = {np.mean(y_train == 1):.2f}", ha="center", va="center", fontsize=8, zorder=4)
    ax.set_title(
        "Hubungan Fitur dan Target pada Klasifikasi Phishing\n"
        "(Korelasi antarfitur |r| >= 0.25)",
        fontsize=13, fontweight="bold", pad=12
    )

    handles = [
        mpatches.Patch(facecolor=colors["URL"], edgecolor="#333", label="Struktur URL"),
        mpatches.Patch(facecolor=colors["Konten"], edgecolor="#333", label="Konten dan hyperlink"),
        mpatches.Patch(facecolor=colors["Domain"], edgecolor="#333", label="Domain dan trafik"),
        mpatches.Patch(facecolor=colors["Target"], edgecolor="#8B0000", label="Target"),
        plt.Line2D([0], [0], color="#1A365D", lw=1.5, label="Korelasi positif"),
        plt.Line2D([0], [0], color="#C53030", lw=1.5, label="Korelasi negatif"),
        plt.Line2D([0], [0], color="#555", lw=1.0, label="Fitur ke Target"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=8, ncol=2)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT_PATH, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Graf Naive Bayes tersimpan di: {OUT_PATH}")


if __name__ == "__main__":
    plot_bayesian_network()