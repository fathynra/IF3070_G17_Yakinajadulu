
from pathlib import Path
import textwrap
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from naive_bayes import GaussianNaiveBayes

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "klasifikasi_phishing" / "train.csv"
OUT_PATH = ROOT.parent / "output" / "experiments" / "naive_bayes_baseline" / "naive_bayes_graph.png"


def plot_bayesian_network():
    # load data dan training model
    df = pd.read_csv(DATA_PATH)
    feat_df = df.drop(columns=["id", "target"], errors="ignore").select_dtypes(include=[np.number])
    feat_names = list(feat_df.columns)
    y = df["target"].values

    X_tr_raw, _, y_tr, _ = train_test_split(feat_df, y, test_size=0.2, random_state=42, stratify=y)
    X = SimpleImputer(strategy="median").fit_transform(X_tr_raw)

    model = GaussianNaiveBayes(var_smoothing=1e-9).fit(X, y_tr)

    # ambil 12 fitur dengan Fisher Score tertinggi
    fisher = np.abs(model.feature_mean[1] - model.feature_mean[0]) / (np.sqrt(model.feature_variance[1] + model.feature_variance[0]) + 1e-9)
    top_idx = np.argsort(fisher)[::-1][:12]
    top_names = [feat_names[i] for i in top_idx]

    # peluang fitur terhadap phishing dan korelasi antarfitur
    p_val = [float(np.mean(X[y_tr == 1, i] == 1.0 if set(np.unique(X[:, i])).issubset({0, 1}) else X[y_tr == 1, i] > np.median(X[:, i]))) for i in top_idx]
    corr = np.corrcoef(X[:, top_idx], rowvar=False)

    # mengelompokkan fitur
    def get_cat(n):
        if any(k in n for k in ("url", "hostname", "kata", "path", "panjang")): return "URL"
        if any(k in n for k in ("domain", "lalu_lintas", "registrasi", "usia")): return "Domain"
        return "Konten"

    # posisi tiap fitur di grafik
    pos = {}
    coords = {
        "URL": [(-4.2, 3.2), (-2.0, 3.8), (-4.5, 1.0), (-2.2, 1.4)],
        "Konten": [(1.2, 3.6), (3.8, 3.0), (4.5, 0.8), (2.2, 1.2), (4.2, -1.6)],
        "Domain": [(-4.2, -1.8), (-2.2, -2.8), (-4.0, -3.8)]
    }
    for cat, pt_list in coords.items():
        for n, pt in zip([n for n in top_names if get_cat(n) == cat], pt_list):
            pos[n] = pt
    pos["Target"] = (0.5, -2.5)

    colors = {"URL": "#90EE90", "Konten": "#FFA500", "Domain": "#D3D3D3", "Target": "#F5F5DC"}

    # membuat grafik
    fig, ax = plt.subplots(figsize=(14, 10), dpi=300)
    ax.set_xlim(-5.8, 5.8); ax.set_ylim(-4.8, 4.8); ax.axis("off")

    # hubungan fitur dengan target
    for n in top_names:
        ax.annotate("", xy=pos["Target"], xytext=pos[n],
                    arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.0, alpha=0.65, shrinkA=32, shrinkB=38, mutation_scale=13), zorder=1)

    # hubungan antarfitur dengan korelasi minimal 0.25
    for a in range(12):
        for b in range(a + 1, 12):
            r = corr[a, b]
            if abs(r) >= 0.25:
                ax.annotate("", xy=pos[top_names[a]], xytext=pos[top_names[b]],
                            arrowprops=dict(arrowstyle="-|>", color="#1A365D" if r > 0 else "#C53030",
                                            lw=1.8, alpha=0.9, shrinkA=32, shrinkB=32, connectionstyle="arc3,rad=0.12", mutation_scale=15), zorder=2)

    # menampilkan fitur dan peluangnya
    for n, p in zip(top_names, p_val):
        x, y = pos[n]
        lbl = "\n".join(textwrap.wrap(n.replace("_", " ").title(), width=15))
        ax.scatter(x, y, s=4200, color=colors[get_cat(n)], edgecolors="#333333", lw=1.2, zorder=3)
        ax.text(x, y + 0.14, lbl, ha="center", va="center", fontsize=8, fontweight="bold", color="#111", zorder=4)
        ax.text(x, y - 0.58, f"P = {p:.2f}", ha="center", va="center", fontsize=8.5, color="#222", zorder=4)

    # menampilkan target phishing
    tx, ty = pos["Target"]
    ax.scatter(tx, ty, s=5800, color=colors["Target"], edgecolors="#8B0000", lw=2.2, zorder=3)
    ax.text(tx, ty + 0.15, "Target\n(Phishing)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#8B0000", zorder=4)
    ax.text(tx, ty - 0.62, f"P = {np.mean(y_tr == 1):.2f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#333", zorder=4)

    # judul dan legenda
    ax.set_title("Bayesian Network untuk Klasifikasi Situs Phishing\n(Hubungan Antarfitur |r| ≥ 0.25 dan Variabel Kelas Target)",
                 fontsize=13, fontweight="bold", pad=12)
    handles = [
        mpatches.Patch(facecolor=colors["URL"], edgecolor="#333", label="Fitur Struktur URL"),
        mpatches.Patch(facecolor=colors["Konten"], edgecolor="#333", label="Fitur Konten & Hyperlink"),
        mpatches.Patch(facecolor=colors["Domain"], edgecolor="#333", label="Fitur Domain & Trafik"),
        mpatches.Patch(facecolor=colors["Target"], edgecolor="#8B0000", label="Variabel Kelas (Target)"),
        plt.Line2D([0], [0], color="#1A365D", lw=1.8, label="Dependensi Antarfitur (r > 0)"),
        plt.Line2D([0], [0], color="#C53030", lw=1.8, label="Dependensi Antarfitur (r < 0)"),
        plt.Line2D([0], [0], color="#555", lw=1.0, label="Hubungan Fitur → Target"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=8.2, ncol=2)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT_PATH, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Graf Bayesian Network berhasil disimpan ke: {OUT_PATH}")


if __name__ == "__main__":
    plot_bayesian_network()