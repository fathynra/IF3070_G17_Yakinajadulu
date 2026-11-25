import pickle
import sys
import textwrap
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# Pastikan path bekerja dari direktori mana pun
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1] if SCRIPT_DIR.name == "algorithm" else SCRIPT_DIR.parent
for candidate in [SCRIPT_DIR, PROJECT_ROOT, PROJECT_ROOT / "src" / "algorithm"]:
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from naive_bayes import GaussianNaiveBayes


def wrap_label(name: str, width: int = 15) -> str:
    return "\n".join(textwrap.wrap(name.replace("_", " ").title(), width=width))


def get_category(name: str) -> str:
    url_kw = ("url", "hostname", "kata", "path", "panjang")
    dom_kw = ("domain", "lalu_lintas", "registrasi", "usia")
    if any(k in name for k in url_kw):
        return "URL"
    if any(k in name for k in dom_kw):
        return "Domain"
    return "Konten"


def plot_bayesian_network_graph(
    csv_path: Path = PROJECT_ROOT / "src" / "dataset" / "klasifikasi_phishing" / "train.csv",
    model_path: Path = PROJECT_ROOT / "output" / "gnb_graph_model.pkl",
    output_path: Path = PROJECT_ROOT / "output" / "naive_bayes_graph.png",
    top_n_features: int = 12,
    corr_threshold: float = 0.25,
):
    # 1. Muat dataset & pisahkan fitur numerik
    df = pd.read_csv(csv_path)
    feature_df = df.drop(columns=["id", "target"], errors="ignore").select_dtypes(include=[np.number])
    feature_names = list(feature_df.columns)
    y = df["target"].values

    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        feature_df, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Imputasi median hanya pada train (mencegah data leakage)
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train_raw)
    X_val = imputer.transform(X_val_raw)

    # 3. Latih model, simpan & muat ulang dengan pickle
    model = GaussianNaiveBayes(var_smoothing=1e-9)
    model.fit(X_train, y_train)

    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    with open(model_file, "wb") as f:
        pickle.dump(model, f)
    with open(model_file, "rb") as f:
        loaded_model = pickle.load(f)

    y_probs = loaded_model.predict_proba(X_val)[:, 1]
    auc_score = roc_auc_score(y_val, y_probs)

    # 4. Pilih Top-N fitur berdasarkan Fisher Discriminant Ratio dari model terlatih
    mean_diff = np.abs(loaded_model.feature_mean[1] - loaded_model.feature_mean[0])
    var_sum = loaded_model.feature_variance[1] + loaded_model.feature_variance[0]
    fisher_score = mean_diff / (np.sqrt(var_sum) + 1e-9)

    top_idx = np.argsort(fisher_score)[::-1][:top_n_features]
    top_names = [feature_names[i] for i in top_idx]

    # 5. Hitung probabilitas P(fitur tinggi | Phishing) untuk label node
    node_probs = {}
    for i in top_idx:
        col_vals = X_train[:, i]
        is_bin = set(np.unique(col_vals)).issubset({0.0, 1.0})
        if is_bin:
            p_val = float(np.mean(col_vals[y_train == 1] == 1.0))
        else:
            med = np.median(col_vals)
            p_val = float(np.mean(col_vals[y_train == 1] > med))
        node_probs[feature_names[i]] = p_val

    target_prior = float(np.mean(y_train == 1))

    # 6. Bangun edge DAG antarfitur (|r| >= corr_threshold) dan edge fitur -> target
    X_top = X_train[:, top_idx]
    corr_mat = np.corrcoef(X_top, rowvar=False)
    feat_edges = []
    for a in range(len(top_idx)):
        for b in range(a + 1, len(top_idx)):
            r = corr_mat[a, b]
            if abs(r) >= corr_threshold:
                # Arahkan dari fitur berperingkat lebih rendah -> lebih tinggi agar bebas siklus (DAG)
                feat_edges.append((top_names[b], top_names[a], r))

    target_node = "Target (Phishing)"
    target_edges = [(name, target_node) for name in top_names]

    # 7. Atur posisi node per klaster kategori agar rapi dan tidak saling bertumpuk
    cat_colors = {
        "URL": "#90EE90",
        "Konten": "#FFA500",
        "Domain": "#D3D3D3",
        "Target": "#F5F5DC",
    }

    url_nodes = [n for n in top_names if get_category(n) == "URL"]
    konten_nodes = [n for n in top_names if get_category(n) == "Konten"]
    domain_nodes = [n for n in top_names if get_category(n) == "Domain"]

    pos = {}
    url_coords = [(-4.2, 3.2), (-2.0, 3.8), (-4.5, 1.0), (-2.2, 1.4)]
    konten_coords = [(1.2, 3.6), (3.8, 3.0), (4.5, 0.8), (2.2, 1.2), (4.2, -1.6)]
    domain_coords = [(-4.2, -1.8), (-2.2, -2.8), (-4.0, -3.8)]

    for n, c in zip(url_nodes, url_coords):
        pos[n] = c
    for n, c in zip(konten_nodes, konten_coords):
        pos[n] = c
    for n, c in zip(domain_nodes, domain_coords):
        pos[n] = c
    pos[target_node] = (0.5, -2.5)

    # 8. Plot graf Bayesian Network
    fig, ax = plt.subplots(figsize=(14, 10), dpi=300)
    ax.set_xlim(-5.8, 5.8)
    ax.set_ylim(-4.8, 4.8)
    ax.axis("off")

    # Edge Fitur -> Target
    for src, dst in target_edges:
        x1, y1 = pos[src]
        x2, y2 = pos[dst]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#555555",
                lw=1.0,
                alpha=0.65,
                shrinkA=32,
                shrinkB=38,
                mutation_scale=13,
            ),
            zorder=1,
        )

    # Edge Antarfitur
    for src, dst, r in feat_edges:
        x1, y1 = pos[src]
        x2, y2 = pos[dst]
        edge_color = "#1A365D" if r > 0 else "#C53030"
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                color=edge_color,
                lw=1.8,
                alpha=0.9,
                shrinkA=32,
                shrinkB=32,
                connectionstyle="arc3,rad=0.12",
                mutation_scale=15,
            ),
            zorder=2,
        )

    # Node Fitur
    for name in top_names:
        x, y_coord = pos[name]
        color = cat_colors[get_category(name)]
        ax.scatter(x, y_coord, s=4200, color=color, edgecolors="#333333", linewidths=1.2, zorder=3)
        ax.text(
            x, y_coord + 0.14, wrap_label(name, width=15),
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111", zorder=4
        )
        ax.text(
            x, y_coord - 0.58, f"P = {node_probs[name]:.2f}",
            ha="center", va="center", fontsize=8.5, color="#222222", zorder=4
        )

    # Node Target
    tx, ty = pos[target_node]
    ax.scatter(tx, ty, s=5800, color=cat_colors["Target"], edgecolors="#8B0000", linewidths=2.2, zorder=3)
    ax.text(
        tx, ty + 0.15, "Target\n(Phishing)",
        ha="center", va="center", fontsize=9.5, fontweight="bold", color="#8B0000", zorder=4
    )
    ax.text(
        tx, ty - 0.62, f"P = {target_prior:.2f}",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#333333", zorder=4
    )

    ax.set_title(
        f"Bayesian Network untuk Klasifikasi Situs Phishing\n"
        f"(Hubungan Antarfitur |r| ≥ {corr_threshold:.2f} dan Variabel Kelas Target)",
        fontsize=13, fontweight="bold", pad=12
    )

    legend_handles = [
        mpatches.Patch(facecolor=cat_colors["URL"], edgecolor="#333333", label="Fitur Struktur URL"),
        mpatches.Patch(facecolor=cat_colors["Konten"], edgecolor="#333333", label="Fitur Konten & Hyperlink"),
        mpatches.Patch(facecolor=cat_colors["Domain"], edgecolor="#333333", label="Fitur Domain & Trafik"),
        mpatches.Patch(facecolor=cat_colors["Target"], edgecolor="#8B0000", label="Variabel Kelas (Target)"),
        plt.Line2D([0], [0], color="#1A365D", lw=1.8, label="Dependensi Antarfitur (r > 0)"),
        plt.Line2D([0], [0], color="#C53030", lw=1.8, label="Dependensi Antarfitur (r < 0)"),
        plt.Line2D([0], [0], color="#555555", lw=1.0, label="Hubungan Fitur → Target"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8.2, ncol=2)

    plt.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Model disimpan ke: {model_file}")
    print(f"Graf Bayesian Network disimpan ke: {out_file} (ROC-AUC Val: {auc_score:.4f})")


if __name__ == "__main__":
    plot_bayesian_network_graph()