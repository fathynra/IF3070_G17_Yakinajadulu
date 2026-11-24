"""
Implementasi Bonus Naive Bayes: Visualisasi Graf Struktur Bayesian Network
Menampilkan hubungan antarfitur dan variabel kelas (Target -> Fitur) sesuai asumsi independensi bersyarat.

Referensi:
[1] N. U. Maulidevi, "Bayes Net," IF3170 Inteligensi Artifisial, Edunex ITB, 2024.
Spesifikasi Tugas Besar 2 IF3070: Bonus 4 (Naive Bayes - Gambar Graf, 2 poin).
"""

import os
import sys
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

# Konfigurasi backend matplotlib agar tidak memerlukan GUI display
matplotlib.use("Agg")
os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".mpl_cache")

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR if CURRENT_DIR.name == "src" else CURRENT_DIR.parent
ROOT_DIR = SRC_DIR.parent
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATASET_FILE = SRC_DIR / "dataset" / "klasifikasi_phishing" / "train.csv"


def generate_naive_bayes_graph(
    top_n_features: int = 16,
    output_filename: str = "naive_bayes_graph.png",
) -> Path:
    """
    Membuat visualisasi Directed Acyclic Graph (DAG) Bayesian Network untuk Naive Bayes.
    Dalam model Naive Bayes, variabel target Y (Kelas) bertindak sebagai simpul induk (parent),
    dan seluruh fitur X_i bertindak sebagai simpul anak (child) yang saling independen
    kondisional terhadap kelas: P(X_1, ..., X_n | Y) = prod_{i=1}^n P(X_i | Y).
    """
    # 1. Baca kolom fitur dari dataset
    df = pd.read_csv(DATASET_FILE, nrows=50)
    drop_cols = ["target"]
    if "id" in df.columns:
        drop_cols.append("id")
    feature_cols = [c for c in df.columns if c not in drop_cols][:top_n_features]

    # 2. Bangun Directed Graph (DAG) menggunakan NetworkX
    G = nx.DiGraph()
    target_node = "Target (Y)\n[Phishing / Normal]"
    G.add_node(target_node, node_type="target")

    for feat in feature_cols:
        feat_label = f"X_{feature_cols.index(feat)+1}:\n{feat[:16]}"
        G.add_node(feat_label, node_type="feature")
        G.add_edge(target_node, feat_label)

    # 3. Tata Letak (Layout) Graf
    # Layout melingkar (radial) dengan Target di titik pusat (0,0)
    pos = {target_node: np.array([0.0, 0.0])}
    n_feat = len(feature_cols)
    radius = 2.8
    for idx, feat in enumerate(feature_cols):
        feat_label = f"X_{idx+1}:\n{feat[:16]}"
        angle = 2 * np.pi * idx / n_feat
        pos[feat_label] = np.array([radius * np.cos(angle), radius * np.sin(angle)])

    # 4. Rendering Graf dengan Matplotlib
    plt.figure(figsize=(12, 12), dpi=300)
    ax = plt.gca()

    # Gambar edge berarah
    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        edge_color="#4A5568",
        width=1.5,
        arrowsize=18,
        arrowstyle="-|>",
        connectionstyle="arc3,rad=0.05",
        alpha=0.8,
    )

    # Pisahkan node target dan node fitur untuk styling
    target_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "target"]
    feature_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "feature"]

    # Gambar Node Target (Pusat - Merah/Koral)
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=target_nodes,
        ax=ax,
        node_color="#E53E3E",
        node_size=6500,
        node_shape="o",
        edgecolors="#9B2C2C",
        linewidths=2.5,
    )

    # Gambar Node Fitur (Anak - Biru Langit)
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=feature_nodes,
        ax=ax,
        node_color="#3182CE",
        node_size=3200,
        node_shape="s",
        edgecolors="#2B6CB0",
        linewidths=1.8,
        alpha=0.95,
    )

    # Gambar Label Teks
    labels_target = {n: n for n in target_nodes}
    labels_feat = {n: n for n in feature_nodes}

    nx.draw_networkx_labels(
        G,
        pos,
        labels=labels_target,
        font_size=10,
        font_weight="bold",
        font_color="white",
        ax=ax,
    )
    nx.draw_networkx_labels(
        G,
        pos,
        labels=labels_feat,
        font_size=7,
        font_weight="semibold",
        font_color="white",
        ax=ax,
    )

    # Judul dan Keterangan
    plt.title(
        "Struktur Bayesian Network - Gaussian Naive Bayes (Conditional Independence)\n"
        r"$P(Y, X_1, \dots, X_d) = P(Y) \prod_{j=1}^d P(X_j \mid Y)$",
        fontsize=14,
        fontweight="bold",
        pad=25,
        color="#1A202C",
    )

    plt.axis("off")
    plt.tight_layout()

    save_path = OUTPUT_DIR / output_filename
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()

    print(f"[Bonus Graf Naive Bayes] Gambar graf berhasil disimpan ke: {save_path}")
    return save_path


if __name__ == "__main__":
    generate_naive_bayes_graph()
