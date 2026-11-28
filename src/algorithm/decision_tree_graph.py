from __future__ import annotations

import argparse
from pathlib import Path
import textwrap
from typing import Literal, TypeAlias, TypedDict, cast

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

from .decision_tree import DTLModel, TreeNode
from .utils import load_model


NodeKind: TypeAlias = Literal["decision", "leaf", "truncated"]
Branch: TypeAlias = tuple[str, TreeNode]


class DiagramNode(TypedDict):
    kind: NodeKind
    label: str
    x: float
    depth: int
    parent_x: float | None
    branch_label: str


class DTLBundle(TypedDict):
    model: DTLModel


def _branches(node: TreeNode) -> tuple[Branch, ...]:
    """Return labeled children in the same order used by the learned tree."""
    if node["kind"] == "leaf":
        return ()
    if node["kind"] == "numeric":
        return (("Ya (<=)", node["left"]), ("Tidak (>)", node["right"]))
    return tuple((f"= {category!r}", child) for category, child in node["branches"].items())


def _visible_width(node: TreeNode, depth: int, top_n: int) -> int:
    """Count visible terminal boxes, including placeholders for hidden subtrees."""
    if node["kind"] == "leaf" or depth >= top_n:
        return 1
    return sum(_visible_width(child, depth + 1, top_n) for _, child in _branches(node))


def _node_label(node: TreeNode, model: DTLModel) -> str:
    """Describe a learned node using the model's feature and class order."""
    heading: str
    if node["kind"] == "leaf":
        heading = "Daun"
    else:
        feature: str = model["feature_names"][node["feature_index"]]
        condition: str = f"{feature} <= {node['threshold']:.6g}?" if node["kind"] == "numeric" else feature
        heading = textwrap.fill(condition, width=28)
    distribution: str = ", ".join(
        f"{label}: {count}" for label, count in zip(model["classes"], node["counts"], strict=True)
    )
    return (
        f"{heading}\nSampel: {node['samples']}\n"
        f"{textwrap.fill('Kelas: ' + distribution, width=28)}\nPrediksi: {node['prediction']}"
    )


def _layout_subtree(
    node: TreeNode,
    model: DTLModel,
    top_n: int,
    depth: int,
    start_x: float,
    parent_x: float | None,
    branch_label: str,
) -> tuple[DiagramNode, ...]:
    """Return a fresh layout without changing the trained tree."""
    width: int = _visible_width(node, depth, top_n)
    x: float = start_x + width / 2
    truncated: bool = node["kind"] != "leaf" and depth >= top_n
    kind: NodeKind = "truncated" if truncated else "leaf" if node["kind"] == "leaf" else "decision"
    label: str = (
        f"...\nSubtree disembunyikan\nSampel: {node['samples']}"
        if truncated else _node_label(node, model)
    )
    current: DiagramNode = {
        "kind": kind, "label": label, "x": x, "depth": depth,
        "parent_x": parent_x, "branch_label": branch_label,
    }
    if node["kind"] == "leaf" or truncated:
        return (current,)
    descendants: tuple[DiagramNode, ...] = ()
    child_start: float = start_x
    for edge_label, child in _branches(node):
        descendants += _layout_subtree(child, model, top_n, depth + 1, child_start, x, edge_label)
        child_start += _visible_width(child, depth + 1, top_n)
    return (current,) + descendants


def export_tree_image(model: DTLModel, top_n: int, output_path: Path) -> Path:
    """Export the learned DTL tree to PNG, SVG or PDF and return its path.

    Run after fit_dtl, for example:
    export_tree_image(model, top_n=3, output_path=Path("output/tree_top3.png"))

    top_n counts decision levels from the root: 1 shows the root decision,
    2 also shows its child decisions. Actual leaves immediately below visible
    decisions remain visible. Deeper decisions become explicit placeholders,
    never prediction leaves. A positive top_n beyond the tree depth shows the
    whole tree. This setting affects only the image, not training or prediction.
    The output extension selects the format; missing parent directories are
    created. No Graphviz installation is needed.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError(f"top_n must be a positive integer counting decision levels; received {top_n!r}.")
    if output_path.suffix.lower() not in {".png", ".svg", ".pdf"}:
        raise ValueError(f"Use a .png, .svg or .pdf output path; received {str(output_path)!r}.")

    nodes: tuple[DiagramNode, ...] = _layout_subtree(model["tree"], model, top_n, 0, 0.0, None, "")
    width: int = _visible_width(model["tree"], 0, top_n)
    depth: int = max(node["depth"] for node in nodes)
    line_count: int = max(len(node["label"].splitlines()) for node in nodes)
    row_height: float = max(2.0, line_count * 0.18 + 0.8)
    figure: Figure = Figure(figsize=(max(8.0, width * 2.8), (depth + 1) * row_height + 1.0))
    axes: Axes = figure.subplots()
    colors: dict[NodeKind, str] = {
        "decision": "#DBEAFE", "leaf": "#DCFCE7", "truncated": "#F1F5F9",
    }
    text_artists: dict[tuple[float, int], Text] = {
        (node["x"], node["depth"]): axes.text(
            node["x"], -node["depth"], node["label"], ha="center", va="center", fontsize=9,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": colors[node["kind"]], "edgecolor": "#475569"},
            zorder=3,
        )
        for node in nodes
    }
    for node in nodes:
        parent_x: float | None = node["parent_x"]
        if parent_x is not None:
            axes.annotate(
                "", xy=(node["x"], -node["depth"]),
                xytext=(parent_x, 1 - node["depth"]),
                arrowprops={
                    "arrowstyle": "->", "color": "#64748B", "shrinkA": 4, "shrinkB": 4,
                    "patchA": text_artists[(parent_x, node["depth"] - 1)].get_bbox_patch(),
                    "patchB": text_artists[(node["x"], node["depth"])].get_bbox_patch(),
                },
                # Draw after text so arrow clipping uses the current box bounds.
                zorder=4,
            )
            axes.text(
                parent_x * 0.45 + node["x"] * 0.55, 0.45 - node["depth"],
                textwrap.fill(node["branch_label"], width=20),
                ha="center", va="center", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 2}, zorder=5,
            )
    axes.set_xlim(-0.2, width + 0.2)
    axes.set_ylim(-depth - 0.6, 0.6)
    axes.set_axis_off()
    figure.suptitle(f"Decision Tree — Top {top_n} Tingkat Keputusan", fontsize=15, fontweight="bold")
    figure.text(
        0.5, 0.02, "Biru: keputusan | Hijau: daun prediksi | Abu-abu: subtree disembunyikan (...)",
        ha="center", fontsize=10,
    )
    figure.subplots_adjust(left=0.03, right=0.97, bottom=0.08, top=0.92)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    return output_path


def main() -> None:
    """Render a saved DTL bundle without rerunning notebook training.

    From the repository root:
    python -m src.algorithm.decision_tree_graph --bundle output/dtl_template/final_bundle.pkl
        --top-n 3 --output output/decision_tree_top3.png

    --bundle points to a pickle produced by this repository's save_model with
    the trained DTL model under the 'model' key.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="Ekspor gambar percabangan DTL.")
    parser.add_argument("--bundle", type=Path, required=True, help="Lokasi bundle DTL hasil save_model.")
    parser.add_argument("--top-n", type=int, required=True, help="Jumlah tingkat keputusan dari root (minimal 1).")
    parser.add_argument("--output", type=Path, required=True, help="Lokasi gambar .png, .svg atau .pdf.")
    arguments: argparse.Namespace = parser.parse_args()
    bundle_path: Path = arguments.bundle
    bundle: object = load_model(bundle_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"DTL bundle {str(bundle_path)!r} must be a dictionary containing 'model'.")
    model: DTLModel = cast(DTLBundle, bundle)["model"]
    output_path: Path = export_tree_image(model, arguments.top_n, arguments.output)
    print(f"Gambar tree tersimpan di: {output_path}")


if __name__ == "__main__":
    main()
