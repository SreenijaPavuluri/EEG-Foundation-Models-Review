"""
Figure 1: MedRAG-TE System Architecture diagram.
Uses matplotlib patches only — no external tools.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch


def draw_box(ax, x, y, w, h, label, color, fontsize=9, text_color="black"):
    box = mpatches.FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02",
        facecolor=color, edgecolor="black", linewidth=1.2, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color=text_color, zorder=4,
            wrap=True, multialignment="center")


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5),
        zorder=5,
    )


def plot_architecture(out_dir: str = "results/figures"):
    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("#f8f9fa")

    BLUE   = "#4C72B0"
    GREEN  = "#55A868"
    ORANGE = "#DD8452"
    PURPLE = "#8172B2"
    RED    = "#C44E52"
    TEAL   = "#64B5CD"
    GRAY   = "#8c8c8c"

    # Query box
    draw_box(ax, 1.2, 2.5, 1.8, 0.7, "Clinical\nQuery", BLUE, text_color="white")

    # Embedder
    draw_box(ax, 3.2, 3.3, 1.8, 0.7, "Dense\nEmbedder\n(MiniLM-L6)", TEAL)
    # BM25
    draw_box(ax, 3.2, 1.7, 1.8, 0.7, "BM25\nSparse Retrieval", TEAL)

    # Arrows from query
    arrow(ax, 2.1, 2.7, 2.3, 3.1)
    arrow(ax, 2.1, 2.3, 2.3, 1.9)

    # Candidate chunks
    draw_box(ax, 5.3, 2.5, 1.8, 0.7, "Candidate\nChunks\n(FAISS top-50)", GREEN)
    arrow(ax, 4.1, 3.3, 4.4, 2.8)
    arrow(ax, 4.1, 1.7, 4.4, 2.2)

    # TE Scoring box (highlighted)
    draw_box(ax, 7.5, 2.5, 2.2, 1.4, "TE Scoring\n──────────\nw_temporal × w_evidence\n× cosine_sim", ORANGE, fontsize=8)
    arrow(ax, 6.2, 2.5, 6.4, 2.5)

    # Re-ranked top-5
    draw_box(ax, 9.6, 2.5, 1.6, 0.7, "Re-ranked\nTop-5\nChunks", PURPLE, text_color="white")
    arrow(ax, 8.6, 2.5, 8.8, 2.5)

    # Generator
    draw_box(ax, 11.2, 3.3, 1.4, 0.7, "flan-t5-small\nGenerator", RED, text_color="white")
    # Explanation
    draw_box(ax, 11.2, 1.7, 1.4, 0.7, "Explanation\n(PMID+Year\n+EvidType)", GRAY, text_color="white", fontsize=7)

    arrow(ax, 10.4, 2.7, 10.5, 3.0)
    arrow(ax, 10.4, 2.3, 10.5, 2.0)

    # Answer label
    ax.text(11.2, 4.2, "yes/no/maybe", ha="center", va="center",
            fontsize=9, color=RED, fontweight="bold",
            bbox=dict(boxstyle="round", facecolor="white", edgecolor=RED))
    arrow(ax, 11.2, 3.65, 11.2, 4.0)

    # Formula inset
    ax.text(7.5, 0.55,
            r"$S_{te} = S_{cos} \times w_t \times w_e$",
            ha="center", va="center", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff3cd", edgecolor=ORANGE, linewidth=1.5))

    ax.set_title("MedRAG-TE: Temporally-Aware Evidence-Graded RAG System", fontsize=12, fontweight="bold", pad=10)

    for fmt in ("png", "pdf"):
        path = os.path.join(out_dir, f"fig1_architecture.{fmt}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_architecture()
