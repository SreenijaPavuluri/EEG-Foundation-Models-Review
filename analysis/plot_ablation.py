"""
Figure 4: Ablation Study — horizontal bar chart.
4 configs: Full, -Temporal, -Evidence, -Both
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def plot_ablation(ablation_csv: str = "results/tables/ablation_results.csv",
                  out_dir: str = "results/figures"):
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(ablation_csv):
        print(f"WARNING: {ablation_csv} not found. Run ablation first.")
        return

    df = pd.read_csv(ablation_csv)
    # Take main 4 ablation configs (first 4 rows)
    ablation_labels = [
        "Full MedRAG-TE (λ=0.1)",
        "-Temporal",
        "-Evidence",
        "-Both (=NaiveRAG)",
    ]
    df_ab = df[df["Method"].isin(ablation_labels)].copy()
    # Preserve order
    df_ab["_order"] = df_ab["Method"].map({m: i for i, m in enumerate(ablation_labels)})
    df_ab = df_ab.sort_values("_order")

    methods = df_ab["Method"].tolist()
    accs = (df_ab["Accuracy"] * 100).tolist()
    eqs  = (df_ab["EQS"] * 100).tolist()

    palette = sns.color_palette("colorblind", 2)
    y = np.arange(len(methods))
    height = 0.3

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("white")

    b1 = ax.barh(y + height / 2, accs, height, label="Accuracy (%)", color=palette[0])
    b2 = ax.barh(y - height / 2, eqs,  height, label="EQS (×100)",   color=palette[1])

    # Bold Full MedRAG-TE
    b1[0].set_edgecolor("black"); b1[0].set_linewidth(2)
    b2[0].set_edgecolor("black"); b2[0].set_linewidth(2)

    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=10)
    ax.set_xlabel("Score", fontsize=11)
    ax.set_title("MedRAG-TE Ablation Study", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.4)
    sns.despine(ax=ax)

    # Value labels
    for bar in b1:
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.1f}", va="center", fontsize=8)
    for bar in b2:
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.1f}", va="center", fontsize=8)

    plt.tight_layout()
    for fmt in ("png", "pdf"):
        path = os.path.join(out_dir, f"fig4_ablation.{fmt}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_ablation()
