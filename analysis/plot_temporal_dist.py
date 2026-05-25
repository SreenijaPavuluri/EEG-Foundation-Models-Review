"""
Figure 3: Temporal Distribution — violin plots of retrieved doc years.
NaiveRAG vs MedRAG-TE.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_temporal_dist(raw_dir: str = "results/raw",
                       out_dir: str = "results/figures"):
    os.makedirs(out_dir, exist_ok=True)

    # Load retrieved years from NaiveRAG and MedRAG-TE
    naive_path = os.path.join(raw_dir, "NaiveRAG_retrieved.json")
    te_path    = os.path.join(raw_dir, "MedRAG-TE_retrieved.json")

    if not os.path.exists(naive_path) or not os.path.exists(te_path):
        print(f"WARNING: Retrieved doc files not found in {raw_dir}. Run experiments first.")
        return

    with open(naive_path) as f:
        naive_data = json.load(f)
    with open(te_path) as f:
        te_data = json.load(f)

    naive_years = [y for item in naive_data for y in item["retrieved_years"]]
    te_years    = [y for item in te_data    for y in item["retrieved_years"]]

    df = pd.DataFrame({
        "Year": naive_years + te_years,
        "Method": ["NaiveRAG"] * len(naive_years) + ["MedRAG-TE"] * len(te_years),
    })

    palette = sns.color_palette("colorblind", 2)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("white")

    sns.violinplot(data=df, x="Method", y="Year", palette=palette, ax=ax,
                   inner="box", cut=0)

    ax.set_title("Distribution of Retrieved Document Years\nNaiveRAG vs MedRAG-TE",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Retrieval Method", fontsize=11)
    ax.set_ylabel("Publication Year", fontsize=11)
    ax.grid(axis="y", alpha=0.4)
    sns.despine(ax=ax)

    # Annotate means
    for i, (method, color) in enumerate(zip(["NaiveRAG", "MedRAG-TE"], palette)):
        mean_y = np.mean([y for y, m in zip(df["Year"], df["Method"]) if m == method])
        ax.axhline(mean_y, xmin=i * 0.5 + 0.05, xmax=i * 0.5 + 0.45,
                   linestyle="--", color=color, linewidth=1.5, alpha=0.8)
        ax.text(i, mean_y + 0.5, f"μ={mean_y:.0f}", ha="center", fontsize=9,
                color=color, fontweight="bold")

    plt.tight_layout()
    for fmt in ("png", "pdf"):
        path = os.path.join(out_dir, f"fig3_temporal_dist.{fmt}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_temporal_dist()
