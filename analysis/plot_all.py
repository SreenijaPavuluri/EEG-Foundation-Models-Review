"""
Run all 4 figure scripts.
Usage: python analysis/plot_all.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.plot_architecture  import plot_architecture
from analysis.plot_main_results  import plot_main_results
from analysis.plot_temporal_dist import plot_temporal_dist
from analysis.plot_ablation      import plot_ablation

if __name__ == "__main__":
    print("Generating Figure 1: Architecture...")
    plot_architecture()

    print("Generating Figure 2: Main Results...")
    plot_main_results()

    print("Generating Figure 3: Temporal Distribution...")
    plot_temporal_dist()

    print("Generating Figure 4: Ablation...")
    plot_ablation()

    print("\nAll figures saved to results/figures/")
