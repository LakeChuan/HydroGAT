import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_per_target_distribution(base_dir: str, model_keyword: str):
    """
    Search for the folder matching `model_keyword` under `base_dir`, 
    find the *_per_target_metrics.csv file, then plot the distribution
    of NSE and KGE across [(-∞,0], (0,0.1], …, (0.9,1.0]] bins.
    Saves:
      {basin}_per_target_dist.png
      {basin}_per_target_dist_legend.png
    """
    # 1) find the model directory
    candidates = glob.glob(os.path.join(base_dir, f"*{model_keyword}*"))
    dirs = [d for d in candidates if os.path.isdir(d)]
    if not dirs:
        raise FileNotFoundError(f"No directory found for '{model_keyword}'")
    model_dir = dirs[0]

    # 2) find the per_target_metrics CSV
    csv_list = glob.glob(os.path.join(model_dir, "*_per_target_metrics.csv"))
    if not csv_list:
        raise FileNotFoundError(f"No per_target_metrics CSV in '{model_dir}'")
    df = pd.read_csv(csv_list[0])

    # 3) define our bins and labels
    edges = [-np.inf] + list(np.arange(0.0, 1.0, 0.1)) + [1.0]
    labels = [
        "(-∞,0]", 
        "(0,0.1]", "(0.1,0.2]", "(0.2,0.3]", "(0.3,0.4]",
        "(0.4,0.5]", "(0.5,0.6]", "(0.6,0.7]", "(0.7,0.8]",
        "(0.8,0.9]", "(0.9,1.0]"
    ]

    # 4) bin and count for NSE and for KGE
    nse_bins = pd.cut(df['nse'], bins=edges, labels=labels)
    kge_bins = pd.cut(df['kge'], bins=edges, labels=labels)
    nse_counts = nse_bins.value_counts(sort=False)
    kge_counts = kge_bins.value_counts(sort=False)

    # 5) plot
    x = np.arange(len(labels))
    width = 0.4

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(x - width/2, nse_counts, width, label="NSE")
    ax.bar(x + width/2, kge_counts, width, label="KGE")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Number of Targets")
    # y ticks should be integers
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    basin = os.path.basename(os.path.dirname(base_dir))
    ax.set_title(f"{basin}")
    output_dir = "per_target_plots"
    os.makedirs(output_dir, exist_ok=True)
    ax.grid(axis="y", ls="--", lw=0.5)
    # add legend
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{output_dir}/{basin}_per_target_dist.png", dpi=700, bbox_inches="tight")


# === example usage ===
if __name__ == "__main__":
    basin = "desmoines-river-basin"
    # basin = "cedar-river-basin"
    base_directory = f"/global/homes/s/sark777/HydroGNN/checkpoints_perlmutter/{basin}/best_checkpoints"
    # pick the model folder by keyword:
    plot_per_target_distribution(base_directory, "tgcn-hetero")
