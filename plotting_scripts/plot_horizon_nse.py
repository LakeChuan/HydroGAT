import os, glob, pandas as pd
import matplotlib.pyplot as plt

def plot_two_basins(base_dirs, model_keywords):
    # create one subplot per basin
    fig, axes = plt.subplots(1, len(base_dirs), figsize=(4*len(base_dirs), 3), sharey=True)
    
    for ax, base_dir in zip(axes, base_dirs):
        max_hour = 0
        basin = os.path.basename(os.path.dirname(base_dir))
        
        for keyword in model_keywords:
            # locate CSV
            dirs = glob.glob(os.path.join(base_dir, f"*{keyword}*"))
            if not dirs: 
                continue
            csvs = glob.glob(os.path.join(dirs[0], "*_horizon_nse.csv"))
            if not csvs: 
                continue
            
            df = pd.read_csv(csvs[0])
            df = df[df['hour'] % 6 == 0]
            if df.empty: 
                continue
            
            label = "HydroGAT (Ours)" if keyword=="tgcn-hetero" else keyword.upper()
            ax.plot(df['hour'], df['nse'], label=label)
            max_hour = max(max_hour, df['hour'].max())
        
        if basin == "desmoines-river-basin":
            # change it to "Des Moines River Basin"
            basin = "Des Moines River Basin"
        elif basin == "cedar-river-basin":
            # change it to "Cedar River Basin"
            basin = "Cedar River Basin"
        ax.set_title(basin)
        ax.set_xlabel("Lead time (h)")
        if ax is axes[0]:
            ax.set_ylabel("NSE")
        ax.set_xticks(range(0, int(max_hour)+1, 6))
        ax.grid(True, ls="--", lw=0.5)
    
    # shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels,
               loc="upper center",
               ncol=len(labels),
               frameon=False,
               bbox_to_anchor=(0.5, 1))
    
    # leave room for legend and save without clipping
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig("two_basins_nse.png", dpi=500, bbox_inches='tight')

# Example usage:
basin_names = ["cedar-river-basin", "desmoines-river-basin"]
root = "/global/homes/s/sark777/HydroGNN/checkpoints_perlmutter"
base_dirs = [os.path.join(root, b, "best_checkpoints") for b in basin_names]
model_keywords = ["dcrnn", "stgcnwave", "graphwavenet", "rgcn", "gcrnn", "tgcn-hetero"]

plot_two_basins(base_dirs, model_keywords)
