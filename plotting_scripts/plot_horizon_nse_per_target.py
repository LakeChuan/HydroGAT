import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# set global plotting parameters
plt.rcParams.update({
    'font.size': 14,
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.linewidth': 0.5,
    'legend.loc': 'upper left',
    'legend.frameon': False,
})

def plot_horizon_nse_from_csv(csv_path, save_fig=None):
    """
    Plot NSE vs. lead hour for each target station from a precomputed CSV.

    Args:
      csv_path    : path to CSV file with 'hour' column and station ID columns
      save_fig    : path to save the figure (optional)
    """
    # Load CSV with hour as index
    df = pd.read_csv(csv_path, index_col='hour')
    hours = df.index.to_numpy()

    # Prepare markers and linestyles
    markers = ['o','s','^','D','v','<','>','P','X','*']
    linestyles = ['-','--','-.',':']

    # Plot
    plt.figure(figsize=(10, 4))
    for i, station in enumerate(df.columns):
        plt.plot(
            hours, 
            df[station].to_numpy(), 
            # marker=markers[i % len(markers)], 
            linestyle=linestyles[i % len(linestyles)], 
            linewidth=2.0,
            label=station
        )
    
    # Formatting
    yticks = np.arange(0.0, 1.1, 0.1)
    plt.yticks(yticks)
    # only show x-ticks for every 6 hours and start at 0; show 0
    xticks = np.arange(0, len(hours), 6)
    plt.xticks(xticks, hours[xticks], rotation=90)
    plt.xlabel("Forecast lead (hour)")
    plt.ylabel("NSE")
    plt.title("Per-target NSE vs. Lead Time")
    # plt.xticks(hours, rotation=90)
    plt.grid(True, ls='--', lw=0.5)
    plt.legend(title="Station IDs", bbox_to_anchor=(1.0, 1), ncol=2, loc='upper left', fontsize='small')
    plt.tight_layout()
    
    # Save if requested
    if save_fig:
        plt.savefig(save_fig, dpi=500, bbox_inches='tight')
        print(f"Saved figure to {save_fig!r}")
    
    plt.show()

# Example usage:
plot_horizon_nse_from_csv("/global/homes/s/sark777/HydroGNN/checkpoints_perlmutter/cedar-river-basin/best_checkpoints/tgcn-hetero_38984658_gpu16_checkpoint_with-catchment-relationship/cedar-river-basin_tgcn-hetero_epoch100_lr0.01_patience5_input72_output72_batch8_controlTST_y2012_2018_m5-9_horizon_per_target_nse.csv", save_fig="per_target_horizon_nse_plot.png")
