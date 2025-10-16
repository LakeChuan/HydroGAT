import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# add global plotting parameters
plt.rcParams.update({
    'font.size': 14,
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.linewidth': 0.5,
    'legend.loc': 'upper left',
    'legend.frameon': False,
})
# Replace with your actual CSV path
csv_path = "/global/homes/s/sark777/HydroGNN/checkpoints_perlmutter/cedar-river-basin/best_checkpoints/tgcn-hetero_38984658_gpu16_checkpoint_with-catchment-relationship/cedar-river-basin_tgcn-hetero_epoch100_lr0.01_patience5_input72_output72_batch8_controlTST_y2012_2018_m5-9_seasonal_nse.csv"

# Load the data
df = pd.read_csv(csv_path)

# Pivot so each year becomes a column
pivot = df.pivot(index="station_id", columns="year", values="seasonal_nse")

# Prepare for plotting
stations = pivot.index.astype(str)
years = sorted(df["year"].unique())
x = np.arange(len(stations))
width = 0.35  # width of the bars

# Create figure
fig, ax = plt.subplots(figsize=(10, 4))

# Plot bars for each year
for i, year in enumerate(years):
    ax.bar(x + i * width, pivot[year], width, label=str(year))

# Annotate values on top of bars
for i, year in enumerate(years):
    for j, val in enumerate(pivot[year]):
        ax.text(x[j] + i * width, val + 0.01, f"{val:.2f}",
                ha="center", va="bottom", rotation=90, fontsize=12)

# Formatting
ax.set_xticks(x + width / 2)
ax.set_xticklabels(stations, rotation=45)
ax.set_xlabel("Station ID")
ax.set_ylabel("NSE")
# add space in y axis for annotations
ax.set_ylim(0, 1.2)
ax.set_title("Per-Station NSE for 2017 vs 2018")
ax.legend(title="Year", frameon=True, ncol=len(years), loc='lower right')
plt.tight_layout()

# Display plot
plt.savefig("seasonal_nse_plot.png", dpi=500, bbox_inches='tight')
