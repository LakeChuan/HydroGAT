import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_horizon_nse_from_csv(csv_path, save_fig=None):
    """
    Re-plot NSE vs. forecast-lead using a CSV produced by `plot_horizon_nse`.

    Parameters
    ----------
    csv_path : str
        Path to the CSV (or tab-delimited TXT) with columns 'hour' and 'nse'.
    save_fig : str or None, optional
        If given, the figure is written to this path (PNG, PDF, …).

    Returns
    -------
    pandas.DataFrame
        The dataframe that was plotted (handy for further inspection).
    """
    # auto-detect delimiter so it works for .csv (',') or .txt ('\t')
    df = pd.read_csv(csv_path, sep=None, engine="python")
    print(f"Loaded data from {csv_path!r} with shape {df.shape}")
    if not {"hour", "nse"}.issubset(df.columns):
        raise ValueError(f"{csv_path} must contain 'hour' and 'nse' columns.")

    plt.figure(figsize=(10, 3.5))
    plt.plot(df["hour"], df["nse"], marker="o")
    plt.xlabel("Forecast lead (hour)")
    plt.ylabel("NSE")
    plt.title("NSE vs. forecast lead-time")
    # plt.xticks(df["hour"])               # exact hours from the file
    # show xticks every 6 hours
    plt.xticks(range(0, int(df["hour"].max()) + 1, 6))
    plt.grid(True, ls="--", lw=0.5)
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        print(f"Saved figure to {save_fig!r}")

    plt.show()
    return df

path_to_dir="/global/homes/s/sark777/HydroGNN/checkpoints/38203039_gpu32_checkpoint_with-catchment-relationship"
input_path = os.path.join(path_to_dir, "cedar-river-basin_stgcnwave_heads4_epoch100_lr0.001_patience5_input72_output72_batch8_controlTTSS_y2012_2018_m5-9_horizon_nse.csv")
output_path = os.path.join(path_to_dir, "cedar-river-basin_stgcnwave_heads4_epoch100_lr0.001_patience5_input72_output72_batch8_controlTTSS_y2012_2018_m5-9_horizon_nse.png")
df = plot_horizon_nse_from_csv(input_path, save_fig=output_path)