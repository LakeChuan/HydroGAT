
from matplotlib.dates import DateFormatter
from typing import List, Tuple, Optional
from preprocess import utils
import dgl
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import math
import sys
import os
import matplotlib
matplotlib.use("Agg")

# Add parent directory to path so imports work when oss is the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def plot_horizon_nse_per_target(all_preds, all_labels, station_labels,
                                save_fig=None, save_data=None):
    """
    Plot NSE vs. lead hour for each target station on a single figure.

    Args:
      all_preds      : Tensor/ndarray, shape (N_samples, n_targets, O)
      all_labels     : Tensor/ndarray, same shape
      station_labels : list of str, length n_targets
      save_fig       : path, if provided will save the figure
      save_data      : path, if provided will dump a CSV of NSEs
    """
    # to numpy arrays
    p = all_preds.cpu().numpy() if hasattr(
        all_preds, "cpu") else np.asarray(all_preds)
    y = all_labels.cpu().numpy() if hasattr(
        all_labels, "cpu") else np.asarray(all_labels)

    N, n_targets, O = p.shape
    hours = np.arange(1, O+1)

    # compute per-target, per-horizon NSE
    nse = np.zeros((n_targets, O), dtype=float)
    for t in range(n_targets):
        for h in range(O):
            yt = y[:, t, h].ravel()
            yp = p[:, t, h].ravel()
            sse = np.sum((yt - yp) ** 2)
            sst = np.sum((yt - yt.mean()) ** 2)
            nse[t, h] = 1 - sse/sst if sst > 0 else np.nan

    # optionally save data
    if save_data:
        df = pd.DataFrame(nse.T, index=hours, columns=station_labels)
        df.index.name = "hour"
        df.to_csv(save_data)
        print(f"Saved per-target horizon-NSE to {save_data!r}")

    # plot
    plt.figure(figsize=(15, 6))
    markers = ['o', 's', '^', 'D', 'v', '<',
               '>', 'P', 'X', '*']  # cycle through
    linestyles = ['-', '--', '-.', ':']
    for t, label in enumerate(station_labels):
        m = markers[t % len(markers)]
        ls = linestyles[t % len(linestyles)]
        plt.plot(hours, nse[t], marker=m, linestyle=ls, label=label)
    # force y-ticks every 0.5 from 0.0 up to 1.0
    yticks = np.arange(0.0, 1.1, 0.1)
    plt.yticks(yticks)
    plt.xlabel("Forecast lead (hour)")
    plt.ylabel("NSE")
    plt.title("Per-target NSE vs. lead-time")
    plt.xticks(hours, rotation=90)
    plt.grid(True, ls="--", lw=0.5)
    plt.legend(title="Station ID", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300, bbox_inches='tight')
        print(f"Saved figure to {save_fig!r}")

    plt.show()
    return nse


def plot_horizon_nse(all_preds, all_labels,
                     save_fig=None,
                     save_data=None):
    """
    NSE for each forecast horizon (lead-time) 1…O
    Args
      all_preds  : Tensor/ndarray (N_samples, n_targets, O)
      all_labels : Tensor/ndarray (same shape)
    """
    # to numpy
    if hasattr(all_preds, "cpu"):
        p = all_preds.cpu().numpy()
        y = all_labels.cpu().numpy()
    else:
        p = np.asarray(all_preds)
        y = np.asarray(all_labels)

    O = p.shape[2]                      # number of forecast hours
    nse_per_h = []
    for h in range(O):
        yt = y[:, :, h].ravel()
        yp = p[:, :, h].ravel()
        sse = np.sum((yt - yp) ** 2)
        sst = np.sum((yt - yt.mean()) ** 2)
        nse_per_h.append(1 - sse / sst if sst > 0 else np.nan)

    hours = np.arange(1, O + 1)

    # optional CSV/TXT
    if save_data:
        pd.DataFrame({"hour": hours, "nse": nse_per_h}).to_csv(
            save_data, index=False, sep="," if save_data.endswith(".csv") else "\t"
        )
        print(f"Saved horizon-NSE to {save_data!r}")

    # plot
    plt.figure(figsize=(8, 3.5))
    plt.plot(hours, nse_per_h, marker="o")
    plt.xlabel("Forecast lead (hour)")
    plt.ylabel("NSE")
    plt.title("NSE vs. lead-time")
    plt.xticks(hours, rotation=90)
    plt.grid(True, ls="--", lw=0.5)
    plt.tight_layout()
    if save_fig:
        plt.savefig(save_fig, dpi=300)
        print(f"Saved figure to {save_fig!r}")
    plt.show()

    return nse_per_h


def extract_and_plot_catchment_attention_heads_from_tensor(
    attn, graph, target_node_indices, max_cols=4, figsize_per_plot=(4, 4), filename="catchment_attention_heads.png",
    node_to_station=None,  # Optional mapping for station IDs
):
    """
    Visualize catchment attention heads only among target nodes.

    Args:
        attn (Tensor): shape (T, E, H) or (E, H)
        graph (DGLGraph): full graph with .edata["edge_type"]
        target_node_indices (Tensor): 1D tensor of target node IDs
    """
    # Step 1: reduce attention to shape (E, H)
    attn_np = attn.cpu().numpy()
    if attn_np.ndim == 3:
        attn_np = attn_np[0]

    # Step 2: extract catchment edges
    catch_mask = (graph.edata['edge_type'] == 1)
    g_catch = dgl.edge_subgraph(graph, catch_mask, relabel_nodes=False)
    eids = g_catch.edata[dgl.EID]
    src, dst = graph.find_edges(eids)
    src, dst = src.cpu().numpy(), dst.cpu().numpy()

    # Map target nodes to matrix indices
    target_nodes = target_node_indices.cpu().numpy()
    node_to_idx = {nid: i for i, nid in enumerate(target_nodes)}
    num_targets = len(target_nodes)
    num_heads = attn_np.shape[1]

    # Build labels for axes
    if node_to_station:
        station_labels = [str(node_to_station[int(nid)])
                          for nid in target_nodes]
    else:
        station_labels = [str(nid) for nid in target_nodes]

    # Layout
    cols = min(num_heads, max_cols)
    rows = int(np.ceil(num_heads / cols))
    fig, axes = plt.subplots(rows, cols,
                             figsize=(
                                 cols * figsize_per_plot[0], rows * figsize_per_plot[1]),
                             squeeze=False)

    # Plot each attention head
    for h in range(num_heads):
        # build adjacency of attention scores
        A = np.zeros((num_targets, num_targets), dtype=float)
        scores = attn_np[:, h]
        for u, v, w in zip(src, dst, scores):
            if u in node_to_idx and v in node_to_idx:
                ui = node_to_idx[u]
                vi = node_to_idx[v]
                A[ui, vi] = float(w)

        r, c = divmod(h, cols)
        ax = axes[r][c]
        sns.heatmap(
            A,
            ax=ax,
            square=True,
            cmap='viridis',
            vmax=A.max(),
            cbar_kws={'label': f'Head {h}'},
            xticklabels=False,
            yticklabels=False
        )
        # set customized tick labels
        centers = np.arange(num_targets) + 0.5
        ax.set_xticks(centers)
        ax.set_yticks(centers)

        ax.set_xticklabels(station_labels, rotation=90, fontsize='small')
        ax.set_yticklabels(station_labels, rotation=0, fontsize='small')

        ax.set_xlim(0, num_targets)
        ax.set_ylim(num_targets, 0)

        ax.set_xlabel('Target station (dst)')
        ax.set_ylabel('Target station (src)')
        ax.set_title(f'Head {h}')

    # remove unused axes
    for idx in range(num_heads, rows * cols):
        r, c = divmod(idx, cols)
        fig.delaxes(axes[r][c])

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig)
    print(
        f"Saved target-only attention heatmaps for {num_heads} heads to {filename}")


def plot_seasonal_timeseries_grid(checkpoint_path: str, per_target_metrics: list, label_cont: np.ndarray, pred_cont: np.ndarray, label_len_lst: list, I: int, params, test_seasons: int):
    """
    Returns:
      seasonal_nses: list[list[float]] shape (test_seasons, n_targets)
      seasonal_records: list[dict] for CSV
    """
    base, _ = os.path.splitext(checkpoint_path)
    csv_base = base + "_per_target_metrics.csv"  # only for naming other figs

    first_year = int(params["year_end"]) - test_seasons + 1
    n_targets = len(per_target_metrics)
    seasonal_nses = []
    seasonal_records = []

    cursor = 0
    for s in range(test_seasons):
        T_s = label_len_lst[s]
        year = first_year + s
        start, end = cursor, cursor + T_s
        cursor = end

        # time axis
        season_start_utc = pd.Timestamp(
            year=year, month=int(params['month_start']), day=1, tz="UTC"
        ) + pd.Timedelta(hours=I)
        times = pd.date_range(start=season_start_utc,
                              periods=T_s, freq="h", tz="UTC").tz_localize(None)

        # figure grid
        ncols = min(6, n_targets)
        nrows = math.ceil(n_targets / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(
            ncols * 4, nrows * 4), squeeze=False, sharex=True)
        axes = axes.flatten()

        this_season_nses = []
        for idx, (_, sid, *_) in enumerate(per_target_metrics):
            obs_s = label_cont[idx, start:end]
            pred_s = pred_cont[idx, start:end]
            nse_s = utils.compute_nse(obs_s, pred_s)
            r2_s = (np.corrcoef(obs_s, pred_s)[0, 1]**2
                    if np.std(obs_s) > 0 and np.std(pred_s) > 0 else np.nan)
            this_season_nses.append(nse_s)

            ax = axes[idx]
            ax.plot(times, obs_s,  label="Obs")
            ax.plot(times, pred_s, label="Pred", linestyle="--")
            ax.set_title(
                f"Station {sid}\nSeason NSE {nse_s:.2f}, R² {r2_s:.2f}", fontsize=10)
            ax.set_xlabel("Time")
            ax.set_ylabel("Discharge")
            ax.legend(fontsize="small")
            ax.xaxis.set_major_formatter(
                plt.matplotlib.dates.DateFormatter('%m/%d'))

            seasonal_records.append(
                {"station_id": sid, "year": year, "seasonal_nse": nse_s})

        for ax_unused in axes[n_targets:]:
            fig.delaxes(ax_unused)

        plt.tight_layout()
        fname = csv_base.replace(
            "_per_target_metrics.csv", f"_timeseries_test_{year}_stitched.png")
        plt.savefig(fname, dpi=300)
        plt.close(fig)
        print(f"[Eval] Saved seasonal plot for {year}: {fname}")

        seasonal_nses.append(this_season_nses)

    return seasonal_nses, seasonal_records


def barplot_per_year_nse(checkpoint_path, seasonal_nses, per_target_metrics, test_seasons, args):
    """Bar plot comparing per-station NSE across test seasons (assumes 2 seasons like your current code)."""
    years = [int(args.year_end) - test_seasons +
             1 + i for i in range(test_seasons)]
    station_ids_ordered = [sid for (_, sid, *_) in per_target_metrics]
    n_targets = len(station_ids_ordered)

    arr = np.array(seasonal_nses)     # (test_seasons, n_targets)

    # clamp below 0 to 0 for display
    vals = [np.where(arr[i] >= 0, arr[i], 0.0) for i in range(test_seasons)]
    bottom = 0.0
    fig_height = 8.0
    if args.basin_name == "cedar-river-basin":
        fig_height = 8.0
        bottom = 0.4
    elif args.basin_name == "desmoines-river-basin":
        fig_height = 9.0
        bottom = 0.0

    fig, ax = plt.subplots(figsize=(n_targets * 0.6 + 2, fig_height))
    x = np.arange(n_targets)
    width = 0.35

    bars = []
    for i in range(test_seasons):
        bars.append(ax.bar(x + (i - (test_seasons-1)/2)*width,
                    vals[i], width, label=str(years[i])))

    ax.set_xlabel("Station IFC ID", fontsize=13)
    ax.set_ylabel("NSE", fontsize=13)
    ax.set_title(f"Per-Station NSE: " +
                 " vs ".join(map(str, years)), fontsize=16)

    # annotate only if original value >= 0
    offset = 0.02
    for i in range(n_targets):
        for s in range(test_seasons):
            n = arr[s][i]
            if n >= 0:
                y_pos = vals[s][i] + offset if n >= bottom else bottom + offset
                ax.text(x[i] + (s - (test_seasons-1)/2)*width, y_pos, f"{n:.2f}",
                        ha='center', va='bottom', rotation=90, fontsize=12, clip_on=False)

    ax.set_ylim(bottom, 1.05)
    ax.legend(title="Year", ncol=2, fontsize=10, title_fontsize=11,
              loc="lower left", frameon=True, framealpha=0.9, edgecolor="black")
    plt.tight_layout(pad=0)
    outname = checkpoint_path.replace(".pt", "_nse_per_year.png")
    os.makedirs(os.path.dirname(outname), exist_ok=True)
    fig.savefig(outname, dpi=500, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"[Eval] Saved per-station-per-year NSE bar plot → {outname}")


def plot_scatter_stitched(per_target_metrics, label_cont, pred_cont, out_png_path: str):
    """
    label_cont, pred_cont: arrays of shape (n_targets, T_total)
    Saves a grid of scatter plots comparing obs vs pred (stitched) per station.
    """
    n_targets = len(per_target_metrics)
    ncols = min(6, n_targets)
    nrows = math.ceil(n_targets / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(
        ncols * 4, nrows * 4), squeeze=False)
    axes = axes.flatten()

    for idx, (node_id, sid, *_) in enumerate(per_target_metrics):
        obs = label_cont[idx, :]
        pred = pred_cont[idx, :]
        nse_i = utils.compute_nse(obs, pred)
        r2_i = (np.corrcoef(obs, pred)[0, 1]**2
                if np.std(obs) > 0 and np.std(pred) > 0 else np.nan)

        ax = axes[idx]
        ax.scatter(obs, pred, s=4, alpha=0.8)
        mn, mx = min(obs.min(), pred.min()), max(obs.max(), pred.max())
        ax.plot([mn, mx], [mn, mx], 'r--', label="Ideal")
        ax.set_title(
            f"Station {sid}\nNSE {nse_i:.2f}, R² {r2_i:.2f}", fontsize=10)
        ax.set_xlabel("Obs")
        ax.set_ylabel("Pred")
        ax.legend(fontsize="small")

    for ax in axes[n_targets:]:
        fig.delaxes(ax)

    plt.tight_layout()
    plt.savefig(out_png_path, dpi=300)
    plt.close(fig)
    print(f"[Eval] Saved stitched scatter grid → {out_png_path}")
