import numpy as np
import matplotlib.pyplot as plt
import os
import dgl
import torch
import utils
import csv, pandas as pd
from matplotlib.ticker import MaxNLocator
import itertools
from matplotlib.patches import Rectangle

basin_name = "cedar-river-basin"


def load_graph(graph_file):
    """Load and return the graph from file, including self-loops."""
    graph = dgl.load_graphs(graph_file)[0][0]
    graph = utils.convert_to_hetero(graph, 0)

    # gauges
    valid_target_mask = (graph.ndata["labels"] != -1).any(dim=1)
    target_node_indices = torch.where(valid_target_mask)[0]
    station_ids = graph.ndata["ifc_ID"][target_node_indices].cpu().numpy()

    # headline numbers
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    n_catch = graph.number_of_edges("catchment")  # incl. self-loops
    n_flow = graph.number_of_edges("flow")  # incl. self-loops

    print(
        f"Number of nodes: {n_nodes}, total edges: {n_edges}, "
        f"target nodes: {len(target_node_indices)}"
    )
    print(f"Number of catchment edges: {n_catch}, number of flow edges: {n_flow}")

    return graph, station_ids


def load_coordinates(g):
    # 1. load the coordinates
    idx_path = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/ahakimi/HydroGNN/data/cedar-river-basin/graph-with-catchment-relationship/node_indices.npy"
    coords = np.load(idx_path)  # shape (N, 2)

    # --------------------------------------------------------------------
    # 2. quick sanity check
    print("shape :", coords.shape)  # (N_nodes, 2)
    print("dtype :", coords.dtype)  # usually int64
    print("min y :", coords[:, 0].min(), "  max y :", coords[:, 0].max())
    print("min x :", coords[:, 1].min(), "  max x :", coords[:, 1].max())

    # --------------------------------------------------------------------
    # 3. peek at the first handful of nodes
    for i in range(5):
        y, x = coords[i]
        print(f"node {i:4d} → (row={y}, col={x})")

    # confirm gauges still there
    num_targets = (g.ndata["labels"] != -1).any(1).sum().item()
    print("Gauge nodes in graph:", num_targets)

    if "grid_x" not in graph.ndata or "grid_y" not in graph.ndata:
        raise KeyError(
            "No node attributes 'grid_x' and 'grid_y' (int grid "
            "coordinates) in graph."
        )

    xs = graph.ndata["grid_x"].cpu().numpy()
    ys = graph.ndata["grid_y"].cpu().numpy()

    # Print information about the coordinate arrays
    print("X coordinates (grid_x):")
    print(f"  Shape: {xs.shape}")
    print(f"  Min: {xs.min()}, Max: {xs.max()}, Mean: {xs.mean():.2f}")
    print("  First 5 values:", xs[:5])

    print("\nY coordinates (grid_y):")
    print(f"  Shape: {ys.shape}")
    print(f"  Min: {ys.min()}, Max: {ys.max()}, Mean: {ys.mean():.2f}")
    print("  First 5 values:", ys[:5])


def plot_with_matched_indices_debug(
    flow_dir_data,
    precipitation_data,
    matched_indices,
    day_index,
    grid_shape,
    output_file,
    disconnected_indices=None,
):
    """
    Plot the flow direction, precipitation for a single day, and matched target node indices,
    ensuring the alignment of coordinate systems. Additionally, highlight disconnected nodes if provided.

    Parameters:
    - flow_dir_data: numpy.ndarray, flow direction data (2D array).
    - precipitation_data: xarray.DataArray, precipitation data with dimensions [time, lat, lon].
    - matched_indices: list, matched (y, x) indices of target nodes (e.g., from CSV rows with 'grid_y' and 'grid_x').
    - day_index: int, index of the day to visualize from the precipitation data.
    - grid_shape: tuple, shape of the precipitation grid (rows, cols).
    - output_file: str, filename to save the generated plot (will be saved in the "images" directory).
    - disconnected_indices: list (optional), list of (y, x) tuples corresponding to disconnected nodes.
    """
    # Extract a single day's precipitation data
    single_day_precip = precipitation_data.isel(time=day_index)

    # Separate the matched indices into x and y for scatter plotting.
    if matched_indices:
        matched_y, matched_x = zip(
            *[(int(row["grid_y"]), int(row["grid_x"])) for row in matched_indices]
        )
    else:
        matched_x, matched_y = [], []

    # Set up the figure with 3 subplots.
    fig, axs = plt.subplots(1, 3, figsize=(24, 8), constrained_layout=True)

    # Plot 1: Flow direction data.
    # replace 255 values with NaN and use white for the background
    flow_dir_data = np.where(flow_dir_data == 255, np.nan, flow_dir_data)
    flow_dir_im = axs[0].imshow(flow_dir_data, cmap="viridis_r", origin="upper")
    axs[0].set_title("Flow Direction")
    axs[0].set_xlabel("X")
    axs[0].set_ylabel("Y")
    fig.colorbar(flow_dir_im, ax=axs[0], orientation="vertical", label="Flow Direction")

    # Plot 2: Precipitation for the selected day.
    # Transpose to (lat, lon) so the axes match.
    precip_im = axs[1].imshow(
        single_day_precip.transpose("latitude", "longitude").values,
        cmap="Blues",
        origin="upper",
    )
    axs[1].set_title(f"Precipitation (Day {day_index})")
    axs[1].set_xlabel("X")
    axs[1].set_ylabel("Y")
    fig.colorbar(precip_im, ax=axs[1], orientation="vertical", label="Precipitation")

    # Plot 3: Overlay of target nodes on precipitation.
    axs[2].imshow(
        single_day_precip.transpose("latitude", "longitude").values,
        cmap="Blues",
        origin="upper",
    )
    # Plot matched nodes in red.
    if matched_x and matched_y:
        axs[2].scatter(
            matched_x, matched_y, color="red", label="Matched Target Nodes", s=20
        )
    # Plot disconnected nodes in green, if provided.
    if disconnected_indices is not None and len(disconnected_indices) > 0:
        disc_y, disc_x = zip(*[(int(y), int(x)) for y, x in disconnected_indices])
        axs[2].scatter(
            disc_x, disc_y, color="green", marker="x", label="Disconnected Nodes", s=50
        )
    axs[2].set_title("Target Nodes on Precipitation")
    axs[2].set_xlabel("X")
    axs[2].set_ylabel("Y")
    fig.colorbar(precip_im, ax=axs[2], orientation="vertical", label="Precipitation")
    axs[2].legend()

    # Optional: add a grid overlay.
    if grid_shape:
        # Ensure grid_shape elements are integers.
        grid_rows, grid_cols = int(grid_shape[0]), int(grid_shape[1])
        axs[2].set_xticks(np.arange(0, grid_cols, 10))
        axs[2].set_yticks(np.arange(0, grid_rows, 10))
        axs[2].grid(True, which="both", color="gray", linestyle="--", linewidth=0.5)

    # Save the plot in the "images" directory.
    images_dir = "images"
    if not os.path.exists(images_dir):
        os.makedirs(images_dir)
    file_path = os.path.join(images_dir, output_file)
    plt.savefig(file_path)
    plt.close(fig)
    print(f"Debugging plot saved to {file_path}")


def plot_coordinates_debugging(
    data, flipped_data, grid_shape, output_file="debug_coordinates.png"
):
    """
    Plot original and flipped target nodes' coordinates for debugging purposes.

    Parameters:
    - data: pandas.DataFrame, original data with 'grid_x' and 'grid_y' columns
    - flipped_data: pandas.DataFrame, data with 'grid_x' and 'grid_y_flipped' columns
    - grid_shape: tuple, shape of the grid (rows, cols) for plotting
    - output_file: str, file path to save the generated plot
    """
    fig, axs = plt.subplots(1, 2, figsize=(16, 8), constrained_layout=True)

    # Plot original coordinates
    axs[0].imshow(np.zeros(grid_shape), cmap="Greys", origin="upper")
    axs[0].scatter(
        data["grid_x"], data["grid_y"], color="blue", label="Original Coordinates", s=20
    )
    axs[0].set_title("Original Coordinates")
    axs[0].set_xlabel("X")
    axs[0].set_ylabel("Y")
    axs[0].legend()

    # Plot flipped coordinates
    axs[1].imshow(np.zeros(grid_shape), cmap="Greys", origin="upper")
    axs[1].scatter(
        flipped_data["grid_x"],
        flipped_data["grid_y_flipped"],
        color="red",
        label="Flipped Coordinates",
        s=20,
    )
    axs[1].set_title("Flipped Coordinates")
    axs[1].set_xlabel("X")
    axs[1].set_ylabel("Y")
    axs[1].legend()

    file_path = os.path.join("../images", output_file)
    # Save the plot
    plt.savefig(file_path)
    print(f"Debugging plot saved to {file_path}")


def plot_distance(file_path, distance_data, title="Distance Data Map"):
    """
    Load distance data from a TIFF file and plot it on a map with 0 values in white.

    Parameters:
    - file_path (str): Path to the TIFF file.
    - title (str): Title of the plot.

    Returns:
    - distance_data (numpy.ndarray): The distance data as a NumPy array.
    """
    # Mask invalid values (e.g., no data regions)
    masked_data = np.ma.masked_where(distance_data == -9999, distance_data)

    # Create a custom colormap to set 0 values to white
    cmap = plt.cm.viridis
    cmap_colors = cmap(np.arange(cmap.N))
    cmap_colors[0] = np.array([1, 1, 1, 1])  # Set the first color (0 value) to white
    custom_cmap = ListedColormap(cmap_colors)

    # Plot the data
    plt.figure(figsize=(10, 8))
    plt.imshow(masked_data, cmap=custom_cmap, interpolation="nearest")
    plt.colorbar(label="Distance (units)")
    plt.title(title)
    plt.xlabel("Longitude Index")
    plt.ylabel("Latitude Index")

    # Save the plot
    output_path = "../images/distance_data.png"
    plt.savefig(output_path)
    print(f"Plot saved as: {output_path}")


def plot_distance_map_with_nans(
    distance_data, node_indices, out_file="distance_map.png"
):
    """
    Plots a 2D distance map using imshow, then marks with red dots
    any nodes in `node_indices` that have a NaN value in `distance_data`.

    Parameters:
    -----------
    distance_data : np.ndarray (2D)
        The distance map (e.g., shape [rows, cols]).
    node_indices : np.ndarray of shape (N, 2)
        The (y, x) coordinates for each node.
    out_file : str
        Where to save the resulting plot (PNG).

    Returns:
    --------
    None
    """
    # 1) Set up the figure
    plt.figure(figsize=(10, 8))
    # Show the distance map. We assume distance_data can have NaNs,
    # so we can use e.g. 'viridis' colormap and handle them as masked.
    # If you want them shown as white, pass "np.ma.masked_invalid(distance_data)" to imshow.
    plt.imshow(np.ma.masked_invalid(distance_data), cmap="viridis", origin="lower")
    plt.colorbar(label="Distance")

    # 2) Separate nodes with valid distance vs. nodes with NaN
    valid_x, valid_y = [], []
    invalid_x, invalid_y = [], []

    for y, x in node_indices:
        dist_val = distance_data[y, x]
        if np.isnan(dist_val):
            invalid_x.append(x)
            invalid_y.append(y)
        else:
            valid_x.append(x)
            valid_y.append(y)

    # 3) Optionally, mark the valid nodes in one color
    #    and the NaN nodes in another color
    #    If you only want to highlight the NaNs, you can skip the valid part
    if len(valid_x) > 0:
        plt.scatter(valid_x, valid_y, s=15, c="lime", label="Valid")

    if len(invalid_x) > 0:
        plt.scatter(invalid_x, invalid_y, s=15, c="red", label="NaN")

    plt.legend()
    plt.title("Distance Map with NaN Node Locations")
    plt.xlabel("X (column)")
    plt.ylabel("Y (row)")
    plt.gca().invert_yaxis()  # In some raster data, row 0 is at the top
    plt.tight_layout()

    # 4) Save the figure
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Distance map plot saved to {out_file}")


def plot_nse_with_area(
    basin_name,
    data_dir="/work/LAS/jannesar-lab/hydro/HydrologyGNN/ahakimi/HydroGNN/data/discharge/data_time_series",
    out_file=""
):
    """
    Scatter-plot hard-coded NSE values against catchment AREA (km²)
    with nicer axes and less overlap in the labels.
    """
    if basin_name == "cedar_river":
    # 1. Station list + hard-coded NSEs
        hard_coded_nse = {
            605: 0.841,
            601: 0.802,
            549: 0.720,
            602: 0.904,
            606: 0.835,
            603: 0.899,
            604: 0.952,
            607: 0.880,
            608: 0.941,
            609: 0.936,
            551: 0.820,
            552: 0.788,
            610: 0.976,
            611: 0.973,
            612: 0.964,
            1688: 0.965,
            553: 0.061,
            613: 0.977
        }
        out_file = "images/nse_vs_area_cedar_river.png"
    elif basin_name == "des_moines":
        hard_coded_nse = {
            624: 0.967, 625: 0.950, 627: 0.902, 562: 0.788, 628: 0.905,
            629: 0.843, 564: 0.851, 630: 0.894, 634: 0.917, 565: 0.697,
            569: 0.188, 566: 0.679, 631: 0.761, 563: 0.972, 568: 0.183,
            632: 0.973, 570: 0.247, 635: 0.741, 637: 0.890, 638: 0.898,
            639: 0.953, 636: 0.923, 571: 0.982, 640: 0.767, 641: 0.629,
            642: 0.524, 573: 0.926, 574: 0.232, 643: 0.909, 572: 0.370,
            644: 0.583, 645: 0.956, 646: 0.959
        }
        out_file="images/nse_vs_area_des_moines.png"
    # if len(hard_coded_nse) != len(station_ids):
    #     raise ValueError("NSE list length does not match number of stations")
    # commented for Des Moines
    # nse_dict = {int(sid): nse for sid, nse in zip(station_ids, hard_coded_nse)}

    # 2. Read catchment area for each station
    areas, nses, labels = [], [], []
    for sid in hard_coded_nse:
        csv_path = os.path.join(data_dir, f"{sid}_data.csv")
        if not os.path.exists(csv_path):
            print(f"[WARN] area file missing for station {sid}; skipping.")
            continue
        with open(csv_path, newline="") as fh:
            first_row = next(csv.DictReader(fh))
            area = float(first_row["area"])  # km²
            print(f"station: {sid} --> area: {area}")
        areas.append(area)
        nses.append(hard_coded_nse[int(sid)])
        labels.append(str(sid))

    if not areas:
        print("No station had both area & NSE - nothing to plot.")
        return

    # 3. Plot
    fig, ax = plt.subplots(figsize=(8.5, 4))

    # choose a few marker styles to avoid complete overlap - use same as plot_graph
    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "*"]
    # use same colorful scheme as plot_graph
    cmap_cols = plt.cm.tab20(np.linspace(0, 1, len(areas)))

    for i, (a, n, lab) in enumerate(zip(areas, nses, labels)):
        m = marker_cycle[i % len(marker_cycle)]
        colour = cmap_cols[i]
        ax.scatter(
            a,
            n,
            s=60,
            marker=m,
            facecolors=colour,
            edgecolors="black",
            linewidth=1.2,
            zorder=3,
        )
        # small offset to keep text clear
        ax.annotate(
            lab,
            (a, n),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=7,
            ha="left",
            va="bottom",
        )

    # nicer axes
    ax.set_xlabel("Catchment area (km²)", fontsize=13)
    ax.set_ylabel("NSE", fontsize=13)
    ax.set_title("Target node NSE vs. drainage area", fontsize=16)

    # Y-axis ticks every 0.1 from 0 to 1
    ax.set_ylim(0, 1.03)
    ax.set_yticks(np.arange(0.0, 1.05, 0.1))
    ax.yaxis.set_tick_params(labelsize=9)

    # X-axis: use ≤10 nicely spaced ticks (no clutter)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, prune=None))
    ax.xaxis.set_tick_params(labelsize=9)

    ax.grid(True, ls="--", lw=0.5, alpha=0.4, zorder=0)

    # legend
    legend_handles, legend_labels = [], []
    # we need the same marker order and colors we used above
    for i, (sid, nse) in enumerate(zip(labels, nses)):
        mk = marker_cycle[i % len(marker_cycle)]
        colour = cmap_cols[i]
        h = plt.Line2D(
            [0],
            [0],
            marker=mk,
            markersize=6,
            markerfacecolor=colour,
            markeredgecolor="black",
            markeredgewidth=1.2,
            linestyle="none",
        )
        legend_handles.append(h)
        legend_labels.append(f"{sid} | {nse:.2f}")

    # place a one-column legend INSIDE the axes, tight to the bottom-right
    ax.legend(
        legend_handles,
        legend_labels,
        loc="lower right",  # anchor corner
        bbox_to_anchor=(0.98, 0.02),  # small inset from edges
        fontsize=8,
        frameon=True,
        framealpha=0.9,
        edgecolor="black",
        title="ID | NSE",
        title_fontsize=8,
        ncol=2,  # column layout
        columnspacing=0.8,
        handletextpad=0.4,
        borderpad=0.4,
    )

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)

    for s in ("left", "right", "top", "bottom"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(1.5)
        ax.spines[s].set_color("black")

    fig.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"[INFO] plot saved → {out_file}")


def plot_graph(
    graph,
    station_ids,
    out_file=f"images/{basin_name}_full_graph.png",
    # size / style tweaks
    figsize=(11, 11),
    node_size=18,  # background nodes
    gauge_size=180,  # coloured gauge nodes
    flow_lw=1.2,  # flow-edge line-width
    catch_lw=2.0,  # catch-edge line-width
    id_fontsize=12,  # number printed on the map
    legend_fs=13,  # legend font-size
    legend_title_fontsize=11,
    title_fs=16,  # title font-size
    flow_colour="#777777",
    catch_colour="#000000",
    flow_alpha=0.7,
    catch_alpha=0.9,
):
    """
    Full basin graph, larger for print.
    """
    hard_coded_nse = [
        0.841,
        0.802,
        0.720,
        0.904,
        0.835,
        0.899,
        0.952,
        0.880,
        0.941,
        0.936,
        0.820,
        0.788,
        0.976,
        0.973,
        0.964,
        0.965,
        0.061,
        0.977,
    ]
    if len(hard_coded_nse) != len(station_ids):
        raise ValueError("#NSE ≠ #stations")
    nse_map = {int(s): n for s, n in zip(station_ids, hard_coded_nse)}

    # coordinates
    xs = graph.ndata["grid_x"].cpu().numpy()
    ys = graph.ndata["grid_y"].cpu().numpy()

    tgt_mask = (graph.ndata["labels"] != -1).any(dim=1)
    tgt_idx = np.flatnonzero(tgt_mask.cpu().numpy())
    tgt2sid = {i: int(s) for i, s in zip(tgt_idx, station_ids)}

    flow_src, flow_dst = [e.cpu().numpy() for e in graph.edges(etype="flow")]
    catch_src, catch_dst = [e.cpu().numpy() for e in graph.edges(etype="catchment")]

    # figure
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal")

    # background nodes
    ax.scatter(xs, ys, s=node_size, c="#bfbfbf", alpha=0.6, zorder=1)

    # flow edges
    for s, t in zip(flow_src, flow_dst):
        ax.plot(
            [xs[s], xs[t]],
            [ys[s], ys[t]],
            lw=flow_lw,
            color=flow_colour,
            alpha=flow_alpha,
            zorder=2,
        )

    # catchment edges
    for s, t in zip(catch_src, catch_dst):
        ax.plot(
            [xs[s], xs[t]],
            [ys[s], ys[t]],
            lw=catch_lw,
            color=catch_colour,
            alpha=catch_alpha,
            zorder=3,
        )

    # arrows between gauges
    for s, t in zip(catch_src, catch_dst):
        if s in tgt2sid and t in tgt2sid:
            ax.annotate(
                "",
                xy=(xs[t], ys[t]),
                xytext=(xs[s], ys[s]),
                arrowprops=dict(
                    arrowstyle="->", color=catch_colour, lw=catch_lw * 0.85, alpha=0.95
                ),
                zorder=4,
            )

    # gauge nodes + labels
    cmap_cols = plt.cm.tab20(np.linspace(0, 1, len(tgt_idx)))
    marker_cycle = itertools.cycle(["o", "s", "^", "D", "v", "P", "X", "*"])
    legend_handles, legend_labels = [], []

    for k, i in enumerate(tgt_idx):
        sid = tgt2sid[i]
        nse = nse_map[sid]
        mark = next(marker_cycle)
        colour = cmap_cols[k]

        pt = ax.scatter(
            xs[i],
            ys[i],
            s=gauge_size,
            marker=mark,
            facecolors=colour,
            edgecolors="black",
            linewidth=1.2,
            zorder=6,
        )

        ax.annotate(
            str(sid),
            (xs[i], ys[i]),
            xytext=(5, -3),
            textcoords="offset points",
            fontsize=id_fontsize,
            zorder=7,
        )

        legend_handles.append(pt)
        legend_labels.append(f"{sid}   |   NSE {nse:.2f}")

    # frame
    pad = 2
    xmin, xmax = xs.min() - pad, xs.max() + pad
    ymin, ymax = ys.min() - pad, ys.max() + pad
    ax.add_patch(
        Rectangle(
            (xmin, ymin),
            xmax - xmin,
            ymax - ymin,
            fill=False,
            lw=1.5,
            ec="black",
            zorder=5,
        )
    )

    ax.invert_yaxis()
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)
    ax.set_xticks([])
    ax.set_yticks([])

    title_txt = (
        "Full Cedar River basin graph - " "flow (grey) & catchment (black) edges"
        if basin_name == "cedar-river-basin"
        else "Full Des Moines River basin graph - "
        "flow (grey) & catchment (black) edges"
    )
    ax.set_title(title_txt, fontsize=title_fs, pad=12)

    ax.legend(
        legend_handles,
        legend_labels,
        loc="upper right",
        fontsize=legend_fs,
        frameon=True,
        framealpha=0.9,
        edgecolor="k",
        title="Gauge ID   |   NSE",
        title_fontsize=legend_title_fontsize
    )
    
    fig.tight_layout()
    # make the axes fill the whole canvas
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # save without any extra border
    fig.savefig(
        out_file,
        dpi=300,
        bbox_inches="tight",  # crop to the tightest bounding-box
        pad_inches=0,
    )  # …with zero padding

    plt.close(fig)
    print(f"[INFO] graph visualisation saved → {out_file}")


if __name__ == "__main__":
    graph_file = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/ahakimi/HydroGNN/data/cedar-river-basin/graph-with-catchment-relationship/cedar-river-basin_graph_2012_2018_months_5-9_catchment_edges_coordinates.dgl"
    # graph_file = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/ahakimi/HydroGNN/data/cedar-river-basin/graph-with-catchment-relationship/cedar-river-basin_graph_2012_2018_months_5-9_catchment_edges_coordinates.dgl"
    # graph, station_ids = load_graph(graph_file)
    # load_coordinates(graph)
    # print(graph.ndata.keys()) # outputs dict_keys(['grid_y', 'grid_x', 'ifc_ID', 'labels', 'features'])
    plot_nse_with_area(basin_name="cedar_river")
    # plot_graph(graph, station_ids)
