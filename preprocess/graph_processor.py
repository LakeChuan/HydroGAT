import xarray as xr
import numpy as np
import os
import re
import dgl
import torch
import pandas as pd
import ast
from PIL import Image
from mask import MaskProcessor
import plot as debug_plot
from pathlib import Path

# from discharge_processor import DrainageDataProcessor  # deprecated
import rioxarray
import math
import matplotlib.pyplot as plt
import argparse
import networkx as nx
import utils
from discharge.pipeline import DischargePipeline, PathConfig

"""
GraphProcessor class to handle the processing of graph data for the graph neural network model.
"""


class GraphProcessor:
    def __init__(
        self,
        basin_name,
        precip_raw_dir,
        flow_dir_file,
        target_node_file,
        discharge_dir,
        discharge_raw_dir,
        distance_file,
        dem_file,
        catchment_relationship_file,
        output_dir,
        months,
        years,
        debug,
        clip,
        flip,
        add_catchment_relationship,
        use_distance=False,
        connect_to_main_component=False,
        node_coordinates=False,
        update_output=True,
    ):
        """
        Initializes the GraphProcessor.

        Parameters:
        - basin_name (str): Name of the basin.
        - precip_raw_dir (str): Directory containing raw precipitation .nc files.
        - flow_dir_file (str): Flow direction data file path.
        - target_node_file (str): Target node file path.
        - discharge_dir (str): Directory containing discharge CSV files.
        - discharge_raw_dir (str): Directory containing raw discharge .csv files.
        - distance_file (str): Distance file path.
        - months (list): List of months to process.
        - years (list): List of years to process.
        - debug (bool): Debug flag.
        - clip (bool): Clip precipitation data using flow direction mask.
        - update_output (bool): If True it will create the output files, if False it will only run the code without saving and modifying them.
        """
        self.basin_name = basin_name
        self.precip_raw_dir = precip_raw_dir
        self.flow_dir_file = flow_dir_file
        self.target_node_file = target_node_file
        self.discharge_dir = discharge_dir
        self.discharge_raw_dir = discharge_raw_dir
        self.distance_file = distance_file
        self.dem_file = dem_file
        self.catchment_file = catchment_relationship_file
        self.output_dir = output_dir
        self.months = months
        self.years = years
        self.debug = debug
        self.clip = clip
        self.flip = flip
        self.add_catchment_relationship = add_catchment_relationship
        self.use_distance = use_distance
        self.connect_to_main_component = connect_to_main_component
        self.node_coordinates = node_coordinates
        self.update_output = update_output
        if self.update_output and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        if self.update_output:
            os.makedirs("images", exist_ok=True)

    @staticmethod
    def flip_data(data):
        """Flip the data along the vertical axis."""
        return np.flipud(data)

    @staticmethod
    def filter_precipitation_time(ds, start_time, end_time, selected_months):
        """Filters the precipitation dataset based on the time range from discharge."""
        print(
            "Time range in raw precipitation data:",
            ds.time.min().values,
            ds.time.max().values,
        )
        ds = ds.sortby("time")
        # Filter by time range first
        ds_filtered = ds.sel(time=slice(start_time, end_time))

        # Convert 'time' to month and filter based on selected months
        ds_filtered = ds_filtered.sel(
            time=ds_filtered["time"].dt.month.isin(selected_months)
        )

        return ds_filtered

    def load_or_create_merged_precipitation(self, start_year, end_year):
        """Loads or creates merged precipitation data based on the required time range."""
        merged_file_name = f"{self.basin_name}_precip_merged_{start_year}_{end_year}.nc"
        merged_file_path = os.path.join(f"{self.output_dir}", merged_file_name)

        if os.path.exists(merged_file_path):
            print(f"Loading merged precipitation from {merged_file_path}")
            return xr.open_dataset(merged_file_path).load()

        print(f"Merged file not found. Merging raw files from {self.precip_raw_dir}")
        selected_files = []
        for fname in os.listdir(self.precip_raw_dir):
            if fname.endswith(".nc"):
                match = re.search(r"(\d{6})\.nc", fname)
                if match:
                    # print(f"Matching file: {fname}")
                    file_date = match.group(1)  # e.g., '201509'
                    file_year = int(file_date[:4])
                    # If you want to filter by start and end year:
                    if int(start_year) <= file_year <= int(end_year):
                        # print(f"Selected file: {fname}")
                        selected_files.append(os.path.join(self.precip_raw_dir, fname))

        if not selected_files:
            raise ValueError(f"No matching files found for merging.")

        # Sort files by date extracted from filename
        selected_files.sort(
            key=lambda f: int(re.search(r"(\d{6})\.nc", os.path.basename(f)).group(1))
        )

        # **DEBUG: print each file’s actual time-range before we merge**
        print(f"\nWill merge {len(selected_files)} files:")
        for fp in selected_files:
            with xr.open_dataset(fp) as tmp:
                t0 = tmp.time.min().values
                t1 = tmp.time.max().values
                ntime = tmp.dims.get("time", len(tmp.time))
            print(f"  • {os.path.basename(fp)} → {t0}  through  {t1}  (n={ntime})")

        # Concatenate along the time dimension explicitly.
        ds = xr.open_mfdataset(
            selected_files, combine="nested", concat_dim="time", chunks=None
        ).load()
        # print start and end time in the merged dataset
        print(
            "Time range in merged precipitation data:",
            ds.time.min().values,
            ds.time.max().values,
        )
        if self.update_output:
            ds.to_netcdf(merged_file_path)
            print(f"Merged precipitation data saved to {merged_file_path}")

        return ds

    def extract_valid_nodes(self, masked_prec):
        """Extracts valid nodes and their features from masked precipitation data."""
        non_nan_count = np.count_nonzero(~np.isnan(masked_prec.values[0]))
        print(f"Number of non-NaN values: {non_nan_count}")

        node_features, node_indices = [], []
        for y, x in np.argwhere(~np.isnan(masked_prec.values[0])):
            time_series = masked_prec[:, y, x].values
            if not np.all(np.isnan(time_series)):
                node_features.append(time_series)
                node_indices.append((y, x))

        return np.array(node_features), np.array(node_indices)

    def validate_indices_against_nc(self, flow_dir_data, node_indices):
        """Validates precipitation indices against flow direction data."""
        flow_valid_indices = np.argwhere(~np.isnan(flow_dir_data) & (flow_dir_data > 0))
        flow_valid_set = {tuple(idx) for idx in flow_valid_indices}
        precip_set = {tuple(idx) for idx in node_indices}

        matching_indices = precip_set & flow_valid_set
        missing_in_flow_dir = precip_set - flow_valid_set

        print(
            f"Matching indices: {len(matching_indices)}, Missing: {len(missing_in_flow_dir)}"
        )

    def generate_edges_nc(self, flow_dir_data, node_indices):
        """Generates edges based on flow direction data.

        This version is updated for TIFF file data read via rioxarray.
        It converts the input to a NumPy array if necessary.
        """
        direction_map = {
            1: (0, 1),
            2: (1, 1),
            4: (1, 0),
            8: (1, -1),
            16: (0, -1),
            32: (-1, -1),
            64: (-1, 0),
            128: (-1, 1),
        }

        # save flow_dir_data to a .txt file for debugging
        # if self.update_output:
        # np.savetxt("flowdir_data.txt", flow_dir_data, fmt="%.1f")

        # If flow_dir_data is an xarray DataArray, get its NumPy array
        if hasattr(flow_dir_data, "values"):
            flow_arr = flow_dir_data.values
        else:
            flow_arr = flow_dir_data

        edges = []
        rows, cols = flow_arr.shape

        for i in range(rows):
            for j in range(cols):
                flow_value = flow_arr[i, j]
                if np.isnan(flow_value) or flow_value == 0:
                    continue
                # If flow_value is float but represents an integer code, you can convert it:
                flow_value = int(flow_value)
                if flow_value in direction_map:
                    di, dj = direction_map[flow_value]
                    ni, nj = i + di, j + dj
                    if 0 <= ni < rows and 0 <= nj < cols:
                        edges.append(((i, j), (ni, nj)))

        # Create a mapping from valid node indices (as tuples) to their position
        valid_node_map = {tuple(idx): i for i, idx in enumerate(node_indices)}
        filtered_edges = [
            (valid_node_map[src], valid_node_map[dst])
            for (src, dst) in edges
            if src in valid_node_map and dst in valid_node_map
        ]

        if filtered_edges:
            rows, cols = zip(*filtered_edges)
            return list(rows), list(cols)
        else:
            return [], []

    def connect_disconnected_nodes(
        self, node_indices, disconnected_nodes, connected_nodes, adj_row, adj_col
    ):
        """
        Connect each disconnected node to its nearest neighbor among the connected nodes.

        Parameters:
        -----------
        node_indices : list or array
            node_indices[i] = (y, x) for node i.
        disconnected_nodes : set of int
            Indices of nodes that are currently disconnected.
        connected_nodes : set of int
            Indices of nodes that are currently in the main connected component(s).
        adj_row : list of int
            Row indices of adjacency edges.
        adj_col : list of int
            Column indices of adjacency edges.

        Returns:
        --------
        None (the adjacency is updated in-place).
        """
        if not connected_nodes:
            print("No connected nodes found; cannot connect disconnected nodes.")
            return

        for dnode in disconnected_nodes:
            dy, dx = node_indices[dnode]
            best_j = None
            best_dist = math.inf

            # Find the nearest connected node
            for cnode in connected_nodes:
                cy, cx = node_indices[cnode]
                dist = (dy - cy) ** 2 + (dx - cx) ** 2  # Euclidean distance^2
                if dist < best_dist:
                    best_dist = dist
                    best_j = cnode

            # Add an edge from the nearest neighbor to the disconnected node.
            # This makes the disconnected node part of the connected set.
            adj_row.append(best_j)
            adj_col.append(dnode)
            # adj_row.append(dnode)
            # adj_col.append(best_j)

            # Now that it's connected, add it to the connected set
            connected_nodes.add(dnode)

        print(
            f"Connected {len(disconnected_nodes)} previously disconnected nodes to their nearest neighbors."
        )
        return adj_row, adj_col, connected_nodes

    def save_dataset(self, node_features, node_indices, adjacency_matrix):
        """Saves the processed dataset."""
        np.save(f"{self.output_dir}/node_features.npy", node_features)
        np.save(f"{self.output_dir}/node_indices.npy", node_indices)
        np.savez(
            f"{self.output_dir}/adjacency_matrix.npz",
            row=np.array(adjacency_matrix[0]),
            col=np.array(adjacency_matrix[1]),
        )
        print("Dataset saved!")

    def verify_matched_indices(self, flow_arr, matches):
        # flow_arr is the NumPy array of flow direction values (shape: rows x cols)
        all_valid = True
        for row in matches:
            x = int(row["grid_x"])
            y = int(
                row["grid_y"]
            )  # assuming grid_y is already in the same convention (row index)
            value = flow_arr[y, x]
            if np.isnan(value) or value <= 0:
                print(f"Invalid flow at ({y}, {x}): {value}")
                all_valid = False
        if all_valid:
            print("All matched indices have valid flow direction values.")
        return all_valid

    def validate_csv_indices_against_valid_nodes(
        self, discharge, node_indices, grid_shape
    ):
        """
        Validate (x, y) coordinates from a CSV file against the valid node indices,
        WITHOUT performing any flipping. The CSV is assumed to have grid_x and grid_y
        that already match the TIFF file's coordinate convention (i.e. (row, col) or (y, x)).

        Parameters:
            discharge : DataFrame
                Contains at least 'grid_x' and 'grid_y' columns.
            node_indices : numpy.ndarray
                Valid grid indices of nodes as tuples in (y, x) order.
            grid_shape : tuple
                The shape of the grid (rows, cols).

        Returns:
            matches : list
                CSV rows where (y, x) coordinates match valid indices.
            missing : list
                CSV rows where (y, x) coordinates do not match valid indices.
        """
        # No flipping is needed. Use the original CSV grid_y values.
        discharge["grid_y"] = discharge["grid_y"]  # just a pass-through

        # if self.debug:
        #     # Plot the original coordinates for debugging.
        #     grid_shape_int = tuple(int(dim) for dim in grid_shape)
        #     debug_plot.plot_coordinates_debugging(
        #         self.basin_name,
        #         discharge[['grid_x', 'grid_y']],
        #         discharge[['grid_x', 'grid_y_original']],
        #         grid_shape_int
        #     )

        # Convert node_indices (which should be (y, x)) to a set for fast lookup.
        valid_indices_set = set(map(tuple, node_indices))

        matches = []
        missing = []
        # Iterate over CSV rows.
        for _, row in discharge.iterrows():
            x = int(row["grid_x"])
            y = int(row["grid_y"])  # use the original value
            if (y, x) in valid_indices_set:
                matches.append(row)
            else:
                missing.append(row)
        return matches, missing

    def validate(
        self,
        flow_dir_data,
        masked_prec,
        node_features,
        adj_row,
        adj_col,
        node_indices,
        discharge,
    ):
        """Debug function for validating nodes against flow direction data and CSV discharge data."""
        print("Validating indices against flow direction data...")
        self.validate_indices_against_nc(flow_dir_data, node_indices)

        print("Validating discharge data...")
        grid_shape = masked_prec.values.shape[
            1:
        ]  # expected to be (lat, lon) or (rows, cols)
        matches, missing = self.validate_csv_indices_against_valid_nodes(
            discharge, node_indices, grid_shape
        )

        print(f"Matches: {len(matches)}, Missing Nodes: {len(missing)}")
        self.verify_matched_indices(flow_dir_data, matches)

        unique_nodes_in_adj = set(adj_row).union(set(adj_col))
        print(f"Unique nodes in adjacency matrix: {len(unique_nodes_in_adj)}")

        if len(unique_nodes_in_adj) != node_features.shape[0]:
            print(
                f"WARNING: Number of unique nodes in adjacency matrix does not match node features!, #nodes not in adj: {len(set(range(node_features.shape[0])) - unique_nodes_in_adj)}"
            )
        else:
            print("Node features and adjacency matrix are aligned.")

        disconnected_nodes = set(range(node_features.shape[0])) - unique_nodes_in_adj
        disconnected_node_coords = [node_indices[i] for i in disconnected_nodes]
        print(f"Number of disconnected nodes: {len(disconnected_nodes)}")

        if self.debug and self.update_output:
            print("Plotting maps with matched target nodes...")
            debug_plot.plot_with_matched_indices_debug(
                flow_dir_data,
                masked_prec,
                matches,
                1,
                grid_shape,
                f"{self.basin_name}_data_map_debug.png",
                disconnected_node_coords,
            )

        return matches

    def create_dgl_graph(
        self, node_features, node_indices, adj_row, adj_col, matches, num_nodes
    ):
        """
        Creates a DGL graph after removing disconnected nodes.
        It filters node_features and node_indices to only include nodes that appear in the edge list,
        then updates the edge indices to a contiguous new indexing.
        """
        # Identify connected nodes as those appearing in either adj_row or adj_col.
        connected_nodes = sorted(set(adj_row).union(set(adj_col)))
        print(
            f"Removing disconnected nodes: Keeping {len(connected_nodes)} out of {num_nodes}"
        )

        # Build a mapping from old index to new index.
        mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(connected_nodes)}

        # Filter node_features and node_indices for connected nodes.
        filtered_node_features = node_features[connected_nodes]

        # if there are negative features, set them to 0 (The precipitation data should not have negative values)
        filtered_node_features[filtered_node_features < 0] = 0
        filtered_node_indices = node_indices[connected_nodes]
        new_num_nodes = filtered_node_features.shape[0]

        # Update edge indices using the mapping.
        new_adj_row = [
            mapping[u]
            for u, v in zip(adj_row, adj_col)
            if u in mapping and v in mapping
        ]
        new_adj_col = [
            mapping[v]
            for u, v in zip(adj_row, adj_col)
            if u in mapping and v in mapping
        ]

        # Create the DGL graph with the updated edge list.
        graph = dgl.graph((new_adj_row, new_adj_col), num_nodes=new_num_nodes)
        graph.ndata["features"] = torch.tensor(
            filtered_node_features, dtype=torch.float32
        )
        if matches:
            # Create a labels tensor based on the matches.
            max_label_length = max(
                len(self.parse_discharge(match["discharge"])) for match in matches
            )
        else:
            max_label_length = 1  # ** safegaurd
        labels = torch.full(
            (new_num_nodes, max_label_length), -1.0, dtype=torch.float32
        )

        # Update labels for nodes present in matches.
        for match in matches:
            # Extract grid_x and grid_y from the match.
            if isinstance(match["discharge"], str):
                grid_x, grid_y = match["grid_x"], match["grid_y"]
                discharge_val = self.parse_discharge(match["discharge"])
            else:
                grid_x, grid_y = match["grid_x"], match["grid_y"]
                discharge_val = self.parse_discharge(match["discharge"])
            # Find the original node index corresponding to (grid_y, grid_x)
            old_ids = np.where(
                (node_indices[:, 0] == grid_y) & (node_indices[:, 1] == grid_x)
            )[0]
            if len(old_ids) > 0:
                old_node_idx = old_ids[0]
                # Only update if this node is in our connected (filtered) set.
                if old_node_idx in mapping:
                    new_node_idx = mapping[old_node_idx]
                    labels[new_node_idx, : len(discharge_val)] = torch.tensor(
                        discharge_val, dtype=torch.float32
                    )
                    print(
                        f"Target node ifc_ID {match['ifc_ID']} with original index {old_node_idx} is assigned graph node id {new_node_idx}"
                    )

        graph.ndata["labels"] = labels

        # Add ifc_ID to node data for debugging
        ifc_ids = torch.full((new_num_nodes,), -1, dtype=torch.long)
        for match in matches:
            grid_x, grid_y = match["grid_x"], match["grid_y"]
            old_ids = np.where(
                (node_indices[:, 0] == grid_y) & (node_indices[:, 1] == grid_x)
            )[0]
            if len(old_ids) > 0:
                old_node_idx = old_ids[0]
                if old_node_idx in mapping:
                    new_node_idx = mapping[old_node_idx]
                    ifc_ids[new_node_idx] = int(match["ifc_ID"])
                    print(f"Node {new_node_idx} assigned ifc_ID {match['ifc_ID']}")
        graph.ndata["ifc_ID"] = ifc_ids
        if self.node_coordinates:
            print(
                f"node_coordinates flag is: {self.node_coordinates}, so add grid_x and grid_y to graph."
            )
            graph.ndata["grid_x"] = torch.as_tensor(
                filtered_node_indices[:, 1], dtype=torch.int16
            )
            graph.ndata["grid_y"] = torch.as_tensor(
                filtered_node_indices[:, 0], dtype=torch.int16
            )
        return graph, filtered_node_indices, mapping

    def add_edge_weights_using_similarity(
        self, graph, node_indices, distance_data, dem_data, alpha=0.5, epsilon=0.01
    ):
        """
        Computes edge weights using hydrological similarity:
        - Distance to river (smaller distance = more similarity)
        - Slope (higher slope = more weight)
        - Edge type classification (WW, WL, LW, LL)

        Parameters:
        - graph (dgl.DGLGraph): The input graph.
        - node_indices (numpy.ndarray): Grid indices (row, col) of valid nodes.
        - distance_data (numpy.ndarray): Distance array to the nearest river.
        - dem_data (numpy.ndarray): DEM slope data array.
        - alpha (float): Scaling factor for slope influence.
        - epsilon (float): Small value to avoid division by zero.

        Returns:
        - graph (dgl.DGLGraph): Graph with edge weights.
        """
        print("Computing edge weights using hydrological similarity...")

        # Extract only connected nodes**
        num_nodes = graph.num_nodes()
        unique_edge_nodes = set(graph.edges()[0].tolist() + graph.edges()[1].tolist())

        # Map node indices properly using adjacency list**
        node_idx_map = {i: tuple(node_indices[i]) for i in unique_edge_nodes}

        # Extract valid (row, col) coordinates for connected nodes**
        valid_node_coords = np.array([node_idx_map[i] for i in unique_edge_nodes])

        print(f"Number of valid nodes: {len(valid_node_coords)}")

        # Extract distance & DEM for only connected nodes**
        node_distances = np.array(
            [distance_data[row, col] for row, col in valid_node_coords],
            dtype=np.float32,
        )
        node_slopes = np.array(
            [dem_data[row, col] for row, col in valid_node_coords], dtype=np.float32
        )

        # how many 0s are there in distance_data?
        print(f"Number of 0s in distance data: {np.sum(distance_data == 0)}")
        # what is the lowest value in distance_data that is not nan?
        print(f"Lowest value in distance data: {np.nanmin(distance_data)}")
        # if self.update_output:
        # debug_plot.plot_distance_map_with_nans(distance_data, valid_node_coords, out_file="distance_map_connected_nodes.png")
        # debug_plot.plot_distance_map_with_nans(dem_data, valid_node_coords, out_file="dem_map_connected_nodes.png")
        # Get source and destination nodes from adjacency**
        src, dst = graph.edges()

        # Extract distances for edges**
        src_dist = torch.tensor(node_distances[src.numpy()], dtype=torch.float32)
        dst_dist = torch.tensor(node_distances[dst.numpy()], dtype=torch.float32)
        edge_slope = torch.tensor(
            (node_slopes[src.numpy()] + node_slopes[dst.numpy()]) / 2,
            dtype=torch.float32,
        )

        # Compute similarity score (inverse of distance)**
        similarity = 1.0 / ((src_dist + dst_dist) / 2 + epsilon)

        # Assign base weights based on edge types**
        base_weights = torch.zeros_like(src_dist)
        water_threshold = 2000  # Xiaoqiong's suggestion

        src_water = src_dist <= water_threshold
        dst_water = dst_dist <= water_threshold

        base_weights[src_water & dst_water] = 1.0  # Water-Water
        base_weights[src_water & ~dst_water] = 0.7  # Water-Land
        base_weights[~src_water & dst_water] = 0.8  # Land-Water
        base_weights[~src_water & ~dst_water] = 0.3  # Land-Land

        # Compute final edge weight**
        edge_weights = base_weights * similarity * (1 + alpha * edge_slope)

        # Print Debugging Information**
        print("Unique values in distance data:", np.unique(distance_data))
        print("Number of water nodes (distance = 0):", np.sum(distance_data == 0))
        print(
            "Number of land nodes (distance > 0):",
            np.sum((distance_data > 0) & (~np.isnan(distance_data))),
        )

        print("WW:", (base_weights == 1.0).sum().item())
        print("WL:", (base_weights == 0.7).sum().item())
        print("LW:", (base_weights == 0.8).sum().item())
        print("LL:", (base_weights == 0.3).sum().item())

        print(
            f"Edge weights added. Min: {edge_weights.min().item()}, Max: {edge_weights.max().item()}, Mean: {edge_weights.mean().item()}"
        )

        # Assign weights to graph**
        graph.edata["weights"] = edge_weights

        return graph

    def add_edge_weights_using_distance(
        self, graph, node_indices, distance_data, epsilon=1e-3
    ):
        """
        Computes edge weights purely from nodal distance:
        w_ij = 1 / ( mean(distance[u], distance[v]) + ε )

        Parameters:
        - graph (dgl.DGLGraph): The input graph.
        - node_indices (np.ndarray): Array mapping node idx → (row, col).
        - distance_data (np.ndarray): 2D array of distance-to-river at each grid cell.
        - epsilon (float): Small constant to avoid div-by-zero.

        Returns:
        - graph (dgl.DGLGraph): Same graph with graph.edata['weights'] set.
        """
        # 1) Identify only the nodes that appear in any edge
        src, dst = graph.edges()
        unique_nodes = np.unique(np.concatenate([src.numpy(), dst.numpy()]))

        # 2) Build a lookup from node idx → its distance value
        coords = {i: tuple(node_indices[i]) for i in unique_nodes}
        node_dist = {i: float(distance_data[r, c]) for i, (r, c) in coords.items()}

        # 3) Fetch per-edge distances
        src_vals = torch.tensor(
            [node_dist[i] for i in src.numpy()], dtype=torch.float32
        )
        dst_vals = torch.tensor(
            [node_dist[i] for i in dst.numpy()], dtype=torch.float32
        )

        # 4) Compute mean distance and inverse-distance weight
        mean_dist = (src_vals + dst_vals) * 0.5
        edge_w_raw = 1.0 / (mean_dist + epsilon)

        # Print range of edge weights
        print(
            f"Edge weights computed. Min: {edge_w_raw.min().item()}, Max: {edge_w_raw.max().item()}, Mean: {edge_w_raw.mean().item()}"
        )

        # Normalize weights to [epsilon, 1] and print stats
        edge_w_unit = edge_w_raw / (edge_w_raw.max() + 1e-12)
        edge_w = edge_w_unit * (1 - epsilon) + epsilon
        print(
            f"Normalized edge weights. Min: {edge_w.min().item()}, Max: {edge_w.max().item()}, Mean: {edge_w.mean().item()}"
        )

        # how many has 0 weights?
        print(f"Number of edges with 0 weight: {torch.sum(edge_w == 0).item()}")

        # 5) Assign and return
        graph.edata["weights"] = edge_w
        return graph

    @staticmethod
    def open_nc_and_mask(nc_file, var_name, update_output):
        ds = xr.open_dataset(nc_file)
        data = ds[var_name].values
        if update_output:
            np.savetxt(f"{var_name}_data.txt", data, fmt="%.1f")
        return data

    @staticmethod
    def parse_discharge(discharge_value):
        if isinstance(discharge_value, str):
            return ast.literal_eval(discharge_value)
        else:
            return discharge_value

    # Adds catchments edges to the graph as a second type of edge.
    def add_catchment_relationship_edges(self, graph, node_indices, matches):
        """
        Add edges between target nodes based on catchment relationships.

        Parameters:
        - graph: DGL graph
        - node_indices: numpy array of node indices (y, x) coordinates
        - matches: List of dictionaries containing matched target nodes

        Returns:
        - graph: Updated DGL graph with catchment relationship edges
        """
        if not os.path.exists(self.catchment_file):
            print(f"Catchment relationship file not found: {self.catchment_file}")
            return graph

        # TODO: Uncomment the following lines to add travel_time to edges
        # travel_time_map = {
        #     str(m["ifc_ID"]): float(m["travel_time"])
        #     for m in matches
        # }
        print("Adding catchment relationship edges...")

        # Read catchment relationships
        relationships = pd.read_csv(self.catchment_file)
        print(f"Loaded {len(relationships)} catchment relationships")

        # Create a mapping from station_id to node_id in the graph
        station_to_node = {}
        node_to_station = {}  # Reverse mapping for debugging

        for match in matches:
            station_id = str(match["ifc_ID"])
            grid_y, grid_x = match["grid_y"], match["grid_x"]
            node_id = np.where(
                (node_indices[:, 0] == grid_y) & (node_indices[:, 1] == grid_x)
            )[0]
            if len(node_id) > 0:
                station_to_node[station_id] = node_id[0]
                node_to_station[node_id[0]] = station_id

        # Print station to node mapping for debugging
        print("\nStation ID to Node Index mapping:")
        for station_id, node_idx in sorted(
            station_to_node.items(), key=lambda x: int(x[0]) if x[0].isdigit() else x[0]
        ):
            print(f"Station ID: {station_id} → Node Index: {node_idx}")

        # Add edges from upstram nodes to downstream nodes
        new_edges_src = []
        new_edges_dst = []
        # new_edge_tt  = []   # <— collect travel_time here
        for _, row in relationships.iterrows():
            downstream_id = str(row["station_id"])
            upstream_id = str(row["upstream_id"])

            if upstream_id in station_to_node and downstream_id in station_to_node:
                # Create edge from upstram to downstram (direction of water flow)
                src = station_to_node[upstream_id]
                dst = station_to_node[downstream_id]
                new_edges_src.append(src)
                new_edges_dst.append(dst)
                # new_edge_tt.append(travel_time_map[upstream_id])

        for i, (src, dst) in enumerate(zip(new_edges_src, new_edges_dst)):
            src_station = node_to_station.get(src, "Unknown")
            dst_station = node_to_station.get(dst, "Unknown")
            print(f"Edge {i}: {src} ({src_station}) → {dst} ({dst_station})")

        if new_edges_src:
            # Get the current number of edges
            original_edge_count = graph.number_of_edges()

            # Add new edges to the graph
            graph.add_edges(new_edges_src, new_edges_dst)
            new_edge_count = graph.number_of_edges()
            print(
                f"Added {len(new_edges_src)} catchment relationship edges to the graph"
            )
            total_e = graph.number_of_edges()

            # TODO: Uncomment the following lines to add travel_time to edges
            # build a zero-tensor for all edges, then fill only the new slice
            # tt = torch.zeros(total_e, dtype=torch.float32, device=graph.device)
            # tt[original_edge_count:] = torch.tensor(new_edge_tt, dtype=torch.float32, device=graph.device)

            # graph.edata['travel_time'] = tt
            # print(f"Added travel_time to edges; unique values: {torch.unique(graph.edata['travel_time'])}")

            # Create or update edge types
            if "edge_type" not in graph.edata:
                # Initialize edge types for all edges
                graph.edata["edge_type"] = torch.zeros(new_edge_count, dtype=torch.long)
                # Set type 1 for the newly added edges
                graph.edata["edge_type"][original_edge_count:] = 1
            else:
                # Extend the existing edge_type tensor
                graph.edata["edge_type"] = torch.cat(
                    [
                        graph.edata["edge_type"],
                        torch.ones(
                            new_edge_count - original_edge_count, dtype=torch.long
                        ),
                    ]
                )

            # Print summary of edge types
            type_counts = torch.bincount(graph.edata["edge_type"])
            flow_ct = int(type_counts[0]) if len(type_counts) > 0 else 0
            catch_ct = int(type_counts[1]) if len(type_counts) > 1 else 0
            print(
                f"Edge types: Type 0 (flow): {flow_ct}, Type 1 (catchment): {catch_ct}"
            )
            self.visualize_catchment_edges(
                graph,
                node_indices,
                self.basin_name,
                matches,
                node_to_station,
                self.update_output,
            )

            # Now call visualize_catchment_edges with the node_to_station mapping
            self.visualize_catchment_edges(
                graph,
                node_indices,
                self.basin_name,
                matches,
                node_to_station,
                self.update_output,
            )

        return graph

    # adds edges to the main graph, but does not store edge_type
    # def add_catchment_relationship_edges(self, graph, node_indices, matches):
    #     """
    #     Add catchment-hierarchy edges directly into the main graph
    #     (no separate edge_type stored).
    #     """
    #     if not os.path.exists(self.catchment_file):
    #         print(f"Catchment relationship file not found: {self.catchment_file}")
    #         return graph

    #     print("Adding catchment relationship edges...")
    #     relationships = pd.read_csv(self.catchment_file)
    #     print(f"Loaded {len(relationships)} catchment relationships")

    #     # map station_id -> node idx
    #     station_to_node = {}
    #     for m in matches:
    #         sid = str(m["ifc_ID"])
    #         gy, gx = m["grid_y"], m["grid_x"]
    #         # find its node index
    #         idxs = np.where((node_indices[:,0]==gy)&(node_indices[:,1]==gx))[0]
    #         if len(idxs):
    #             station_to_node[sid] = int(idxs[0])

    #     # collect new edges
    #     catch_src, catch_dst = [], []
    #     for _, r in relationships.iterrows():
    #         up, dn = str(r["upstream_id"]), str(r["station_id"])
    #         if up in station_to_node and dn in station_to_node:
    #             catch_src.append(station_to_node[up])
    #             catch_dst.append(station_to_node[dn])
    #             print(f"→ stitch {up}({station_to_node[up]}) -> {dn}({station_to_node[dn]})")

    #     if catch_src:
    #         graph.add_edges(catch_src, catch_dst)
    #         print(f"Added {len(catch_src)} catchment edges into main graph")

    #     return graph

    @staticmethod
    def visualize_catchment_edges(
        graph,
        node_indices,
        basin_name,
        matches=None,
        node_to_station=None,
        update_output=False,
    ):
        """
        Visualize the catchment (type 1) edges over nodes.

        Parameters:
        - graph: DGL graph
        - node_indices: numpy array of node indices (y, x) coordinates
        - matches: List of dictionaries containing matched target nodes (optional)
        - node_to_station: Dictionary mapping node indices to station IDs (optional)
        - update_output: bool, if True save figure
        """
        print("Visualizing catchment edges...")

        if "edge_type" not in graph.edata:
            msg = "No edge types found in graph."
            print(
                msg
                + (
                    " Skipping visualization."
                    if not update_output
                    else " Cannot visualize catchment edges."
                )
            )
            return

        # Extract catchment edges (type 1)
        edge_types = graph.edata["edge_type"]
        src_nodes, dst_nodes = graph.edges()
        catchment_edges = [
            (src.item(), dst.item())
            for src, dst, etype in zip(src_nodes, dst_nodes, edge_types)
            if etype == 1
        ]

        plt.figure(figsize=(12, 10))
        # Plot all nodes
        x_coords = node_indices[:, 1]  # Use x for x-axis
        y_coords = node_indices[:, 0]  # Use y for y-axis
        plt.scatter(
            x_coords, y_coords, c="lightgray", s=5, alpha=0.3, label="Regular Nodes"
        )

        # Plot target nodes with different shapes and colors
        valid_label_mask = (graph.ndata["labels"] != -1).any(dim=1)
        valid_indices = torch.nonzero(valid_label_mask).squeeze().tolist()
        if not isinstance(valid_indices, list):
            valid_indices = [valid_indices]

        # Define different marker shapes and colors
        markers = [
            "o",
            "s",
            "^",
            "D",
            "v",
            "<",
            ">",
            "p",
            "*",
            "h",
            "H",
            "X",
            "d",
            "P",
            "8",
        ]
        colors = plt.cm.tab20(np.linspace(0, 1, len(valid_indices)))

        # Legend handles
        legend_handles = []

        # Plot each target node with a unique marker and color
        for i, idx in enumerate(valid_indices):
            if idx < len(node_indices):
                x, y = node_indices[idx, 1], node_indices[idx, 0]
                marker = markers[i % len(markers)]
                color = colors[i]

                # Get the station ID
                station_id = node_to_station.get(idx, f"Unknown-{i}")

                # Plot the node
                handle = plt.scatter(
                    x,
                    y,
                    marker=marker,
                    color=color,
                    s=100,
                    edgecolors="black",
                    linewidth=1,
                    alpha=0.8,
                    zorder=10,
                )

                # Add to legend handles
                legend_handles.append((handle, f"ID: {station_id}"))

                # Add label directly on the plot with a transparent background
                plt.annotate(
                    f"{station_id}",
                    (x, y),
                    xytext=(0, 0),  # no offset
                    textcoords="offset points",
                    fontsize=9,
                    bbox=dict(
                        boxstyle="round,pad=0.2",
                        fc="none",  # Set fill color to none for transparency
                        ec="black",  # Keep a thin outline for readability
                        alpha=0.5,  # Reduce alpha of the edge color
                    ),
                    zorder=11,
                )

        # Plot catchment edges with correct orientation
        for src, dst in catchment_edges:
            if src < len(node_indices) and dst < len(node_indices):
                x1, y1 = node_indices[src, 1], node_indices[src, 0]
                x2, y2 = node_indices[dst, 1], node_indices[dst, 0]

                # Get source and destination station IDs for edge label
                src_station = node_to_station.get(src, "Unknown")
                dst_station = node_to_station.get(dst, "Unknown")

                # Draw the arrow
                plt.arrow(
                    x1,
                    y1,
                    x2 - x1,
                    y2 - y1,
                    head_width=0.5,
                    head_length=0.8,
                    fc="red",
                    ec="red",
                    alpha=0.7,
                    length_includes_head=True,
                    zorder=5,
                )

                # Optionally add edge labels at the midpoint of the arrow
                # Uncomment if you want edge labels showing the flow direction (bad idea (not enough space))
                # mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
                # plt.annotate(
                #     f"{src_station}→{dst_station}",
                #     (mid_x, mid_y),
                #     fontsize=7,
                #     bbox=dict(boxstyle="round,pad=0.1", fc="white", alpha=0.7),
                #     zorder=6
                # )

        # Create custom legend
        # First add the regular nodes to legend
        regular_nodes_handle = plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="lightgray",
            markersize=8,
            alpha=0.5,
            label="Regular Nodes",
        )

        # Create custom legend with all target nodes
        handles = [regular_nodes_handle] + [handle for handle, _ in legend_handles]
        labels = ["Regular Nodes"] + [label for _, label in legend_handles]

        # Add the legend outside the plot to avoid overlapping with nodes
        plt.legend(
            handles,
            labels,
            loc="center left",
            bbox_to_anchor=(1, 0.5),
            fontsize=8,
            frameon=True,
            title="Station IDs",
        )

        plt.title("Catchment Relationship Edges with Distinctive Station Nodes")
        plt.xlabel("X Coordinate (Column)")
        plt.ylabel("Y Coordinate (Row)")
        plt.gca().invert_yaxis()  # Invert y-axis to match grid coordinates (origin at top-left)
        plt.grid(True, linestyle="--", alpha=0.7)

        # Adjust layout to make room for the legend
        plt.tight_layout()
        plt.subplots_adjust(right=0.75)  # Make space for legend on the right

        if update_output:
            out_path = f"images/{basin_name}-catchment_edges_with_ids.png"
            plt.savefig(out_path, dpi=300, bbox_inches="tight")
            print(f"Saved visualization to {out_path}")
        plt.close()

    def _plot_connected_components(
        self,
        adj_row,
        adj_col,
        node_indices,
        basin_name,
        target_nodes=None,
        target_ifc_ids=None,
    ):
        """
        Finds all weakly-connected components in the directed flow graph
        (ignoring direction), prints their sizes, and then plots them.
        """
        num_nodes = node_indices.shape[0]

        # 1) build directed NX graph
        G = nx.DiGraph()
        G.add_nodes_from(range(num_nodes))
        G.add_edges_from(zip(adj_row, adj_col))

        # 2) extract weakly-connected components
        wccs = list(nx.weakly_connected_components(G))
        print(f"→ Found {len(wccs)} weakly-connected components")
        sizes = sorted([len(c) for c in wccs], reverse=True)
        print("→ Component sizes:", sizes)
        main_cc = max(wccs, key=len)
        print(
            f"→ Main component has {len(main_cc)} nodes; {num_nodes - len(main_cc)} are outside it"
        )

        # 3) map each node to its component ID
        comp_map = {}
        for cid, comp in enumerate(wccs):
            for n in comp:
                comp_map[n] = cid

        # 4) build positions from your grid coords
        spacing = 20
        pos = {
            i: (node_indices[i, 1] * spacing, node_indices[i, 0] * spacing)
            for i in range(num_nodes)
        }

        # 5) get a colormap
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            cmap = plt.cm.get_cmap("tab20", len(wccs))

        # for plotting, convert to undirected so edges draw simply
        H = G.to_undirected()
        # H = G

        # 6) draw base nodes & edges
        plt.figure(figsize=(8, 8))
        node_colors = [cmap(comp_map[n]) for n in H.nodes()]
        nodes_pc = nx.draw_networkx_nodes(
            H, pos, node_size=20, node_color=node_colors, alpha=0.8
        )
        nodes_pc.set_zorder(1)

        edge_colors = [cmap(comp_map[u]) for u, v in H.edges()]
        # edges_pc = nx.draw_networkx_edges(
        #     H, pos,
        #     edge_color=edge_colors,
        #     width=0.5,
        #     alpha=0.5,
        # arrows=True,
        # arrowstyle='-|>',    # dash-then-head style
        # arrowsize=6,
        # min_source_margin=0.0,
        # min_target_margin=0.0
        # )

        edges_pc = nx.draw_networkx_edges(
            H, pos, edge_color=edge_colors, width=0.5, alpha=0.5
        )
        edges_pc.set_zorder(0)

        # 7) highlight & label target nodes
        if target_nodes:
            target_pc = nx.draw_networkx_nodes(
                H,
                pos,
                nodelist=target_nodes,
                node_size=100,
                node_color="none",
                edgecolors="red",
                linewidths=1.5,
                alpha=1.0,
            )
            target_pc.set_zorder(10)

            labels = {n: id_ for n, id_ in zip(target_nodes, target_ifc_ids)}
            label_artists = nx.draw_networkx_labels(
                H,
                pos,
                labels,
                font_size=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7),
            )
            for txt in label_artists.values():
                txt.set_zorder(11)

        plt.gca().invert_yaxis()
        plt.title(f"{len(wccs)} weakly-connected components")
        plt.tight_layout()
        image_path = os.path.join("images", f"connected_components_{basin_name}.png")
        if self.update_output:
            plt.savefig(image_path, dpi=300)
        plt.close()

    def connect_to_main_component(self, adj_row, adj_col, node_indices):
        """
        Uses utils._get_components and utils._euclid_sq to stitch each
        “island” into the main component with exactly one new edge.
        """
        num_nodes = node_indices.shape[0]
        # get all weakly-connected components (undirected)
        components = utils._get_components(adj_row, adj_col, num_nodes)
        if len(components) == 1:
            return adj_row, adj_col

        # identify the giant (main) component
        main_cc = max(components, key=len)
        main_set = set(main_cc)

        # make mutable copies
        new_row = list(adj_row)
        new_col = list(adj_col)

        # for each small component, find its outlet and link it
        for comp in components:
            if comp is main_cc:
                continue

            # 1) try to find a real outlet: an existing edge u->v with u∈comp, v∉comp
            outlet = None
            for u, v in zip(adj_row, adj_col):
                if u in comp and v not in comp:
                    outlet = u
                    break

            # 2) fallback: pick the comp-node closest to any node in main
            if outlet is None:
                # compute (u, dist) for all u∈comp to all v∈main, pick min
                outlet, _ = min(
                    (
                        (u, utils._euclid_sq(node_indices[u], node_indices[v]))
                        for u in comp
                        for v in main_cc
                    ),
                    key=lambda x: x[1],
                )

            # 3) find the closest main-node to that outlet
            best_v, best_d = None, float("inf")
            for v in main_cc:
                d = utils._euclid_sq(node_indices[outlet], node_indices[v])
                if d < best_d:
                    best_d, best_v = d, v

            # 4) add that directed link
            new_row.append(outlet)
            new_col.append(best_v)

        return new_row, new_col

    def knn_stitch_components(self, adj_row, adj_col, node_indices, k=2):
        """
        For each component, connect its k nearest neighbour components.
        Adds MIN(|comp_i|,k) edges per component (both directions).
        """
        num_nodes = node_indices.shape[0]
        components = utils._get_components(adj_row, adj_col, num_nodes)
        if len(components) == 1:
            return adj_row, adj_col

        # centroids → faster than O(N²) full search
        comp_coords = [np.mean(node_indices[list(comp)], axis=0) for comp in components]

        for i, comp_i in enumerate(components):
            # skip main CC if you only want to sew small islands
            ci = comp_coords[i]
            # compute distances to *other* components
            dists = []
            for j, cj in enumerate(comp_coords):
                if i == j:
                    continue
                dists.append(((ci[0] - cj[0]) ** 2 + (ci[1] - cj[1]) ** 2, j))
            # pick k nearest components
            for _, j in sorted(dists)[:k]:
                # connect the two **closest** node pair (one in comp_i, one in comp_j)
                best_u, best_v, best_d = None, None, np.inf
                for u in components[i]:
                    for v in components[j]:
                        d = utils._euclid_sq(node_indices[u], node_indices[v])
                        if d < best_d:
                            best_u, best_v, best_d = u, v, d
                adj_row += [best_u, best_v]  # add both directions
                adj_col += [best_v, best_u]
        return adj_row, adj_col

    def minimal_bridge_stitch(
        self,
        adj_row: list[int],
        adj_col: list[int],
        node_indices: np.ndarray,
        dist2river: np.ndarray,
    ):
        """
        Connect every island to the main CC with ONE *shortest* bridge
        (Chebyshev distance-1 if possible).  Uses utils.get_components().
        Direction: high-distance → low-distance (approx. downhill).
        """
        num_nodes = node_indices.shape[0]
        comps = utils._get_components(adj_row, adj_col, num_nodes)
        if len(comps) == 1:
            return adj_row, adj_col  # already single component

        main = max(comps, key=len)
        main_set = set(main)

        # pre-compute boundary nodes for speed:  node is “boundary”
        # if at least one of its 8 neighbours is *not* in the same comp
        grid_lookup = {tuple(node_indices[i]): i for i in range(num_nodes)}
        neigh8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

        def boundary_nodes(component):
            out = []
            for n in component:
                r, c = node_indices[n]
                for dr, dc in neigh8:
                    nbr = (r + dr, c + dc)
                    if nbr not in grid_lookup:
                        continue
                    j = grid_lookup[nbr]
                    if j not in component:
                        out.append(n)
                        break
            return out

        main_boundary = boundary_nodes(main_set)

        for comp in comps:
            if comp is main:
                continue
            B_i = boundary_nodes(comp)

            # search for the pair (u ∈ B_i, v ∈ B_main) of minimum distance
            best_u, best_v, best_d = None, None, float("inf")
            for u in B_i:
                for v in main_boundary:
                    d = utils._euclid_sq(node_indices[u], node_indices[v])
                    if d < best_d:
                        best_u, best_v, best_d = u, v, d
                        if best_d == 1:  # can’t get better than 1
                            break
                if best_d == 1:
                    break

            # pick orientation: from higher dist-to-river → lower
            du = dist2river[tuple(node_indices[best_u])]
            dv = dist2river[tuple(node_indices[best_v])]
            if np.isnan(du) or np.isnan(dv):
                # fallback – treat as undirected and pick arbitrary
                src, dst = best_u, best_v
            else:
                src, dst = (best_u, best_v) if du > dv else (best_v, best_u)

            adj_row.extend([src, dst])  # add both directions so the
            adj_col.extend([dst, src])  # graph stays (weakly) symmetric

        return adj_row, adj_col

    def process_graph(self):
        """Main function for processing precipitation, discharge, and generating a graph."""
        print("Processing discharge data...")
        # New modular discharge processing pipeline
        paths = PathConfig(
            basin_name=self.basin_name,
            target_node_file=Path(self.target_node_file),
            discharge_dir=Path(self.discharge_dir),
            discharge_raw_dir=Path(self.discharge_raw_dir),
            precip_dir=Path(self.precip_raw_dir),
            output_dir=Path(self.output_dir),
        )
        pipeline = DischargePipeline(
            paths, years=self.years, months=self.months, dry_run=not self.update_output
        )
        discharge = pipeline.run()

        # Derive time range from discharge DataFrame (string list of values)
        # Each row has a list in 'discharge' column; we rely on original CSVs for timestamps.
        # Re-load collapsed discharge timestamps via processed CSVs to compute start/end.
        # Simpler: scan processed discharge_dir files.
        dt_vals = []
        for f in os.listdir(self.discharge_dir):
            if f.endswith(".csv") and f.startswith("filled_"):
                df_tmp = pd.read_csv(
                    os.path.join(self.discharge_dir, f), usecols=["datetime"]
                )
                df_tmp["datetime"] = pd.to_datetime(
                    df_tmp["datetime"]
                    .astype(str)
                    .str.strip()
                    .str.replace(r"^(\d{4}-\d{2}-\d{2})$", r"\1 00:00:00", regex=True)
                )
                df_tmp = df_tmp[
                    df_tmp["datetime"].dt.year.isin(self.years)
                    & df_tmp["datetime"].dt.month.isin(self.months)
                ]
                dt_vals.extend(df_tmp["datetime"].tolist())
        if not dt_vals:
            raise ValueError(
                "No datetime values found for selected years/months in discharge CSVs"
            )
        start_time = min(dt_vals).strftime("%Y-%m-%dT%H:%M:%S")
        end_time = max(dt_vals).strftime("%Y-%m-%dT%H:%M:%S")
        print(
            f"Filtered time range based on user selection: {start_time} to {end_time}"
        )
        # extract year and month from start_time and end_time
        start_year, start_month = start_time.split("-")[0], start_time.split("-")[1]
        end_year, end_month = end_time.split("-")[0], end_time.split("-")[1]

        print("Loading merged precipitation data...")
        merged_precip_ds = self.load_or_create_merged_precipitation(
            start_year, end_year
        )

        # print("Clipping precipitation data using flow direction mask...")
        # mask_process = MaskProcessor(self.flow_dir_file)
        # masked_prec, _, _ = mask_process.clip(merged_precip_ds)

        # print("Flipping precipitation data...")
        # for i in range(len(masked_prec.values)):
        #     masked_prec.values[i] = self.flip_data(masked_prec.values[i])

        print(f"Filtering precipitation data using range: {start_time}-{end_time}")
        filtered_precip_ds = self.filter_precipitation_time(
            merged_precip_ds, start_time, end_time, self.months
        )
        # print keys
        print("Filtered precipitation data keys: ", filtered_precip_ds.keys())
        # Variables depending on the dataset may include ['rainfall', 'lon', 'lat', 'time']
        if "precipitation" in filtered_precip_ds:
            filtered_precip_da = filtered_precip_ds["precipitation"]
        elif "rainfall" in filtered_precip_ds:
            filtered_precip_da = filtered_precip_ds["rainfall"]
        print("Number of time steps in precipitation: ", len(filtered_precip_da.time))

        # pick a single time-slice (here index 0, but you can also .sel(time="YYYY-MM-DDTHH:MM:SS"))
        da0 = filtered_precip_da.isel(time=0)

        # quick check of how many non-NaNs at this time
        n_valid = int(da0.count().item())
        print(f"Non-NaN grid-cells at time {da0.time.values}: {n_valid}")

        # now plot
        plt.figure(figsize=(10, 6))
        da0.plot(shading="auto")  # xarray will handle the colorbar, axes, etc.
        plt.title(
            f"Precipitation on {np.datetime_as_string(da0.time.values, unit='h')}"
        )
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        if self.update_output:
            plt.savefig(f"images/precipitation_{self.basin_name}.png", dpi=300)
        else:
            plt.close()

        print("Extracting valid nodes...")
        node_features, node_indices = self.extract_valid_nodes(filtered_precip_da)

        # flow direction data is .nc file

        flow_dir_data = self.open_nc_and_mask(
            self.flow_dir_file, "flowdir", update_output=self.update_output
        )
        print("Flow direction data shape: ", flow_dir_data.shape)
        # print flow_dir_data valid values
        print(
            f"Flow direction data valid values: {np.unique(flow_dir_data[~np.isnan(flow_dir_data)])}"
        )

        print("Generating edges...")
        adj_row, adj_col = self.generate_edges_nc(flow_dir_data, node_indices)

        print("Validating...")
        matches = self.validate(
            flow_dir_data,
            filtered_precip_da,
            node_features,
            adj_row,
            adj_col,
            node_indices,
            discharge,
        )

        # print("Adding distance-based edge weights...")
        if self.use_distance or self.debug:
            distance_data = self.open_nc_and_mask(
                self.distance_file, "distance", update_output=False
            )
            dem_data = self.open_nc_and_mask(self.dem_file, "DEM", update_output=False)
            # Convert sentinel values to NaN
            distance_data[distance_data > 1e37] = np.nan

            if self.update_output and (self.use_distance or self.debug):
                debug_plot.plot_distance_map_with_nans(
                    distance_data,
                    node_indices,
                    out_file=f"{self.basin_name}-distance_map_nodes.png",
                )
                debug_plot.plot_distance_map_with_nans(
                    dem_data,
                    node_indices,
                    out_file=f"{self.basin_name}-dem_map_nodes.png",
                )
            print("Distance data shape: ", distance_data.shape)
        else:
            distance_data = None
            dem_data = None

        # check for disconnected components
        target_nodes, target_ifc_ids = [], []
        for m in matches:
            ys, xs, ifc = m["grid_y"], m["grid_x"], m["ifc_ID"]
            idx = np.where((node_indices[:, 0] == ys) & (node_indices[:, 1] == xs))[0]
            if idx.size:
                target_nodes.append(int(idx[0]))
                target_ifc_ids.append(str(ifc))
        print("Checking for disconnected components...")
        self._plot_connected_components(
            adj_row,
            adj_col,
            node_indices,
            self.basin_name,
            target_nodes,
            target_ifc_ids,
        )

        if self.connect_to_main_component:
            # connect to main component
            print("Connecting to main component...")
            # adj_row, adj_col = self.minimal_bridge_stitch(list(adj_row), list(adj_col), node_indices, distance_data)
            adj_row, adj_col = self.knn_stitch_components(
                list(adj_row), list(adj_col), node_indices, k=3
            )
            # check for disconnected components again
            self._plot_connected_components(
                adj_row,
                adj_col,
                node_indices,
                self.basin_name,
                target_nodes,
                target_ifc_ids,
            )

        print("Creating graph...")
        graph, filtered_node_indices, mapping = self.create_dgl_graph(
            node_features, node_indices, adj_row, adj_col, matches, len(node_indices)
        )

        if self.use_distance and distance_data is not None:
            print("Adding distance-based edge weights...")
            graph = self.add_edge_weights_using_distance(
                graph, filtered_node_indices, distance_data
            )
            suffix = "_distance"
            # graph = self.add_edge_weights_using_similarity(
            #     graph, filtered_node_indices, distance_data, dem_data
            # )
        else:
            suffix = ""

        # print min and max of features and labels
        print(
            f"Min features: {graph.ndata['features'].min().item()}, Max features: {graph.ndata['features'].max().item()}"
        )
        print(
            f"Min labels: {graph.ndata['labels'].min().item()}, Max labels: {graph.ndata['labels'].max().item()}"
        )

        # # how many non-zero labels are there?
        print(graph)
        valid_labels = (graph.ndata["labels"] != -1).any(dim=1).sum().item()
        print("Number of valid labels (target nodes): ", valid_labels)
        print(f"Labels tensor shape: {graph.ndata['labels'].shape}")
        print(f"Feature tensor shape: {graph.ndata['features'].shape}")
        if self.use_distance:
            print(f"Edge tensor shape: {graph.edata['weights'].shape}")

        # assert that the number of valid labels is equal to the number of target nodes and #features dim is equal to # labels dim
        assert valid_labels == len(
            matches
        ), "Number of valid labels does not match the number of target nodes."
        assert (
            graph.ndata["features"].shape[1] == graph.ndata["labels"].shape[1]
        ), "Number of features does not match the number of labels."

        if self.node_coordinates:
            suffix += "_coordinates"
        graph_path = f"{self.output_dir}/{self.basin_name}_graph_{start_year}_{end_year}_months_{self.months[0]}-{self.months[-1]}{suffix}.dgl"
        if self.add_catchment_relationship:
            # Add catchment relationship edges (edges between the target nodes)
            graph = self.add_catchment_relationship_edges(
                graph, filtered_node_indices, matches
            )
            src, dst = graph.edges()

            mask = (graph.edata["edge_type"] == 0).cpu().numpy()

            flow_src = src.numpy()[mask]
            flow_dst = dst.numpy()[mask]
            target_nodes = []
            # map node indices to their original indices
            target_ifc_ids = []
            for m in matches:
                ys, xs = m["grid_y"], m["grid_x"]
                old_idx = np.where(
                    (node_indices[:, 0] == ys) & (node_indices[:, 1] == xs)
                )[0][0]
                if old_idx in mapping:
                    target_nodes.append(mapping[old_idx])
                    target_ifc_ids.append(str(m["ifc_ID"]))
            print("Checking for disconnected components...")
            self._plot_connected_components(
                flow_src,
                flow_dst,
                filtered_node_indices,
                self.basin_name,
                target_nodes,
                target_ifc_ids,
            )

            # self.visualize_catchment_edges(graph, filtered_node_indices)
            # append to the graph path
            graph_path = f"{self.output_dir}/{self.basin_name}_graph_{start_year}_{end_year}_months_{self.months[0]}-{self.months[-1]}_catchment_edges{suffix}.dgl"
        if self.update_output:
            print("calling save_dataset() now...")
            self.save_dataset(node_features, filtered_node_indices, (adj_row, adj_col))
        print("Graph: ", graph)
        if self.update_output:
            print("Saving graph...")
            dgl.save_graphs(graph_path, graph)
            print(f"Graph saved to {graph_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process precipitation, discharge, and flow direction data to create a graph for HydroGNN."
    )
    parser.add_argument(
        "--basin_name",
        type=str,
        required=True,
        help="Name of the basin (e.g., 'cedar-river-basin', 'desmoines-river-basin')"
    )
    parser.add_argument(
        "--precip_raw_dir",
        type=str,
        required=True,
        help="Directory containing raw precipitation .nc files"
    )
    parser.add_argument(
        "--flow_dir_file",
        type=str,
        required=True,
        help="Flow direction data file path (.nc file)"
    )
    parser.add_argument(
        "--target_node_file",
        type=str,
        required=True,
        help="Target node file path (.shp file)"
    )
    parser.add_argument(
        "--discharge_dir",
        type=str,
        required=True,
        help="Directory containing discharge CSV files"
    )
    parser.add_argument(
        "--discharge_raw_dir",
        type=str,
        required=True,
        help="Directory containing raw discharge .csv files"
    )
    parser.add_argument(
        "--distance_file",
        type=str,
        required=True,
        help="Distance file path (.nc file)"
    )
    parser.add_argument(
        "--dem_file",
        type=str,
        required=True,
        help="DEM (Digital Elevation Model) file path (.nc file)"
    )
    parser.add_argument(
        "--catchment_relationship_file",
        type=str,
        required=True,
        help="Catchment relationship CSV file path"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory where the processed graph will be saved"
    )
    parser.add_argument(
        "--months",
        type=str,
        default="5,6,7,8,9",
        help="Comma-separated list of months to process (e.g., '5,6,7,8,9')"
    )
    parser.add_argument(
        "--years",
        type=str,
        default="2012,2013,2014,2015,2016,2017,2018",
        help="Comma-separated list of years to process (e.g., '2012,2013,2014,2015,2016,2017,2018')"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode (generates debug plots)"
    )
    parser.add_argument(
        "--clip",
        action="store_true",
        help="Clip precipitation data using flow direction mask"
    )
    parser.add_argument(
        "--flip",
        action="store_true",
        help="Flip the data (if needed for coordinate system)"
    )
    parser.add_argument(
        "--add_catchment_relationship",
        action="store_true",
        help="Add catchment relationship edges to the graph"
    )
    parser.add_argument(
        "--use_distance",
        action="store_true",
        help="Use distance information for edge weights"
    )
    parser.add_argument(
        "--connect_to_main_component",
        action="store_true",
        help="Connect all nodes to the main component of the graph"
    )
    parser.add_argument(
        "--node_coordinates",
        action="store_true",
        default=True,
        help="Include node coordinates in the graph (default: True)"
    )
    parser.add_argument(
        "--update_output",
        action="store_true",
        help="Write output files (if not set, runs in dry-run mode)"
    )

    args = parser.parse_args()

    # Parse months and years
    months = [int(m.strip()) for m in args.months.split(",")]
    years = [int(y.strip()) for y in args.years.split(",")]

    processor = GraphProcessor(
        basin_name=args.basin_name,
        precip_raw_dir=args.precip_raw_dir,
        flow_dir_file=args.flow_dir_file,
        target_node_file=args.target_node_file,
        discharge_dir=args.discharge_dir,
        discharge_raw_dir=args.discharge_raw_dir,
        distance_file=args.distance_file,
        dem_file=args.dem_file,
        catchment_relationship_file=args.catchment_relationship_file,
        output_dir=args.output_dir,
        months=months,
        years=years,
        debug=args.debug,
        clip=args.clip,
        flip=args.flip,
        add_catchment_relationship=args.add_catchment_relationship,
        use_distance=args.use_distance,
        connect_to_main_component=args.connect_to_main_component,
        node_coordinates=args.node_coordinates,
        update_output=args.update_output,
    )
    processor.process_graph()

# precipitation_nc = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/test-data/cedar-river-basin/NCPrecipitation/201207.nc"
# flow_nc = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/test-data/cedar-river-basin/BasinAttribution/flow_dir.nc"
# distance_nc = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/test-data/cedar-river-basin/BasinAttribution/distance.nc"
# flow_acc_nc = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/test-data/cedar-river-basin/BasinAttribution/flow_accum.nc"
# dem_nc = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/test-data/cedar-river-basin/BasinAttribution/dem.nc"


# precipitation_nc = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/test-data/cedar-river-basin/Monthly_Precipitation/201412.nc"
# flow_nc = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/test-data/cedar-river-basin/Basin_Attribution/Flowdir_new.nc"
# distance_nc = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/test-data/cedar-river-basin/Basin_Attribution/RiverDistance_new.nc"
# flow_acc_nc = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/test-data/cedar-river-basin/Basin_Attribution/flowaccu_new.nc"
# dem_nc = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/test-data/cedar-river-basin/Basin_Attribution/DEM_new.nc"
# precipitation_nc_merged = "/work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/test-data/cedar-river-basin/cedar-river-basin_precip_merged_2011_2016.nc"
