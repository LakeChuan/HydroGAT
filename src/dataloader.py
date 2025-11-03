from preprocess import utils
import math
import torch
import dgl
import re
import os
import sys
from torch.utils.data import Dataset, DataLoader, Sampler, ConcatDataset
import numpy as np

# Add parent directory to path so imports work when oss is the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SequentialDistributedSampler(Sampler):
    """A sequential sampler for distributed training that ensures each rank gets a non-overlapping subset of the dataset in sequential order."""

    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=False):
        if num_replicas is None:
            num_replicas = dist.get_world_size()
        if rank is None:
            rank = dist.get_rank()

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.epoch = 0

        self.num_samples = int(
            math.ceil(len(self.dataset) / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        self.indices = list(range(len(self.dataset)))

    def set_epoch(self, epoch):
        self.epoch = epoch
        if self.shuffle:
            torch.manual_seed(self.epoch)

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = self.indices

        indices += indices[:(self.total_size - len(indices))]
        assert len(indices) == self.total_size

        start = self.rank * self.num_samples
        end = start + self.num_samples
        indices = indices[start:end]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples


class SlidingWindowDataset(torch.utils.data.Dataset):
    def __init__(self, node_features, discharge_labels, input_steps, output_steps, target_node_indices):
        """
        Dataset to include:
        - Precipitation for all nodes (past + future)
        - Historical discharge for target nodes
        """
        self.node_features = node_features.cpu()
        self.discharge_labels = discharge_labels.cpu()
        self.input_steps = input_steps
        self.output_steps = output_steps
        self.target_node_indices = target_node_indices.cpu()
        self.num_nodes, self.total_timesteps = node_features.shape
        self.num_samples = self.total_timesteps - input_steps - output_steps + 1

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        Returns:
        - Inputs: (past precipitation, past discharge at target nodes) → shape (input_steps, num_nodes, 2)
        - Future precipitation separately → shape (output_steps, num_nodes, 1)
        - Labels: (future discharge at target nodes) → shape (output_steps, num_target_nodes)
        """
        past_precip = self.node_features[:, idx:idx +
                                         self.input_steps].permute(1, 0).unsqueeze(-1)
        past_discharge = self.discharge_labels[self.target_node_indices,
                                               idx:idx + self.input_steps].permute(1, 0).unsqueeze(-1)
        future_precip = self.node_features[:, idx + self.input_steps:idx +
                                           self.input_steps + self.output_steps].permute(1, 0).unsqueeze(-1)

        # Ensure past_discharge matches precipitation shape
        expanded_discharge = torch.zeros_like(
            past_precip)  # (input_steps, num_nodes, 1)
        expanded_discharge[:, self.target_node_indices,
                           :] = past_discharge  # Fill only target nodes

        # Concatenate past precipitation & discharge as inputs
        # Shape: (input_steps, num_nodes, 2)
        past_inputs = torch.cat([past_precip, expanded_discharge], dim=-1)

        # Labels are future discharge at target nodes
        labels = self.discharge_labels[self.target_node_indices, idx +
                                       self.input_steps:idx + self.input_steps + self.output_steps]

        # Shapes: (input_steps, num_nodes, 2), (output_steps, num_nodes, 1), (output_steps, num_target_nodes)
        return past_inputs, future_precip, labels


def compute_season_boundaries_from_filename(graph_file, total_timesteps, args):
    """
    Parse the graph file name and compute season boundaries.
    Assumes the file name follows a pattern like:
      "graph_{start_year}_{end_year}_months_{start_month}-{end_month}.dgl"
    and that the time dimension is evenly divided among the seasons.

    Returns:
        boundaries: a list of tuples (start_idx, end_idx) for each season.
    """
    basename = os.path.basename(graph_file)
    # Example filename: "graph_2016_2018_months_5-9.dgl"
    # pattern = r"([A-Za-z0-9_-]+)_graph_(\d{4})_(\d{4})_months_(\d+)-(\d+)\.dgl"
    pattern = (
        r"(?P<basin>[A-Za-z0-9_-]+)_graph_"
        r"(?P<start_year>\d{4})_(?P<end_year>\d{4})_months_"
        r"(?P<start_month>\d+)-(?P<end_month>\d+)"
        r"(?:_catchment_edges(?:_target_only)?)?"
        r"(?:_coordinates)?"
        r"\.dgl$"
    )

    m = re.match(pattern, basename)
    if not m:
        raise ValueError("Graph file name does not match expected pattern.")
    _, start_year, end_year, start_month, end_month = m.groups()
    start_year = int(start_year)
    end_year = int(end_year)
    num_seasons = end_year - start_year + 1
    season_length = total_timesteps // num_seasons

    print(f"Start year: {start_year}")
    print(f"End year: {end_year}")
    print(f"Number of seasons: {num_seasons}")
    print(f"Season length: {season_length}")

    boundaries = []
    for i in range(num_seasons):
        start = i * season_length
        # Make sure the final season takes all remaining timesteps
        end = (i + 1) * season_length if i < num_seasons - \
            1 else total_timesteps
        boundaries.append((start, end))
    return boundaries


def initialize_dataloader(graph_file, params, args):
    # Load the graph
    graphs = dgl.load_graphs(graph_file)[0]
    graph = graphs[0].to(device)

    # print graph
    if rank == 0:
        print(f"Graph loaded: {graph_file}")
        print(f"Graph info: {graph}")
    if args.catchment_relationship and "edge_type" in graph.edata and (params["model"] == "hydrogat"):
        graph = utils.convert_to_hetero(graph, rank)
    else:
        graph = dgl.add_self_loop(graph)
        if rank == 0:
            print("Using standard homogenous graph with self-loops.")

    # (Assume node features and labels have been saved in the graph)
    node_features = graph.ndata['features']  # shape: (num_nodes, timesteps)
    discharge_labels = graph.ndata['labels']   # shape: (num_nodes, timesteps)

    valid_target_mask = (discharge_labels != -1).any(dim=1)
    target_node_indices = torch.where(valid_target_mask)[0]
    if rank == 0:
        print(f"Number of Valid Target Nodes: {len(target_node_indices)}")

    # Apply min-max normalization separately to features and labels
    # replace_neg_with_zero is only used to be safe in case of edge cases. But normally the data does not have any neg values at this point.
    normalized_precipitation, precip_min, precip_max = utils.min_max_normalize(
        node_features, log_transform=True, replace_neg_with_zero=True)
    normalized_discharge, discharge_min, discharge_max = utils.min_max_normalize(
        discharge_labels, log_transform=True, replace_neg_with_zero=True)

    # Overwrite the original data with normalized values
    graph.ndata['features'] = normalized_precipitation
    graph.ndata['labels'] = normalized_discharge
    node_features = normalized_precipitation
    discharge_labels = normalized_discharge

    del normalized_discharge, normalized_precipitation

    if rank == 0:
        print(
            f"After Standardization: Features Shape: {node_features.shape}, Labels Shape: {discharge_labels.shape}")
        # Distribution of features and labels
        print(
            f"Features: Min: {node_features.min():.4f}, Max: {node_features.max():.4f}, Mean: {node_features.mean():.4f}, Std: {node_features.std():.4f}")
        print(f"Labels: Min: {discharge_labels.min():.4f}, Max: {discharge_labels.max():.4f}, Mean: {discharge_labels.mean():.4f}, Std: {discharge_labels.std():.4f}")

    # --- Compute seasonal boundaries from the graph file name ---
    total_timesteps = node_features.shape[1]
    season_boundaries = compute_season_boundaries_from_filename(
        graph_file, total_timesteps, args)
    print("Season boundaries computed:", season_boundaries)

    # --- Create seasonal sliding window datasets using computed season boundaries ---
    if season_boundaries is not None and len(season_boundaries) > 0:
        seasonal_datasets = []
        for (start, end) in season_boundaries:
            season_features = node_features[:, start:end]
            season_labels = discharge_labels[:, start:end]
            season_dataset = SlidingWindowDataset(season_features, season_labels,
                                                  params["input_steps"], params["output_steps"],
                                                  target_node_indices)
            seasonal_datasets.append(season_dataset)

        # Split the seasons based on user-specified counts.
        # For example, require the user to input the number of seasons in each split.
        train_count = params["train_seasons"]
        val_count = params["val_seasons"]
        test_count = params["test_seasons"]
        total_seasons = len(seasonal_datasets)
        if total_seasons < 3:
            raise ValueError("There must be at least 3 seasons in the data.")
        if total_seasons != (train_count + val_count + test_count):
            raise ValueError(
                f"Total number of seasons ({total_seasons}) does not match the sum of splits ({train_count + val_count + test_count}).")

        # Assuming chronological order: oldest seasons for training, then validation, then test.
        train_seasons = seasonal_datasets[:train_count]
        val_seasons = seasonal_datasets[train_count:train_count + val_count]
        if params["test_seasons"] == 0:  # if no test seasons specified, reuse validation seasons
            test_seasons = val_seasons
        else:
            test_seasons = seasonal_datasets[train_count + val_count:]

        train_dataset = ConcatDataset(train_seasons)
        val_dataset = ConcatDataset(val_seasons)
        test_dataset = ConcatDataset(test_seasons)

        print(
            f"Train Dataset: {len(train_dataset)} samples, Val Dataset: {len(val_dataset)} samples, Test Dataset: {len(test_dataset)} samples")
    else:
        raise ValueError("Season boundaries not found.")

    # --- Create Distributed Samplers and DataLoaders ---
    train_sampler = SequentialDistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank)
    val_sampler = SequentialDistributedSampler(
        val_dataset, num_replicas=world_size, rank=rank)
    test_sampler = SequentialDistributedSampler(
        test_dataset, num_replicas=world_size, rank=rank)

    train_loader = DataLoader(
        train_dataset, batch_size=params["batch_size"], sampler=train_sampler, num_workers=1, pin_memory=True)
    val_loader = DataLoader(
        val_dataset, batch_size=params["batch_size"], sampler=val_sampler, num_workers=1, pin_memory=True)
    test_loader = DataLoader(
        test_dataset, batch_size=params["batch_size"], sampler=test_sampler, num_workers=1, pin_memory=True)

    return train_loader, val_loader, test_loader, graph, target_node_indices, train_sampler, discharge_min, discharge_max, test_seasons, season_boundaries


def initialize_eval_dataloader(graph_file, params, args, device, rank):
    # Load the graph and add self-loops.
    graphs = dgl.load_graphs(graph_file)[0]
    graph = graphs[0].to(device)
    if args.catchment_relationship and "edge_type" in graph.edata and (params["model"] == "hydrogat"):
        graph = utils.convert_to_hetero(graph, rank)
    else:
        graph = dgl.add_self_loop(graph)
        if rank == 0:
            print("Using standard homogenous graph with self-loops.")
    # Get node features and discharge labels.
    node_features = graph.ndata['features']  # shape: (num_nodes, timesteps)
    discharge_labels = graph.ndata['labels']   # shape: (num_nodes, timesteps)
    # all the node-IDs of your targets in graph-space
    target_node_indices = torch.where(
        (graph.ndata['labels'] != -1).any(dim=1))[0]
    # now pull out the IFC IDs for exactly those nodes
    station_ids = graph.ndata['ifc_ID'][target_node_indices].cpu().numpy()
    # create a mapping from node-ID to IFC ID
    node_to_station = {node_id: station_id for node_id, station_id in zip(
        target_node_indices.cpu().numpy(), station_ids)}
    # Find valid target nodes.
    valid_target_mask = (discharge_labels != -1).any(dim=1)
    target_node_indices = torch.where(valid_target_mask)[0]
    print(f"Number of Valid Target Nodes: {len(target_node_indices)}")
    # Normalize features and labels.
    # Apply min-max normalization separately to features and labels
    normalized_precipitation, precip_min, precip_max = utils.min_max_normalize(
        node_features, log_transform=True, replace_neg_with_zero=True)
    normalized_discharge, discharge_min, discharge_max = utils.min_max_normalize(
        discharge_labels, log_transform=True, replace_neg_with_zero=True)

    graph.ndata['features'] = normalized_precipitation
    graph.ndata['labels'] = normalized_discharge
    # Compute seasonal boundaries and create sliding window datasets.
    total_timesteps = normalized_precipitation.shape[1]
    season_boundaries = compute_season_boundaries_from_filename(
        graph_file, total_timesteps, args)
    print("Season boundaries computed:", season_boundaries)
    seasonal_datasets = []
    for (start, end) in season_boundaries:
        season_features = normalized_precipitation[:, start:end]
        season_labels = normalized_discharge[:, start:end]
        season_dataset = SlidingWindowDataset(season_features, season_labels,
                                              params["input_steps"], params["output_steps"],
                                              target_node_indices)
        seasonal_datasets.append(season_dataset)
    # Split datasets based on test seasons.
    train_count = params["train_seasons"]
    val_count = params["val_seasons"]
    test_seasons = params["test_seasons"]
    total_seasons = len(seasonal_datasets)
    if total_seasons != (train_count + val_count + test_seasons):
        raise ValueError("Season count mismatch.")
    test_datasets = seasonal_datasets[train_count + val_count:]
    from torch.utils.data import ConcatDataset
    test_dataset = ConcatDataset(test_datasets)
    # Build a plain DataLoader (without DistributedSampler).
    test_loader = DataLoader(test_dataset, batch_size=params["batch_size"],
                             shuffle=False, num_workers=1, pin_memory=True)
    return test_loader, graph, target_node_indices, discharge_min, discharge_max, node_to_station
