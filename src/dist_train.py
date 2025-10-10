import torch
import torch.nn as nn
import torch.optim as optim
import dgl
import numpy as np
import argparse
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from models.hydronet import HydroNet
from models.baselines.stgcnwave import STGCN_WAVE
from models.baselines.tgcn import TGCN
from models.baselines.tgcnhetero import TGCN_Hetero
from models.baselines.tgcnheterott import TGCN_Hetero_TT
from models.baselines.rgcn import RecurrentGCN
from models.baselines.dcrnn import DCRNN
from models.baselines.graphwavenet import GraphWaveNet
from models.baselines.gcrnn import GCRNN
from models.baselines.stgcn import STGCN
from models.baselines.hydrotransformer import HydroTransformer
from torch.utils.data import DataLoader, Sampler
from torch.optim.lr_scheduler import CosineAnnealingLR
import os
import math
import time
from torch.utils.data import ConcatDataset
import re
from torch.cuda.amp import autocast, GradScaler
import utils
import pandas as pd
import matplotlib.pyplot as plt
import csv
import seaborn as sns
from models.hydronet import SpatioConvLayerGAT


def init_distributed(scheduler):
    """Initialize the distributed environment and set the device accordingly."""
    if scheduler.lower() == "slurm":
        rank = int(os.environ.get("SLURM_PROCID", 0))  # Global rank
        local_rank = int(os.environ.get("SLURM_LOCALID", 0))  # Local rank on node
    elif scheduler.lower() == "pbs":
        rank = int(os.environ.get("PMI_RANK", 0))  # Global rank
        local_rank = int(os.environ.get("PMI_LOCAL_RANK", 0))  # Local rank
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler}")

    world_size = int(os.environ.get("WORLD_SIZE", 1))  # Default to single process

    # Detect if CUDA is available
    use_cuda = torch.cuda.is_available()

    if use_cuda:
        print(
            f"Debug: local_rank={local_rank}, Available GPUs={torch.cuda.device_count()}"
        )
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    # Initialize process group only if running distributed
    if world_size > 1:
        dist.init_process_group(
            backend="nccl" if use_cuda else "gloo",
            init_method="env://",
            world_size=world_size,
            rank=rank,
        )

    print(
        f"Rank {rank} initialized with world size {world_size} on device {device} (CUDA: {use_cuda})."
    )

    return rank, world_size, device, local_rank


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

        self.num_samples = int(math.ceil(len(self.dataset) / self.num_replicas))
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

        indices += indices[: (self.total_size - len(indices))]
        assert len(indices) == self.total_size

        start = self.rank * self.num_samples
        end = start + self.num_samples
        indices = indices[start:end]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples


class SlidingWindowDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        node_features,
        discharge_labels,
        input_steps,
        output_steps,
        target_node_indices,
    ):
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
        past_precip = (
            self.node_features[:, idx : idx + self.input_steps]
            .permute(1, 0)
            .unsqueeze(-1)
        )
        past_discharge = (
            self.discharge_labels[
                self.target_node_indices, idx : idx + self.input_steps
            ]
            .permute(1, 0)
            .unsqueeze(-1)
        )
        future_precip = (
            self.node_features[
                :, idx + self.input_steps : idx + self.input_steps + self.output_steps
            ]
            .permute(1, 0)
            .unsqueeze(-1)
        )

        # Ensure past_discharge matches precipitation shape
        expanded_discharge = torch.zeros_like(
            past_precip
        )  # (input_steps, num_nodes, 1)
        expanded_discharge[:, self.target_node_indices, :] = (
            past_discharge  # Fill only target nodes
        )

        # Concatenate past precipitation & discharge as inputs
        past_inputs = torch.cat(
            [past_precip, expanded_discharge], dim=-1
        )  # Shape: (input_steps, num_nodes, 2)

        # Labels are future discharge at target nodes
        labels = self.discharge_labels[
            self.target_node_indices,
            idx + self.input_steps : idx + self.input_steps + self.output_steps,
        ]

        return (
            past_inputs,
            future_precip,
            labels,
        )  # Shapes: (input_steps, num_nodes, 2), (output_steps, num_nodes, 1), (output_steps, num_target_nodes)


def build_model(
    name, params, device, g, use_distance=False, target_node_indices=None, args=None
):
    if name == "hydronet":
        return HydroNet(
            c=params["hidden_channels"],
            bw_size=params["input_steps"],
            fw_size=params["output_steps"],
            s_heads=params["spatial_heads"],
            t_heads=params["temporal_heads"],
            device=device,
            control_str=params["control_str"],
        ).to(device)
    elif name == "stgcnwave":
        return STGCN_WAVE(
            c=params["hidden_channels"],
            bw_size=params["input_steps"],
            fw_size=params["output_steps"],
            device=device,
            control_str="TST",  # strictly TST
        ).to(device)
    elif name == "tgcn-hetero":
        n_flow = g.number_of_edges("flow")
        n_catch = g.number_of_edges("catchment")
        # convert target node to tensor if not already
        if isinstance(target_node_indices, list):
            target_node_indices = torch.tensor(target_node_indices)
        elif isinstance(target_node_indices, np.ndarray):
            target_node_indices = torch.from_numpy(target_node_indices)
        print(
            f"Running Convolutional Type: {params['conv_type']} with hops: {params['hops']}"
        )
        return TGCN_Hetero(
            in_feats=2,
            hidden_size=params["tgcn_hidden_size"],
            output_steps=params["output_steps"],
            s_heads=params["spatial_heads"],
            t_heads=params["temporal_heads"],
            n_flow_edges=n_flow,
            n_catch_edges=n_catch,
            graph=g,
            target_nodes=target_node_indices,
            conv_type=params["conv_type"],
            K=params["hops"],
            args=args,
        ).to(device)
    elif name == "tgcn-hetero-tt":
        n_flow = g.number_of_edges("flow")
        n_catch = g.number_of_edges("catchment")
        # convert target node to tensor if not already
        if isinstance(target_node_indices, list):
            target_node_indices = torch.tensor(target_node_indices)
        elif isinstance(target_node_indices, np.ndarray):
            target_node_indices = torch.from_numpy(target_node_indices)
        return TGCN_Hetero_TT(
            in_feats=2,
            hidden_size=params["tgcn_hidden_size"],
            output_steps=params["output_steps"],
            s_heads=params["spatial_heads"],
            t_heads=params["temporal_heads"],
            n_flow_edges=n_flow,
            n_catch_edges=n_catch,
            graph=g,
            target_nodes=target_node_indices,
        ).to(device)
    elif name == "rgcn":
        return RecurrentGCN(
            C_in=2,
            T_past=params["input_steps"],
            T_future=params["output_steps"],
            hidden=32,
            K=1,
            device=device,
        ).to(device)
    elif name == "dcrnn":
        return DCRNN(
            C_in=2,
            T_past=params["input_steps"],
            T_future=params["output_steps"],
            hidden=32,
            K=1,
            device=device,
        ).to(device)
    elif name == "graphwavenet":
        return GraphWaveNet(
            C_in=2,
            T_past=params["input_steps"],
            T_future=params["output_steps"],
            hidden_dim=32,
            K=1,
            layers=6,
            device=device,
        ).to(device)
    elif name == "gcrnn":
        return GCRNN(
            C_in=2,
            T_past=params["input_steps"],
            T_future=params["output_steps"],
            hidden_dim=32,
            K=1,
            lstm_layers=4,
            device=device,
        ).to(device)
    elif name == "hydrotransformer":
        return HydroTransformer(
            in_feats=2,
            d_model=32,  # transformer embedding size
            t_heads=params["temporal_heads"],
            t_layers=2,
            hidden_size=32,
            s_heads=params["spatial_heads"],
            output_steps=params["output_steps"],
            dropout=params.get("dropout", 0.1),
        ).to(device)
    elif name == "tgcn":
        print(f"Using TGCN with distance: {use_distance}")
        return TGCN(
            in_feats=2,
            hidden_size=params["tgcn_hidden_size"],
            output_steps=params["output_steps"],
            s_heads=params["spatial_heads"],
            t_heads=params["temporal_heads"],
            conv_type=params["conv_type"],
            use_distance=use_distance,
            K=params["hops"],
        ).to(device)
    elif name == "stgcn":
        return STGCN(
            c=2,
            bw_size=params["input_steps"],
            fw_size=params["output_steps"],
            device=device,
            control_str="TST",
        ).to(device)
    else:
        raise ValueError(f"Unknown model {name}")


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
        end = (i + 1) * season_length if i < num_seasons - 1 else total_timesteps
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
    if (
        args.catchment_relationship
        and "edge_type" in graph.edata
        and (params["model"] == "tgcn-hetero" or params["model"] == "tgcn-hetero-tt")
    ):
        graph = utils.convert_to_hetero(graph, rank)
        # print("flow travel times:", graph.edges['flow'].data['travel_time'])
        # print("catchment travel times:", graph.edges['catchment'].data['travel_time'])
    else:
        graph = dgl.add_self_loop(graph)
        if rank == 0:
            print("Using standard homogenous graph with self-loops.")

    # (Assume node features and labels have been saved in the graph)
    node_features = graph.ndata["features"]  # shape: (num_nodes, timesteps)
    discharge_labels = graph.ndata["labels"]  # shape: (num_nodes, timesteps)

    valid_target_mask = (discharge_labels != -1).any(dim=1)
    target_node_indices = torch.where(valid_target_mask)[0]
    if rank == 0:
        print(f"Number of Valid Target Nodes: {len(target_node_indices)}")

    # # Standardize the features and labels
    # graph, precip_mean, precip_std = utils.standardize_precipitation(graph)
    # target_mask = (graph.ndata['labels'] != -1)
    # graph, discharge_mean, discharge_std = utils.standardize_discharge(graph, target_mask)
    # node_features = graph.ndata['features']
    # discharge_labels = graph.ndata['labels']

    # Apply min-max normalization separately to features and labels
    normalized_precipitation, precip_min, precip_max = utils.min_max_normalize(
        node_features, log_transform=True, replace_neg_with_zero=True
    )  # replace_neg_with_zero is only used to be safe in case of edge cases. But normally the data does not have any neg values at this point.
    normalized_discharge, discharge_min, discharge_max = utils.min_max_normalize(
        discharge_labels, log_transform=True, replace_neg_with_zero=True
    )

    # Overwrite the original data with normalized values
    graph.ndata["features"] = normalized_precipitation
    graph.ndata["labels"] = normalized_discharge
    node_features = normalized_precipitation
    discharge_labels = normalized_discharge

    del normalized_discharge, normalized_precipitation

    if rank == 0:
        print(
            f"After Standardization: Features Shape: {node_features.shape}, Labels Shape: {discharge_labels.shape}"
        )
        # Distribution of features and labels
        print(
            f"Features: Min: {node_features.min():.4f}, Max: {node_features.max():.4f}, Mean: {node_features.mean():.4f}, Std: {node_features.std():.4f}"
        )
        print(
            f"Labels: Min: {discharge_labels.min():.4f}, Max: {discharge_labels.max():.4f}, Mean: {discharge_labels.mean():.4f}, Std: {discharge_labels.std():.4f}"
        )

    # --- Compute seasonal boundaries from the graph file name ---
    total_timesteps = node_features.shape[1]
    season_boundaries = compute_season_boundaries_from_filename(
        graph_file, total_timesteps, args
    )
    print("Season boundaries computed:", season_boundaries)
    # --------------------------------------------------------------

    # --- Create seasonal sliding window datasets using computed season boundaries ---
    if season_boundaries is not None and len(season_boundaries) > 0:
        seasonal_datasets = []
        for start, end in season_boundaries:
            season_features = node_features[:, start:end]
            season_labels = discharge_labels[:, start:end]
            season_dataset = SlidingWindowDataset(
                season_features,
                season_labels,
                params["input_steps"],
                params["output_steps"],
                target_node_indices,
            )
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
                f"Total number of seasons ({total_seasons}) does not match the sum of splits ({train_count + val_count + test_count})."
            )

        # Assuming chronological order: oldest seasons for training, then validation, then test.
        train_seasons = seasonal_datasets[:train_count]
        val_seasons = seasonal_datasets[train_count : train_count + val_count]
        if (
            params["test_seasons"] == 0
        ):  # if no test seasons specified, reuse validation seasons
            test_seasons = val_seasons
        else:
            test_seasons = seasonal_datasets[train_count + val_count :]

        train_dataset = ConcatDataset(train_seasons)
        val_dataset = ConcatDataset(val_seasons)
        test_dataset = ConcatDataset(test_seasons)

        print(
            f"Train Dataset: {len(train_dataset)} samples, Val Dataset: {len(val_dataset)} samples, Test Dataset: {len(test_dataset)} samples"
        )
    else:
        raise ValueError("Season boundaries not found.")

    # --- Create Distributed Samplers and DataLoaders ---
    train_sampler = SequentialDistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank
    )
    val_sampler = SequentialDistributedSampler(
        val_dataset, num_replicas=world_size, rank=rank
    )
    test_sampler = SequentialDistributedSampler(
        test_dataset, num_replicas=world_size, rank=rank
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=params["batch_size"],
        sampler=train_sampler,
        num_workers=1,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=params["batch_size"],
        sampler=val_sampler,
        num_workers=1,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=params["batch_size"],
        sampler=test_sampler,
        num_workers=1,
        pin_memory=True,
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        graph,
        target_node_indices,
        train_sampler,
        discharge_min,
        discharge_max,
        test_seasons,
        season_boundaries,
    )


def train_stgcn(
    graph_file, checkpoint_path, args, params, device, rank, world_size, local_rank
):
    """Train the STGCN model using distributed training."""
    if rank == 0:
        print("Loading graph...")

    (
        train_loader,
        val_loader,
        test_loader,
        graph,
        target_node_indices,
        train_sampler,
        discharge_min,
        discharge_max,
        _,
        _,
    ) = initialize_dataloader(
        graph_file, params, args
    )  # graph is now standardized

    if rank == 0:
        print(f"Initializing model on device {device}...")

    model = build_model(
        params["model"],
        params,
        device,
        graph,
        args.use_distance,
        target_node_indices,
        args,
    )

    model = DDP(
        model,
        device_ids=[local_rank] if torch.cuda.is_available() else None,
        find_unused_parameters=True,
    )

    if params["optimizer"].lower() == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=params["learning_rate"],
            weight_decay=params["lr_weight_decay"],
        )
    elif params["optimizer"].lower() == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=params["learning_rate"],
            weight_decay=params["lr_weight_decay"],
        )
    elif params["optimizer"].lower() == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=params["learning_rate"],
            weight_decay=params["lr_weight_decay"],
        )
    elif params["optimizer"].lower() == "rmsprop":
        optimizer = optim.RMSprop(
            model.parameters(),
            lr=params["learning_rate"],
            alpha=params["rmsprop_step_size"],
            eps=params["rmsprop_gamma"],
        )
    else:
        raise ValueError(f"Unsupported optimizer: {params['optimizer']}")

    if params["scheduler"].lower() == "cosine":
        total_steps = len(train_loader) * params["epochs"]
        scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=0.0)
    elif params["scheduler"].lower() == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=params["lr_scheduler_factor"],
            patience=params["lr_scheduler_patience"],
            verbose=True,
        )
    else:
        raise ValueError(f"Unsupported scheduler: {params['scheduler']}")

    if params["criterion"].lower() == "mse":
        criterion = nn.MSELoss()
    elif params["criterion"].lower() == "mae":
        criterion = nn.L1Loss()
    elif params["criterion"] == "L1":
        criterion = nn.L1Loss(reduction="mean")
    else:
        pass

    best_val_loss = float("inf")

    if rank == 0:
        print("Starting training loop...")

    # Start timing
    start_time = time.time()
    scaler = GradScaler()
    for epoch in range(params["epochs"]):
        train_sampler.set_epoch(epoch)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model.train()

        for batch_inputs, batch_future_precip, batch_labels in train_loader:
            batch_inputs = batch_inputs.permute(0, 3, 1, 2).to(
                device, non_blocking=True
            )  # (batch_size, n_channels, input_steps, num_nodes)
            # print(f"Rank {rank}: Batch Inputs Shape: {batch_inputs.shape}")
            batch_future_precip = batch_future_precip.permute(0, 3, 1, 2).to(
                device, non_blocking=True
            )
            # print(f"Rank {rank}: Batch Future Precip Shape: {batch_future_precip.shape}")
            batch_labels = batch_labels.to(device, non_blocking=True)
            # print(f"Rank {rank}: Batch Labels Shape: {batch_labels.shape}")

            optimizer.zero_grad()
            with autocast():
                if params["model"] == "tgcn-hetero":
                    predictions = model(batch_inputs, batch_future_precip)
                else:
                    predictions = model(batch_inputs, batch_future_precip, graph)
                predictions = predictions[:, :, target_node_indices].permute(0, 2, 1)
                if params["criterion"].lower() == "weighted_mse":
                    loss = utils.weighted_mse_loss(predictions, batch_labels)
                else:
                    loss = criterion(predictions, batch_labels)
            # Backward pass using GradScaler for mixed precision
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            # if params["scheduler"].lower() == "plateau":
            #     scheduler.step(val_loss)
            if params["scheduler"].lower() == "cosine":
                scheduler.step()
        # Reset hidden states for TGCN-Hetero-TT
        if params["model"] == "tgcn-hetero-tt":
            model.module.reset_hidden()
        # Validate model
        val_loss, val_nse, val_pbias = evaluate(
            model, graph, val_loader, target_node_indices, device
        )

        # Save best model
        if rank == 0 and val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.module.state_dict(), checkpoint_path)
            print(
                f"Rank {rank}: New Best Model Saved at Epoch {epoch+1} with Validation Loss: {val_loss:.4f} and NSE: {val_nse:.4f}"
            )

        if params["scheduler"].lower() == "plateau":
            scheduler.step(val_loss)
        # elif params["scheduler"].lower() == "cosine":
        #     scheduler.step()
        print(
            f"Rank {rank}: Epoch {epoch+1}/{params['epochs']} - Train Loss: {loss.item():.4f}, Validation Loss: {val_loss:.4f}, NSE: {val_nse:.4f}, PBIAS: {val_pbias:.2f}%"
        )

    # End timing
    total_time = time.time() - start_time
    total_time_minutes = total_time / 60

    dist.destroy_process_group()
    return total_time, total_time_minutes, best_val_loss


def initialize_eval_dataloader(graph_file, params, args):
    # Load the graph and add self-loops.
    graphs = dgl.load_graphs(graph_file)[0]
    graph = graphs[0].to(device)
    if (
        args.catchment_relationship
        and "edge_type" in graph.edata
        and (params["model"] == "tgcn-hetero" or params["model"] == "tgcn-hetero-tt")
    ):
        graph = utils.convert_to_hetero(graph, rank)
    else:
        graph = dgl.add_self_loop(graph)
        if rank == 0:
            print("Using standard homogenous graph with self-loops.")
    # Get node features and discharge labels.
    node_features = graph.ndata["features"]  # shape: (num_nodes, timesteps)
    discharge_labels = graph.ndata["labels"]  # shape: (num_nodes, timesteps)
    # all the node-IDs of your targets in graph-space
    target_node_indices = torch.where((graph.ndata["labels"] != -1).any(dim=1))[0]
    # now pull out the IFC IDs for exactly those nodes
    station_ids = graph.ndata["ifc_ID"][target_node_indices].cpu().numpy()
    # create a mapping from node-ID to IFC ID
    node_to_station = {
        node_id: station_id
        for node_id, station_id in zip(target_node_indices.cpu().numpy(), station_ids)
    }
    # Find valid target nodes.
    valid_target_mask = (discharge_labels != -1).any(dim=1)
    target_node_indices = torch.where(valid_target_mask)[0]
    print(f"Number of Valid Target Nodes: {len(target_node_indices)}")
    # Normalize features and labels.
    # Apply min-max normalization separately to features and labels
    normalized_precipitation, precip_min, precip_max = utils.min_max_normalize(
        node_features, log_transform=True, replace_neg_with_zero=True
    )
    normalized_discharge, discharge_min, discharge_max = utils.min_max_normalize(
        discharge_labels, log_transform=True, replace_neg_with_zero=True
    )

    graph.ndata["features"] = normalized_precipitation
    graph.ndata["labels"] = normalized_discharge
    # Compute seasonal boundaries and create sliding window datasets.
    total_timesteps = normalized_precipitation.shape[1]
    season_boundaries = compute_season_boundaries_from_filename(
        graph_file, total_timesteps, args
    )
    print("Season boundaries computed:", season_boundaries)
    seasonal_datasets = []
    for start, end in season_boundaries:
        season_features = normalized_precipitation[:, start:end]
        season_labels = normalized_discharge[:, start:end]
        season_dataset = SlidingWindowDataset(
            season_features,
            season_labels,
            params["input_steps"],
            params["output_steps"],
            target_node_indices,
        )
        seasonal_datasets.append(season_dataset)
    # Split datasets based on test seasons.
    train_count = params["train_seasons"]
    val_count = params["val_seasons"]
    test_seasons = params["test_seasons"]
    total_seasons = len(seasonal_datasets)
    if total_seasons != (train_count + val_count + test_seasons):
        raise ValueError("Season count mismatch.")
    test_datasets = seasonal_datasets[train_count + val_count :]
    from torch.utils.data import ConcatDataset

    test_dataset = ConcatDataset(test_datasets)
    # Build a plain DataLoader (without DistributedSampler).
    test_loader = DataLoader(
        test_dataset,
        batch_size=params["batch_size"],
        shuffle=False,
        num_workers=1,
        pin_memory=True,
    )
    return (
        test_loader,
        graph,
        target_node_indices,
        discharge_min,
        discharge_max,
        node_to_station,
    )


def investigate_low_skill_targets(low_skill, label_cont, pred_cont, threshold=0.5):
    """Prints extra info or plots for low-skill targets."""
    print(f"\n--- Investigating Targets with NSE < {threshold} ---")
    for t, station_id, nse, pb in low_skill:
        obs = label_cont[t]
        pred = pred_cont[t]
        mean_obs = np.mean(obs)
        mean_pred = np.mean(pred)
        std_obs = np.std(obs)
        std_pred = np.std(pred)
        print(
            f"Target {t} [Station ID {station_id}]: Mean(obs)={mean_obs:.2f}, Mean(pred)={mean_pred:.2f}, Std(obs)={std_obs:.2f}, Std(pred)={std_pred:.2f}, NSE={nse:.3f}, PBIAS={pb:.2f}%"
        )


def evaluate_best_model(graph_file, checkpoint_path, params, device, args):
    """Load the best model and evaluate on the test set (rank 0 only) on the original scale.
    Also plots observed (PBS) vs. predicted discharge for each target node.
    """
    # 1) Initialize data and get discharge scaling parameters.
    # Modify initialize_dataloader to return discharge_min and discharge_max.
    (
        test_loader,
        graph,
        target_node_indices,
        discharge_min,
        discharge_max,
        node_to_station,
    ) = initialize_eval_dataloader(graph_file, params, args)

    model = build_model(
        params["model"],
        params,
        device,
        graph,
        args.use_distance,
        target_node_indices,
        args,
    )

    # 2) Load checkpoint
    print(f"Rank 0: Loading best model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    new_state_dict = {k.replace("module.", ""): v for k, v in checkpoint.items()}
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    if params["model"] == "tgcn-hetero-tt":
        model.reset_hidden()  # reset hidden states for TGCN-Hetero-TT

    # 3) Choose loss criterion (MSE or MAE) -- we'll compute metrics on the original scale.
    if params["criterion"].lower() == "mse":
        criterion = nn.MSELoss(reduction="none")
    elif params["criterion"].lower() == "mae":
        criterion = nn.L1Loss(reduction="none")
    elif params["criterion"] == "L1":
        criterion = nn.L1Loss(reduction="mean")
    else:
        raise ValueError(f"Unsupported criterion: {params['criterion']}")

    all_preds = []
    all_labels = []
    total_loss = 0.0
    total_count = 0

    with torch.no_grad():
        for i, (batch_inputs, batch_future_precip, batch_labels) in enumerate(
            test_loader
        ):
            # move / reshape to (B, C, T, N)
            batch_inputs = batch_inputs.permute(0, 3, 1, 2).to(
                device, non_blocking=True
            )
            batch_future_precip = batch_future_precip.permute(0, 3, 1, 2).to(
                device, non_blocking=True
            )
            batch_labels = batch_labels.to(
                device, non_blocking=True
            )  # (B, out_steps, #targets)

            # forward pass: hydronet gives (preds, attn), baseline only preds
            if params["model"] == "hydronet":
                predictions, catchment_attn = model(
                    batch_inputs, batch_future_precip, graph, return_attention=True
                )
            if params["model"] == "tgcn-hetero":
                predictions = model(batch_inputs, batch_future_precip)
                catchment_attn = None
            else:
                predictions = model(batch_inputs, batch_future_precip, graph)
                catchment_attn = None

            # only for hydronet (once) plot attention
            if catchment_attn is not None and i == 0 and rank == 0:
                extract_and_plot_catchment_attention_heads_from_tensor(
                    attn=catchment_attn,
                    graph=graph,
                    target_node_indices=target_node_indices,
                    max_cols=4,
                    figsize_per_plot=(4, 4),
                    filename=checkpoint_path.replace(".pt", "_attn_heads.png"),
                    node_to_station=node_to_station,
                )

            # predictions shape: (B, output_steps, all_nodes)
            # Select only target nodes and rearrange:
            predictions = predictions[:, :, target_node_indices].permute(
                0, 2, 1
            )  # (B, #targets, output_steps)

            # Invert normalization to get original-scale values.
            predictions_orig = utils.invert_min_max_normalize(
                predictions, discharge_min, discharge_max, log_transform=True
            )
            labels_orig = utils.invert_min_max_normalize(
                batch_labels, discharge_min, discharge_max, log_transform=True
            )

            # Compute loss on original scale.
            batch_loss = criterion(
                predictions_orig, labels_orig
            )  # (B, #targets, output_steps)
            batch_loss_val = batch_loss.mean().item()
            bs = batch_labels.size(0)
            total_loss += batch_loss_val * bs
            total_count += bs

            all_preds.append(predictions_orig.cpu())
            all_labels.append(labels_orig.cpu())

    print(f"Target indices: {target_node_indices}")
    avg_loss = total_loss / total_count if total_count > 0 else 0.0

    # Concatenate along the batch dimension.
    all_preds = torch.cat(
        all_preds, dim=0
    )  # Expected shape: (total_samples, #targets, output_steps)
    all_labels = torch.cat(all_labels, dim=0)  # Same shape

    # --- UN-STITCHED METRICS (original scale) ----
    preds_flat = all_preds.reshape(-1)
    labels_flat = all_labels.reshape(-1)

    # Compute metrics on the unstitched series.
    nse_unst = utils.compute_nse(labels_flat, preds_flat)
    rmse_unst = utils.compute_nrmse(labels_flat, preds_flat)
    mae_unst = utils.compute_nmae(labels_flat, preds_flat)
    mape_unst = utils.compute_mape(labels_flat, preds_flat)
    kge_unst = utils.compute_kge(labels_flat, preds_flat)
    pbias_unst = utils.compute_pbias(labels_flat, preds_flat)

    print(f"Test Loss: {avg_loss:.4f}")
    print(
        "Un-stitched overall metrics (orig scale): "
        f"NSE={nse_unst:.3f}, RMSE={rmse_unst:.3f}, MAE={mae_unst:.3f}, "
        f"MAPE={mape_unst:.2f}%, KGE={kge_unst:.3f}, PBIAS={pbias_unst:.2f}%"
    )

    # plot hourly nse
    plot_horizon_nse(
        all_preds,
        all_labels,
        save_fig=checkpoint_path.replace(".pt", "_horizon_nse.png"),
        save_data=checkpoint_path.replace(".pt", "_horizon_nse.csv"),
    )
    station_labels = [
        str(node_to_station[int(nid)]) for nid in target_node_indices.cpu().numpy()
    ]
    # plot horizon per target nse
    plot_horizon_nse_per_target(
        all_preds,
        all_labels,
        station_labels,
        save_fig=checkpoint_path.replace(".pt", "_horizon_per_target_nse.png"),
        save_data=checkpoint_path.replace(".pt", "_horizon_per_target_nse.csv"),
    )

    # # --- Stitch the sliding-window predictions into a continuous series ---
    I = int(params["input_steps"])
    O = int(params["output_steps"])

    # Get season boundaries from the graph file and actual time length
    total_timesteps = int(graph.ndata["features"].shape[1])
    all_bounds = compute_season_boundaries_from_filename(
        graph_file, total_timesteps, args
    )

    train_count = int(params["train_seasons"])
    val_count = int(params["val_seasons"])
    test_count = int(params["test_seasons"])
    test_bounds = all_bounds[train_count + val_count :]  # [(start,end), ...]

    # For each test season:
    #   L (raw hours) = end-start
    #   Nw (windows)  = L - I - O + 1
    #   label_len     = L - I  (this is how many label hours exist for that season)
    L_list = [end - start for (start, end) in test_bounds]
    Nw_list = [L - I - O + 1 for L in L_list]
    label_len_lst = [L - I for L in L_list]  # also equals Nw + O - 1
    test_seasons = int(params["test_seasons"])  # needed below for plots and labels
    seasonal_records = []  # for CSV summary later
    seasonal_nses = []  # to build the per-year bar chart

    # Sanity: the total windows we produced must equal what we collected
    N_total = int(all_preds.shape[0])
    assert (
        sum(Nw_list) == N_total
    ), f"Window count mismatch: collected {N_total}, expected {sum(Nw_list)} from season sizes"

    # Allocate stitched arrays to the exact total label length
    n_targets = int(all_preds.shape[1])
    T_total = int(sum(label_len_lst))
    pred_cont = np.zeros((n_targets, T_total), dtype=float)
    label_cont = np.zeros((n_targets, T_total), dtype=float)
    count_arr = np.zeros(T_total, dtype=float)

    P = all_preds.cpu().numpy()  # (N_total, n_targets, O)
    Y = all_labels.cpu().numpy()

    # Stitch each season independently, then concatenate in time
    sample_cursor = 0
    time_cursor = 0
    for Nw, T_s in zip(Nw_list, label_len_lst):
        for i in range(Nw):
            for j in range(O):
                t = time_cursor + i + j
                pred_cont[:, t] += P[sample_cursor + i, :, j]
                label_cont[:, t] += Y[sample_cursor + i, :, j]
                count_arr[t] += 1
        sample_cursor += Nw
        time_cursor += T_s

    valid_mask = count_arr > 0
    pred_cont[:, valid_mask] /= count_arr[valid_mask]
    label_cont[:, valid_mask] /= count_arr[valid_mask]

    TIMEZONE = "UTC"

    # --- Write test csv ---
    if getattr(args, "write_test_station_csvs", False):
        input_h = int(params["input_steps"])

        first_test_year = int(params["year_end"]) - test_seasons + 1
        dt_ranges = []
        for s, T_s in enumerate(label_len_lst):
            year = first_test_year + s
            start_utc = pd.Timestamp(
                year=year, month=int(params["month_start"]), day=1, tz="UTC"
            ) + pd.Timedelta(hours=input_h)

            range_utc = pd.date_range(start=start_utc, periods=T_s, freq="h", tz="UTC")
            dt_ranges.append(range_utc)

        dt_index = pd.DatetimeIndex(
            np.concatenate(
                [
                    r.tz_convert("UTC").to_numpy(dtype="datetime64[ns]")
                    for r in dt_ranges
                ]
            )
        )
        assert len(dt_index) == pred_cont.shape[1]

        # (optional) quick sanity prints
        print("[CSV index] first:", dt_index[0])
        print("[CSV index] last :", dt_index[-1])

        # Output directory near the checkpoint
        base_ckpt, _ = os.path.splitext(checkpoint_path)
        out_dir = base_ckpt + "_station_csvs"
        os.makedirs(out_dir, exist_ok=True)

        # Only catchment targets (target_node_indices already represent the targets)
        station_ids_ordered = [
            int(node_to_station[int(nid)]) for nid in target_node_indices.cpu().numpy()
        ]

        # Write one CSV per station: datetime, discharge (pred), obs
        for idx, sid in enumerate(station_ids_ordered):
            df = pd.DataFrame(
                {
                    "datetime": dt_index,
                    "discharge": pred_cont[idx, :].astype(float),
                    "obs": label_cont[idx, :].astype(float),
                }
            )

            # order: datetime, discharge, obs
            df = df[["datetime", "discharge", "obs"]]

            # Round numeric columns to 2 decimals; keep datetime exact
            df[["discharge", "obs"]] = df[["discharge", "obs"]].round(2)

            out_path = os.path.join(out_dir, f"{sid}.csv")

            # float_format ensures any remaining float formatting is to 2 decimals
            df.to_csv(out_path, index=False, float_format="%.2f")

        print(
            f"Wrote per-station CSVs ({len(station_ids_ordered)} files) to: {out_dir}"
        )

    # --- Overall NSE on stitched series ---
    flat_obs = label_cont.ravel()
    flat_pred = pred_cont.ravel()

    nse_all = utils.compute_nse(flat_obs, flat_pred)
    rmse_all = utils.compute_nrmse(flat_obs, flat_pred)
    mae_all = utils.compute_nmae(flat_obs, flat_pred)
    mape_all = utils.compute_mape(flat_obs, flat_pred)
    kge_all = utils.compute_kge(flat_obs, flat_pred)
    pbias_all = utils.compute_pbias(flat_obs, flat_pred)

    print("\n=== Overall metrics (stitched) ===")
    print(f"NSE   : {nse_all:.3f}")
    print(f"NRMSE  : {rmse_all:.3f}%")
    print(f"NMAE   : {mae_all:.3f}%")
    print(f"MAPE% : {mape_all:.2f}%")
    print(f"KGE   : {kge_all:.3f}")
    print(f"PBIAS%: {pbias_all:.2f}%")

    # --- Compute metrics on the stitched series per target ---
    per_target_metrics = []  # (node_id, station_id, nse, pbias)
    low_skill = []  # same, but only for nse<0.5
    for idx, node_id in enumerate(target_node_indices):
        sid = node_to_station[int(node_id)]
        obs = label_cont[idx, :]
        pred = pred_cont[idx, :]

        nse_i = utils.compute_nse(obs, pred)
        rmse_i = utils.compute_nrmse(obs, pred)
        mae_i = utils.compute_nmae(obs, pred)
        mape_i = utils.compute_mape(obs, pred)
        kge_i = utils.compute_kge(obs, pred)
        pbias_i = utils.compute_pbias(obs, pred)

        per_target_metrics.append(
            (node_id.item(), sid, nse_i, rmse_i, mae_i, mape_i, kge_i, pbias_i)
        )

        if nse_i < 0.5:
            low_skill.append((node_id.item(), sid, nse_i, pbias_i))

    # 3) Print per-target table
    print("\n=== Per-target metrics (stitched series) ===")
    print(
        f"{'Station':>8s} {'Node':>6s} {'NSE':>6s} {'RMSE':>6s} {'MAE':>6s} {'MAPE%':>7s} {'KGE':>6s} {'PBIAS%':>7s}"
    )
    for (
        node_id,
        sid,
        nse_i,
        rmse_i,
        mae_i,
        mape_i,
        kge_i,
        pbias_i,
    ) in per_target_metrics:
        print(
            f"{sid:8d} {node_id:6d} "
            f"{nse_i:6.3f} {rmse_i:6.3f} {mae_i:6.3f} "
            f"{mape_i:7.2f} {kge_i:6.3f} {pbias_i:7.2f}"
        )

    if low_skill:
        print("\nLow-skill stations (NSE < 0.5):")
        for node_id, sid, nse_i, pbias_i in low_skill:
            print(
                f"  Station {sid}: NSE={nse_i:.3f}, PBIAS={pbias_i:.2f}%, Node ID={node_id}, RMSE={rmse_i:.3f}, MAE={mae_i:.3f}, MAPE%={mape_i:.2f}%, KGE={kge_i:.3f}"
            )

    # investigate_low_skill_targets(low_skill, label_cont, pred_cont)

    # --- optional CSV ---
    base, _ = os.path.splitext(checkpoint_path)
    csv_path = base + "_per_target_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "node_id",
                "station_id",
                "nse",
                "rmse",
                "mae",
                "mape",
                "kge",
                "pbias_percent",
            ]
        )
        writer.writerows(per_target_metrics)
    print(f"\nSaved per-target metrics to {csv_path}")

    # --- Create a scatter plot using the stitched data ---
    n_targets = len(per_target_metrics)
    # choose how many columns you want (up to, say, 6)
    ncols = min(6, n_targets)
    nrows = math.ceil(n_targets / ncols)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 4, nrows * 4), squeeze=False
    )
    axes = axes.flatten()
    for idx, (node_id, sid, *_) in enumerate(per_target_metrics):
        ax = axes[idx]
        obs = label_cont[idx, :]
        pred = pred_cont[idx, :]
        # recompute for title
        nse_i = utils.compute_nse(obs, pred)
        r2_i = (
            np.corrcoef(obs, pred)[0, 1] ** 2
            if np.std(obs) > 0 and np.std(pred) > 0
            else np.nan
        )

        ax = axes[idx]
        ax.scatter(obs, pred, s=4, alpha=0.8)
        mn, mx = min(obs.min(), pred.min()), max(obs.max(), pred.max())
        ax.plot([mn, mx], [mn, mx], "r--", label="Ideal")
        ax.set_title(f"Station {sid}\nNSE {nse_i:.2f}, R² {r2_i:.2f}", fontsize=10)
        ax.set_xlabel("Obs")
        ax.set_ylabel("Pred")
        ax.legend(fontsize="small")

    # remove any unused axes
    for ax in axes[n_targets:]:
        fig.delaxes(ax)

    plt.tight_layout()
    plt.savefig(
        csv_path.replace("_per_target_metrics.csv", "_scatter_stitched.png"), dpi=300
    )

    # -- Seasonal time-series: one panel per station
    first_year = int(params["year_end"]) - test_seasons + 1
    cursor = 0
    for season_idx in range(test_seasons):
        T_s = label_len_lst[season_idx]  # true label length for this season
        year = first_year + season_idx

        start = cursor
        end = cursor + T_s
        cursor = end

        # x-axis: season calendar shifted by +I hours to align with labels
        season_start_utc = pd.Timestamp(
            year=year, month=int(params["month_start"]), day=1, tz="UTC"
        ) + pd.Timedelta(hours=I)

        times = pd.date_range(
            start=season_start_utc, periods=T_s, freq="h", tz="UTC"
        ).tz_localize(
            None
        )  # optional: make the tick labels naive
        # collect all station-wise NSEs for THIS season
        this_season_nses = []
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(ncols * 4, nrows * 4), squeeze=False, sharex=True
        )
        axes = axes.flatten()

        for idx, (_, sid, *_) in enumerate(per_target_metrics):
            obs_season = label_cont[idx, start:end]
            pred_season = pred_cont[idx, start:end]
            # seasonal NSE/R²
            nse_s = utils.compute_nse(obs_season, pred_season)
            r2_s = (
                np.corrcoef(obs_season, pred_season)[0, 1] ** 2
                if np.std(obs_season) > 0 and np.std(pred_season) > 0
                else np.nan
            )
            # append this station's NSE to the "per-year" list
            this_season_nses.append(nse_s)
            ax = axes[idx]
            ax.plot(times, obs_season, label="Obs", color="blue")
            ax.plot(times, pred_season, label="Pred", linestyle="--", color="green")
            ax.set_title(
                f"Station {sid}\nSeason NSE {nse_s:.2f}, R² {r2_s:.2f}", fontsize=10
            )
            ax.set_xlabel("Time")
            ax.set_ylabel("Discharge")
            ax.legend(fontsize="small")
            ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%m/%d"))

            seasonal_records.append(
                {"station_id": sid, "year": year, "seasonal_nse": nse_s}
            )

        for ax_unused in axes[n_targets:]:
            fig.delaxes(ax_unused)

        plt.tight_layout()
        fname = csv_path.replace(
            "_per_target_metrics.csv", f"_timeseries_test_{year}_stitched.png"
        )
        plt.savefig(fname, dpi=300)
        print(f"Saved seasonal plot for {year}: {fname}")
        # now add the list of NSEs for this year into seasonal_nses
        seasonal_nses.append(this_season_nses)

    years = [first_year + i for i in range(test_seasons)]  # e.g. [2017, 2018]
    station_ids_ordered = [sid for (_, sid, *_) in per_target_metrics]
    n_targets = len(station_ids_ordered)

    # Convert to a NumPy array of shape (test_seasons, n_targets)
    arr = np.array(seasonal_nses)  # shape (2, n_targets)

    # Replace any negative values with 0 so they won’t draw below the x-axis
    vals0 = np.where(arr[0] >= 0, arr[0], 0.0)
    vals1 = np.where(arr[1] >= 0, arr[1], 0.0)
    bottom = 0
    if args.basin_name == "cedar-river-basin":
        fig_height = 8.0
        bottom = 0.4
    elif args.basin_name == "desmoines-river-basin":
        fig_height = 9.0
        bottom = 0.0
    else:
        raise ValueError(f"Unknown basin name: {args.basin_name}")

    fig, ax = plt.subplots(figsize=(n_targets * 0.6 + 2, fig_height))
    x = np.arange(n_targets)
    width = 0.35

    # Plot only the non-negative heights
    bars1 = ax.bar(x - width / 2, vals0, width, label=str(years[0]))
    bars2 = ax.bar(x + width / 2, vals1, width, label=str(years[1]))

    ax.set_xlabel("Station IFC ID", fontsize=13)
    ax.set_ylabel("NSE", fontsize=13)
    ax.set_title(f"Per-Station NSE for {years[0]} vs {years[1]}", fontsize=16)

    # Annotate each bar only if the original NSE was >= 0
    offset = 0.02
    for i in range(n_targets):
        # year0
        n = arr[0][i]
        if n >= 0:
            y_pos = vals0[i] + offset if n >= bottom else bottom + offset
            ax.text(
                x[i] - width / 2,
                y_pos,
                f"{n:.2f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=12,
                clip_on=False,
            )
        # year1
        n = arr[1][i]
        if n >= 0:
            y_pos = vals1[i] + offset if n >= bottom else bottom + offset
            ax.text(
                x[i] + width / 2,
                y_pos,
                f"{n:.2f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=12,
                clip_on=False,
            )

    ax.set_ylim(bottom, 1.05)
    ax.tick_params(axis="y", labelsize=12)
    # ax.set_ylim(0.4, 1.05)

    # Compact, two-column legend
    ax.legend(
        handles=[bars1, bars2],
        labels=[str(years[0]), str(years[1])],
        title="Year",
        title_fontsize=11,
        ncol=2,
        fontsize=10,
        loc="lower left",
        frameon=True,
        framealpha=0.9,
        edgecolor="black",
    )

    # Trim extra white margins
    plt.tight_layout(pad=0)
    outname = checkpoint_path.replace(".pt", "_nse_per_year.png")
    os.makedirs(os.path.dirname(outname), exist_ok=True)
    fig.savefig(outname, dpi=500, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"Saved per-station-per-year NSE bar plot → {outname}")

    base, _ = os.path.splitext(checkpoint_path)
    seasonal_csv = base + "_seasonal_nse.csv"
    pd.DataFrame(seasonal_records).to_csv(seasonal_csv, index=False)
    print(f"Saved seasonal NSE per station to {seasonal_csv!r}")
    return avg_loss, nse_all


def evaluate(model, graph, loader, target_node_indices, device):
    model.eval()

    # ------ FIRST PASS: gather all labels to compute their global mean for NSE ------
    all_targets = []
    with torch.no_grad():
        for batch_inputs, batch_future_precip, batch_labels in loader:
            all_targets.append(
                batch_labels.to(device)
            )  # shape [batch, output_steps, #targets]

    all_targets = torch.cat(all_targets, dim=0).reshape(-1)
    global_sum = all_targets.sum()
    global_count = torch.tensor(all_targets.numel(), device=device, dtype=torch.float)

    dist.all_reduce(global_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
    global_mean = global_sum / global_count

    # ------ SECOND PASS: compute SSE, SST, and also track total MSE ------
    sse = torch.tensor(0.0, device=device)
    sst = torch.tensor(0.0, device=device)
    sum_diff = torch.tensor(
        0.0, device=device
    )  # Sum of (observed - predicted) for PBIAS
    count_agg = torch.tensor(0.0, device=device)  # count how many elements we processed

    with torch.no_grad():
        for batch_inputs, batch_future_precip, batch_labels in loader:
            batch_inputs = batch_inputs.permute(0, 3, 1, 2).to(device)
            batch_future_precip = batch_future_precip.permute(0, 3, 1, 2).to(device)
            batch_labels = batch_labels.to(device)

            # forward pass
            if params["model"] == "tgcn-hetero":
                preds = model(batch_inputs, batch_future_precip)
            else:
                preds = model(batch_inputs, batch_future_precip, graph)
            preds = preds[:, :, target_node_indices].permute(0, 2, 1)
            # => shape [batch, #targets, output_steps]

            # flatten predictions and labels
            preds_flat = preds.reshape(-1)
            labels_flat = batch_labels.reshape(-1)

            # SSE for MSE
            diff = labels_flat - preds_flat
            sse_batch = (diff * diff).sum()  # sum of squared errors for this batch
            sse += sse_batch

            # For PBIAS calculation: sum of differences
            sum_diff += diff.sum()

            # also accumulate how many elements we have in this batch
            count_agg += preds_flat.shape[0]

            # for NSE
            diff_mean = labels_flat - global_mean
            sst_batch = (diff_mean * diff_mean).sum()
            sst += sst_batch

    # reduce across ranks
    dist.all_reduce(sse, op=dist.ReduceOp.SUM)
    dist.all_reduce(sst, op=dist.ReduceOp.SUM)
    dist.all_reduce(count_agg, op=dist.ReduceOp.SUM)
    dist.all_reduce(sum_diff, op=dist.ReduceOp.SUM)  # Reduce the sum of differences

    # ------ Compute average MSE (val_loss) ------
    if count_agg > 0:
        val_loss = sse / count_agg  # MSE
    else:
        val_loss = torch.tensor(float("nan"), device=device)

    # ------ Compute global NSE ------
    nse_global = (
        1.0 - sse / sst if sst > 0 else torch.tensor(float("nan"), device=device)
    )

    # ------ Compute PBIAS ------
    pbias_global = (
        100.0 * sum_diff / global_sum
        if global_sum > 0
        else torch.tensor(float("nan"), device=device)
    )

    return val_loss.item(), nse_global.item(), pbias_global.item()


def plot_horizon_nse_per_target(
    all_preds, all_labels, station_labels, save_fig=None, save_data=None
):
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
    p = all_preds.cpu().numpy() if hasattr(all_preds, "cpu") else np.asarray(all_preds)
    y = (
        all_labels.cpu().numpy()
        if hasattr(all_labels, "cpu")
        else np.asarray(all_labels)
    )

    N, n_targets, O = p.shape
    hours = np.arange(1, O + 1)

    # compute per-target, per-horizon NSE
    nse = np.zeros((n_targets, O), dtype=float)
    for t in range(n_targets):
        for h in range(O):
            yt = y[:, t, h].ravel()
            yp = p[:, t, h].ravel()
            sse = np.sum((yt - yp) ** 2)
            sst = np.sum((yt - yt.mean()) ** 2)
            nse[t, h] = 1 - sse / sst if sst > 0 else np.nan

    # optionally save data
    if save_data:
        df = pd.DataFrame(nse.T, index=hours, columns=station_labels)
        df.index.name = "hour"
        df.to_csv(save_data)
        print(f"Saved per-target horizon-NSE to {save_data!r}")

    # plot
    plt.figure(figsize=(15, 6))
    markers = ["o", "s", "^", "D", "v", "<", ">", "P", "X", "*"]  # cycle through
    linestyles = ["-", "--", "-.", ":"]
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
    plt.legend(title="Station ID", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved figure to {save_fig!r}")

    plt.show()
    return nse


def plot_horizon_nse(all_preds, all_labels, save_fig=None, save_data=None):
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

    O = p.shape[2]  # number of forecast hours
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
    attn,
    graph,
    target_node_indices,
    max_cols=4,
    figsize_per_plot=(4, 4),
    filename="catchment_attention_heads.png",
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
    catch_mask = graph.edata["edge_type"] == 1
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
        station_labels = [str(node_to_station[int(nid)]) for nid in target_nodes]
    else:
        station_labels = [str(nid) for nid in target_nodes]

    # Layout
    cols = min(num_heads, max_cols)
    rows = int(np.ceil(num_heads / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(cols * figsize_per_plot[0], rows * figsize_per_plot[1]),
        squeeze=False,
    )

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
            cmap="viridis",
            vmax=A.max(),
            cbar_kws={"label": f"Head {h}"},
            xticklabels=False,
            yticklabels=False,
        )
        # set customized tick labels
        centers = np.arange(num_targets) + 0.5
        ax.set_xticks(centers)
        ax.set_yticks(centers)

        ax.set_xticklabels(station_labels, rotation=90, fontsize="small")
        ax.set_yticklabels(station_labels, rotation=0, fontsize="small")

        ax.set_xlim(0, num_targets)
        ax.set_ylim(num_targets, 0)

        ax.set_xlabel("Target station (dst)")
        ax.set_ylabel("Target station (src)")
        ax.set_title(f"Head {h}")

    # remove unused axes
    for idx in range(num_heads, rows * cols):
        r, c = divmod(idx, cols)
        fig.delaxes(axes[r][c])

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig)
    print(f"Saved target-only attention heatmaps for {num_heads} heads to {filename}")


if __name__ == "__main__":
    print("Starting the main in dist_train.py")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--graph_dir", type=str, help="Path to the graph file"
    )  # eg., /work/LAS/jannesar-lab/hydro/HydrologyGNN/ahakimi/HydroGNN/data/cedar-river-basin/graph-with-catchment-relationship_perlmutter/cedar-river-basin_graph_2012_2018_months_5-9_catchment_edges.dgl
    parser.add_argument(
        "--checkpoint_dir", type=str, help="Path to save the checkpoint"
    )  # eg., /work/LAS/jannesar-lab/hydro/HydrologyGNN/HydroGNN/checkpoints_without-catchment-relationship
    parser.add_argument("--launcher", type=str, required=True, choices=["slurm", "pbs"])
    parser.add_argument(
        "--mode", type=str, required=True, choices=["train", "evaluate"]
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=False,
        help="Path to checkpoint (required for evaluation)",
    )
    parser.add_argument(
        "--catchment_relationship",
        action="store_true",
        help="Use catchment relationship in the graph",
    )
    parser.add_argument(
        "--target_only",
        action="store_true",
        help="Use the carved target-nodes-only graph",
    )
    parser.add_argument(
        "--use_distance", action="store_true", help="Use distance as edge type"
    )
    parser.add_argument(
        "--model",
        choices=[
            "hydronet",
            "gcrnn",
            "stgcn",
            "stgcnwave",
            "tgcn",
            "tgcn-hetero",
            "tgcn-hetero-tt",
            "rgcn",
            "dcrnn",
            "graphwavenet",
            "hydrotransformer",
        ],
        default="hydronet",
        help="Which architecture to run (baseline vs. HydroNet)",
    )
    # new flags for your hyper‑parameters:
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--tgcn_hidden_size",
        type=int,
        default=32,
        help="hidden size for the TGCN baseline",
    )
    parser.add_argument(
        "--cluster_attention",
        action="store_true",
        help="Run k-means on the per-target temporal-attention vectors",
    )
    parser.add_argument(
        "--n_clusters",
        type=int,
        default=3,
        help="Number of clusters for attention patterns",
    )
    parser.add_argument(
        "--sensitivity_analysis",
        action="store_true",
        help="Run k-means on the per-target temporal-attention vectors",
    )
    parser.add_argument(
        "--noise_std",
        type=float,
        default=0.1,
        help="Standard deviation of Gaussian noise to add to inputs",
    )
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument(
        "--conv_type", type=str, default="gat", choices=["gcn", "cheb", "gat"]
    )
    parser.add_argument("--input_steps", type=int, default=72)
    parser.add_argument("--hops", type=int, default=1)
    parser.add_argument("--output_steps", type=int, default=12)
    parser.add_argument("--control_str", type=str, default="TTSS")
    parser.add_argument("--optimizer", type=str, default="adamw")
    parser.add_argument("--scheduler", type=str, default="plateau")
    parser.add_argument("--lr_weight_decay", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler_patience", type=int, default=5)
    parser.add_argument("--lr_scheduler_factor", type=float, default=0.5)
    parser.add_argument("--rmsprop_step_size", type=float, default=0.5)
    parser.add_argument("--rmsprop_gamma", type=float, default=0.7)
    parser.add_argument(
        "--hidden_channels", type=int, nargs="+", default=[2, 16, 32, 32, 16, 32]
    )
    parser.add_argument("--train_seasons", type=int, default=4)
    parser.add_argument("--val_seasons", type=int, default=1)
    parser.add_argument("--test_seasons", type=int, default=2)
    parser.add_argument("--criterion", type=str, default="mse")
    parser.add_argument("--year_start", type=int, default=2012)
    parser.add_argument("--year_end", type=int, default=2018)
    parser.add_argument("--month_start", type=int, default=5)
    parser.add_argument("--month_end", type=int, default=9)
    parser.add_argument("--s_heads", type=int, default=2)
    parser.add_argument("--t_heads", type=int, default=2)
    parser.add_argument("--basin_name", type=str, default="cedar-river-basin")
    parser.add_argument(
        "--hidden_channels", type=int, nargs="+", default=[2, 16, 32, 32, 16, 32]
    )
    parser.add_argument("--train_seasons", type=int, default=4)
    parser.add_argument("--val_seasons", type=int, default=1)
    parser.add_argument("--test_seasons", type=int, default=2)
    parser.add_argument("--criterion", type=str, default="mse")
    parser.add_argument("--year_start", type=int, default=2012)
    parser.add_argument("--year_end", type=int, default=2018)
    parser.add_argument("--month_start", type=int, default=5)
    parser.add_argument("--month_end", type=int, default=9)
    parser.add_argument("--s_heads", type=int, default=2)
    parser.add_argument("--t_heads", type=int, default=2)
    parser.add_argument("--basin_name", type=str, default="cedar-river-basin")
    parser.add_argument(
        "--write_test_station_csvs",
        action="store_true",
        help="Write per-station CSVs (discharge, obs, date) for the test split using original hourly dates.",
    )
    args = parser.parse_args()

    # for model rgcn use: lr 0.001 and L1 loss and rmsprop
    if args.model == "tgcn-hetero" or args.model == "tgcn-heterott":
        args.learning_rate = 0.01
        # args.scheduler = "cosine"
        # args.lr_scheduler_patience = 2
        # args.criterion = "L1"
        # args.optimizer = "rmsprop"

    # build your params dict from args:
    params = {
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "input_steps": args.input_steps,
        "output_steps": args.output_steps,
        "control_str": args.control_str,
        "optimizer": args.optimizer,
        "scheduler": args.scheduler,
        "lr_weight_decay": args.lr_weight_decay,
        "lr_scheduler_patience": args.lr_scheduler_patience,
        "lr_scheduler_factor": args.lr_scheduler_factor,
        "rmsprop_step_size": args.rmsprop_step_size,
        "rmsprop_gamma": args.rmsprop_gamma,
        "hidden_channels": args.hidden_channels,
        "train_seasons": args.train_seasons,
        "val_seasons": args.val_seasons,
        "test_seasons": args.test_seasons,
        "criterion": args.criterion,
        "year_start": args.year_start,
        "year_end": args.year_end,
        "month_start": args.month_start,
        "month_end": args.month_end,
        "spatial_heads": args.s_heads,
        "temporal_heads": args.t_heads,
        "basin_name": args.basin_name,
        "tgcn_hidden_size": args.tgcn_hidden_size,
        "hops": args.hops,
        "conv_type": args.conv_type,
    }

    rank, world_size, device, local_rank = init_distributed(args.launcher)
    if rank == 0:
        print("\n##################\nHyperparameters:")
        for key, value in params.items():
            print(f"{key}: {value}")
        print("##################\n")
    # if args.catchment_relationship:
    #     graph_file = f"{args.graph_dir}/{params['basin_name']}_graph_{params['year_start']}_{params['year_end']}_months_{params['month_start']}-{params['month_end']}_catchment_edges.dgl"
    # else:
    #     graph_file = f"{args.graph_dir}/{params['basin_name']}_graph_{params['year_start']}_{params['year_end']}_months_{params['month_start']}-{params['month_end']}.dgl"
    # decide which sub-folder and suffix
    if args.target_only:
        suffix = "_catchment_edges_target_only"
    elif args.catchment_relationship:
        suffix = "_catchment_edges"
    elif args.use_distance:
        suffix = "_distance"
    elif args.catchment_relationship and args.use_distance:
        suffix = "_catchment_edges_distance"
    else:
        suffix = ""
    suffix += "_coordinates"  # to use the new graph with x and y coordinates
    # build the graph filename
    basename = (
        f"{params['basin_name']}_graph_"
        f"{params['year_start']}_{params['year_end']}_months_"
        f"{params['month_start']}-{params['month_end']}{suffix}.dgl"
    )
    graph_file = os.path.join(args.graph_dir, basename)

    # Set random seed for reproducibility
    utils.set_seed(42)

    if args.mode == "train":
        # create checkpoint directory if it doesn't exist
        os.makedirs(args.checkpoint_dir, exist_ok=True)

        # start with the common bits
        filename = f"{params['basin_name']}_{args.model}"

        # only tack on the heads part for models that have a num_heads parameter
        if args.model in ("hydronet",):  # add any other head-based models here
            filename += (
                f"_sheads{params['spatial_heads']}_theads{params['temporal_heads']}"
            )
        if args.model == "tgcn":
            filename += (
                f"_sheads{params['spatial_heads']}_theads{params['temporal_heads']}"
            )

        # now add the rest
        filename += (
            f"_epoch{params['epochs']}"
            f"_lr{params['learning_rate']}"
            f"_patience{params['lr_scheduler_patience']}"
            f"_input{params['input_steps']}"
            f"_output{params['output_steps']}"
            f"_batch{params['batch_size']}"
            f"_control{params['control_str']}"
            f"_y{params['year_start']}_{params['year_end']}"
            f"_m{params['month_start']}-{params['month_end']}.pt"
        )

        checkpoint_path = os.path.join(args.checkpoint_dir, filename)

        print(f"Training model")
        total_time, total_time_minutes, best_val_loss = train_stgcn(
            graph_file,
            checkpoint_path,
            args,
            params,
            device=device,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
        )
        print(f"Evaluating model at {checkpoint_path}")
        if rank == 0:
            best_loss, best_nse = evaluate_best_model(
                graph_file, checkpoint_path, params, device, args
            )
            print(f"\n========== Training Summary ==========")
            print(
                f"Total Training Time: {total_time:.2f} seconds ({total_time_minutes:.2f} minutes)"
            )
            print(f"Final Validation Loss: {best_val_loss:.4f}")
            print(f"Checkpoint saved at: {checkpoint_path}")
            print(f"\n========== Evaluation Summary ==========")
            print(f"Best Test Loss: {best_loss:.4f}, Best Test NSE: {best_nse:.4f}")
            print("======================================\n")
    elif args.mode == "evaluate":
        print(f"Evaluating model at {args.checkpoint}")
        if rank == 0:
            best_loss, best_nse = evaluate_best_model(
                graph_file, args.checkpoint, params, device, args
            )
            print(f"\n========== Evaluation Summary ==========")
            print(f"Best Test Loss: {best_loss:.4f}, Best Test NSE: {best_nse:.4f}")
            print("======================================\n")
