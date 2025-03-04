import torch
import torch.nn as nn
import torch.optim as optim
import dgl
import numpy as np
import argparse
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from models.stgcnwave import STGCN_WAVE
from torch.utils.data import DataLoader, DistributedSampler, Sampler, random_split
import os
import math
from torch.utils.data import Subset
import time
from torch.utils.data import ConcatDataset
import re
from torch.cuda.amp import autocast, GradScaler

def set_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dgl.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")  

    # Initialize process group only if running distributed
    if world_size > 1:
        dist.init_process_group(backend="nccl" if use_cuda else "gloo", init_method="env://", world_size=world_size, rank=rank)
    
    print(f"Rank {rank} initialized with world size {world_size} on device {device} (CUDA: {use_cuda}).")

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

        indices += indices[:(self.total_size - len(indices))]
        assert len(indices) == self.total_size

        start = self.rank * self.num_samples
        end = start + self.num_samples
        indices = indices[start:end]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples


def standardize_precipitation(graph):
    """
    Applies a log1p transformation followed by min–max scaling to the precipitation data.
    Assumes graph.ndata['features'] contains precipitation for all nodes with shape (num_nodes, timesteps).
    
    Returns:
        graph: The graph with standardized precipitation features.
        min_val: Minimum value of the log-transformed precipitation.
        max_val: Maximum value of the log-transformed precipitation.
    """
    # Extract precipitation data
    precip = graph.ndata['features']  # shape: (num_nodes, timesteps)
    
    # Apply log1p transformation so that 0 remains 0
    precip_log = torch.log1p(precip)
    
    # Compute min and max from the log-transformed data
    min_val = precip_log.min()
    max_val = precip_log.max()
    
    # Avoid division by zero in case all values are equal
    range_val = max_val - min_val
    if range_val == 0:
        scaled_precip = precip_log
    else:
        scaled_precip = (precip_log - min_val) / range_val
    
    # Assign the scaled precipitation back to the graph
    graph.ndata['features'] = scaled_precip
    return graph, min_val, max_val


def standardize_discharge(graph, target_mask, missing_value=-9999):
    """
    Standardize discharge values (labels) for the target nodes, ignoring missing values.
    
    Parameters:
        graph: A DGL graph with node labels in graph.ndata['labels'].
        target_mask: A boolean mask indicating target nodes.
        missing_value: The value representing missing data (default: -9999).
        
    Returns:
        graph: The graph with standardized discharge labels for valid values.
        mean_discharge: Mean of the valid discharge values.
        std_discharge: Standard deviation of the valid discharge values.
    """
    discharge = graph.ndata['labels'][target_mask]
    
    # Create a mask for valid (non-missing) discharge values
    valid_mask = discharge != missing_value
    
    # Compute mean and std only on valid discharge values
    valid_discharge = discharge[valid_mask]
    mean_discharge = valid_discharge.mean()
    std_discharge = valid_discharge.std()
    
    # Standardize valid discharge values, leaving missing values unchanged.
    standardized = torch.where(
        valid_mask,
        (discharge - mean_discharge) / std_discharge,
        torch.tensor(missing_value, dtype=discharge.dtype, device=discharge.device)
    )
    
    # Update the graph's labels for target nodes
    graph.ndata['labels'][target_mask] = standardized
    return graph, mean_discharge, std_discharge

def min_max_normalize(data):
    """
    Apply min-max normalization to a torch tensor.
    
    Parameters:
        data (torch.Tensor): Input tensor.
    
    Returns:
        normalized_data (torch.Tensor): Data scaled to [0, 1].
        min_val (torch.Tensor): Minimum value used for normalization.
        max_val (torch.Tensor): Maximum value used for normalization.
    """
    min_val = data.min()
    max_val = data.max()
    range_val = max_val - min_val
    if range_val == 0:
        normalized_data = data
    else:
        normalized_data = (data - min_val) / range_val
    return normalized_data, min_val, max_val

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
        past_precip = self.node_features[:, idx:idx + self.input_steps].permute(1, 0).unsqueeze(-1)
        past_discharge = self.discharge_labels[self.target_node_indices, idx:idx + self.input_steps].permute(1, 0).unsqueeze(-1)
        future_precip = self.node_features[:, idx + self.input_steps:idx + self.input_steps + self.output_steps].permute(1, 0).unsqueeze(-1)

        # Ensure past_discharge matches precipitation shape
        expanded_discharge = torch.zeros_like(past_precip)  # (input_steps, num_nodes, 1)
        expanded_discharge[:, self.target_node_indices, :] = past_discharge  # Fill only target nodes

        # Concatenate past precipitation & discharge as inputs
        past_inputs = torch.cat([past_precip, expanded_discharge], dim=-1)  # Shape: (input_steps, num_nodes, 2)

        # Labels are future discharge at target nodes
        labels = self.discharge_labels[self.target_node_indices, idx + self.input_steps:idx + self.input_steps + self.output_steps]

        return past_inputs, future_precip, labels  # Shapes: (input_steps, num_nodes, 2), (output_steps, num_nodes, 1), (output_steps, num_target_nodes)


def compute_nse(predictions, targets):
    """Compute Nash-Sutcliffe Efficiency (NSE) score."""
    numerator = torch.sum((targets - predictions) ** 2)
    denominator = torch.sum((targets - torch.mean(targets)) ** 2)
    return 1 - (numerator / denominator)

def weighted_mse_loss(predictions, targets, alpha=10):
    """
    Computes MSE loss but assigns higher weight to discharge variations.
    
    Parameters:
    - predictions: Model output (batch_size, output_steps, 40 target nodes)
    - targets: Ground truth discharge values (batch_size, output_steps, 40 target nodes)
    - alpha: Weight multiplier for significant discharge changes
    
    Returns:
    - Weighted MSE loss
    """
    mse_loss = (predictions - targets) ** 2

    # Compute absolute discharge change over time
    discharge_change = torch.abs(targets[:, 1:] - targets[:, :-1])  # (batch_size, output_steps-1, 40)

    # Compute weight: More weight to time steps where discharge changes significantly
    weights = 1 + alpha * (discharge_change > 0.01).float()  # Threshold ensures focus on significant changes

    # Apply weights (expand weights to match shape of loss tensor)
    weighted_loss = mse_loss[:, 1:] * weights

    return weighted_loss.mean()


def compute_season_boundaries_from_filename(graph_file, total_timesteps):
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
    pattern = r"([A-Za-z0-9_-]+)_graph_(\d{4})_(\d{4})_months_(\d+)-(\d+)\.dgl"
    m = re.match(pattern, basename)
    if not m:
        raise ValueError("Graph file name does not match expected pattern.")
    _, start_year, end_year, start_month, end_month = m.groups()
    start_year = int(start_year)
    end_year = int(end_year)
    num_seasons = end_year - start_year + 1
    season_length = total_timesteps // num_seasons

    boundaries = []
    for i in range(num_seasons):
        start = i * season_length
        # Make sure the final season takes all remaining timesteps
        end = (i + 1) * season_length if i < num_seasons - 1 else total_timesteps
        boundaries.append((start, end))
    return boundaries

def initialize_dataloader(graph_file, params):
    # Load the graph
    graphs = dgl.load_graphs(graph_file)[0]
    graph = graphs[0].to(device)
    graph = dgl.add_self_loop(graph)

    # (Assume node features and labels have been saved in the graph)
    node_features = graph.ndata['features']  # shape: (num_nodes, timesteps)
    discharge_labels = graph.ndata['labels']   # shape: (num_nodes, timesteps)

    valid_target_mask = (discharge_labels != -1).any(dim=1)
    target_node_indices = torch.where(valid_target_mask)[0]
    if rank == 0:
        print(f"Number of Valid Target Nodes: {len(target_node_indices)}")

    # # Standardize the features and labels
    # graph, precip_mean, precip_std = standardize_precipitation(graph)
    # target_mask = (graph.ndata['labels'] != -1)
    # graph, discharge_mean, discharge_std = standardize_discharge(graph, target_mask)
    # node_features = graph.ndata['features']
    # discharge_labels = graph.ndata['labels']

    # Apply min-max normalization separately to features and labels
    normalized_precipitation, precip_min, precip_max = min_max_normalize(node_features, log_transform=True, replace_neg_with_zero=True)
    normalized_discharge, discharge_min, discharge_max = min_max_normalize(discharge_labels, log_transform=True, replace_neg_with_zero=True)

    # Overwrite the original data with normalized values
    graph.ndata['features'] = normalized_precipitation
    graph.ndata['labels'] = normalized_discharge
    node_features = normalized_precipitation
    discharge_labels = normalized_discharge

    del normalized_discharge, normalized_precipitation

    if rank == 0:
        print(f"After Standardization: Features Shape: {node_features.shape}, Labels Shape: {discharge_labels.shape}")
        # Distribution of features and labels
        print(f"Features: Min: {node_features.min():.4f}, Max: {node_features.max():.4f}, Mean: {node_features.mean():.4f}, Std: {node_features.std():.4f}")
        print(f"Labels: Min: {discharge_labels.min():.4f}, Max: {discharge_labels.max():.4f}, Mean: {discharge_labels.mean():.4f}, Std: {discharge_labels.std():.4f}")

    # print(f"Rank {rank}: {self.debug_data_statistics(node_features, 'Features'), self.debug_data_statistics(discharge_labels, 'Labels')}")
    # --- Compute seasonal boundaries from the graph file name ---
    total_timesteps = node_features.shape[1]
    season_boundaries = compute_season_boundaries_from_filename(graph_file, total_timesteps)
    print("Season boundaries computed:", season_boundaries)
    # --------------------------------------------------------------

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
            raise ValueError(f"Total number of seasons ({total_seasons}) does not match the sum of splits ({train_count + val_count + test_count}).")
        
        # Assuming chronological order: oldest seasons for training, then validation, then test.
        train_seasons = seasonal_datasets[:train_count]
        val_seasons = seasonal_datasets[train_count:train_count + val_count]
        if params["test_seasons"] == 0: # if no test seasons specified, reuse validation seasons
            test_seasons = val_seasons
        else:
            test_seasons = seasonal_datasets[train_count + val_count:]
        
        train_dataset = ConcatDataset(train_seasons)
        val_dataset = ConcatDataset(val_seasons)
        test_dataset = ConcatDataset(test_seasons)

        print(f"Train Dataset: {len(train_dataset)} samples, Val Dataset: {len(val_dataset)} samples, Test Dataset: {len(test_dataset)} samples")
    else:
        raise ValueError("Season boundaries not found.")

    # --- Create Distributed Samplers and DataLoaders ---
    train_sampler = SequentialDistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
    val_sampler = SequentialDistributedSampler(val_dataset, num_replicas=world_size, rank=rank)
    test_sampler = SequentialDistributedSampler(test_dataset, num_replicas=world_size, rank=rank)

    train_loader = DataLoader(train_dataset, batch_size=params["batch_size"], sampler=train_sampler, num_workers=1, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=params["batch_size"], sampler=val_sampler, num_workers=1, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=params["batch_size"], sampler=test_sampler, num_workers=1, pin_memory=True)

    return train_loader, val_loader, test_loader, graph, target_node_indices, train_sampler



def train_stgcn(graph_file, checkpoint_path, args, params, device, rank, world_size, local_rank):
    """Train the STGCN model using distributed training."""

    if rank == 0:
        print("\n##################\nHyperparameters:")
        for key, value in params.items():
            print(f"{key}: {value}")
        print("##################\n")

    if rank == 0:
        print("Loading graph...")
    
    train_loader, val_loader, test_loader, graph, target_node_indices, train_sampler = initialize_dataloader(graph_file, params) # graph is now standardized

    if rank == 0:
        print(f"Initializing model on device {device}...")

    model = STGCN_WAVE(
        c=params["hidden_channels"],
        bw_size=params["input_steps"],
        fw_size=params["output_steps"],
        num_heads=params["num_heads"],
        device=device,
        control_str=params["control_str"]
    ).to(device)

    model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None, find_unused_parameters=True)

    if params["optimizer"].lower() == "adam":
        optimizer = optim.Adam(model.parameters(), lr=params["learning_rate"], weight_decay=params["lr_weight_decay"])
    elif params["optimizer"].lower() == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=params["learning_rate"], weight_decay=params["lr_weight_decay"])
    elif params["optimizer"].lower() == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["lr_weight_decay"])
    elif params["optimizer"].lower() == "rmsprop":
        optimizer = optim.RMSprop(model.parameters(), lr=params["learning_rate"], alpha=params["rmsprop_step_size"], eps=params["rmsprop_gamma"])
    else:
        raise ValueError(f"Unsupported optimizer: {params['optimizer']}")
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=params["lr_scheduler_factor"], patience=params["lr_scheduler_patience"], verbose=True)
    if params["criterion"].lower() == "mse":
        criterion = nn.MSELoss()
    elif params["criterion"].lower() == "mae":
        criterion = nn.L1Loss()
    else:
        pass

    best_val_loss = float('inf')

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
            batch_inputs = batch_inputs.permute(0, 3, 1, 2).to(device, non_blocking=True) # (batch_size, n_channels, input_steps, num_nodes)
            # print(f"Rank {rank}: Batch Inputs Shape: {batch_inputs.shape}")
            batch_future_precip = batch_future_precip.permute(0, 3, 1, 2).to(device, non_blocking=True) 
            # print(f"Rank {rank}: Batch Future Precip Shape: {batch_future_precip.shape}")
            batch_labels = batch_labels.to(device, non_blocking=True)
            # print(f"Rank {rank}: Batch Labels Shape: {batch_labels.shape}")

            optimizer.zero_grad()
            with autocast():
                predictions = model(batch_inputs, batch_future_precip, graph)
                # print(f"Rank {rank}: Predictions Shape: {predictions.shape}")
                predictions = predictions[:, :, target_node_indices].permute(0, 2, 1)
                if params["criterion"].lower() == "weighted_mse":
                    loss = weighted_mse_loss(predictions, batch_labels)
                else:
                    loss = criterion(predictions, batch_labels)
            # Backward pass using GradScaler for mixed precision
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        # Validate model
        val_loss, val_nse = evaluate(model, graph, val_loader, target_node_indices, device)

        # Save best model
        if rank == 0 and val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.module.state_dict(), checkpoint_path)
            print(f"Rank {rank}: New Best Model Saved at Epoch {epoch+1} with Validation Loss: {val_loss:.4f} and NSE: {val_nse:.4f}")

        scheduler.step(val_loss)
        print(f"Rank {rank}: Epoch {epoch+1}/{params['epochs']} - Train Loss: {loss.item():.4f}, Validation Loss: {val_loss:.4f}, NSE: {val_nse:.4f}")

    # End timing
    total_time = time.time() - start_time
    total_time_minutes = total_time / 60

    dist.destroy_process_group()
    return total_time, total_time_minutes, best_val_loss

def evaluate_best_model(graph_file, checkpoint_path, params, device):
    """Load the best model and evaluate on the test set (rank 0 only)."""
    # 1) Initialize data (test_loader, graph, etc.)
    _, _, test_loader, graph, target_node_indices, _ = initialize_dataloader(graph_file, params)
    model = STGCN_WAVE(
        c=params["hidden_channels"],
        bw_size=params["input_steps"],
        fw_size=params["output_steps"],
        num_heads=params["num_heads"],
        device=device,
        control_str=params["control_str"]
    ).to(device)

    # 2) Load checkpoint
    print(f"Rank 0: Loading best model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    new_state_dict = {k.replace("module.", ""): v for k, v in checkpoint.items()}
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()

    # 3) Choose loss criterion (e.g., MSE)
    if params["criterion"].lower() == "mse":
        criterion = nn.MSELoss(reduction='none')  # 'none' so we can accumulate manually
    elif params["criterion"].lower() == "mae":
        criterion = nn.L1Loss(reduction='none')
    else:
        raise ValueError(f"Unsupported criterion: {params['criterion']}")

    # We'll accumulate all predictions & labels for correct global NSE
    all_preds = []
    all_labels = []

    # We'll also track total MSE loss properly
    total_loss = 0.0
    total_count = 0

    with torch.no_grad():
        for batch_inputs, batch_future_precip, batch_labels in test_loader: 
            batch_inputs = batch_inputs.permute(0, 3, 1, 2).to(device, non_blocking=True) # (batch_size, input_steps, num_nodes, num_features)
            batch_future_precip = batch_future_precip.permute(0, 3, 1, 2).to(device, non_blocking=True) 
            batch_labels = batch_labels.to(device, non_blocking=True)

            # Forward pass
            predictions = model(batch_inputs, batch_future_precip, graph)
            # predictions shape: (batch, 1, input_steps, all_nodes)
            # we only keep the target_node_indices => shape: (batch, 1, input_steps, #targets)
            predictions = predictions[:, :, target_node_indices].permute(0, 2, 1)
            # => (batch, #targets, output_steps)

            # For MSE/MAE, compute per-sample or per-element, sum or mean across batch
            batch_loss = criterion(predictions, batch_labels)  # shape (batch, #targets, output_steps)
            # We'll do an elementwise average:
            batch_loss_val = batch_loss.mean().item()

            # Accumulate total loss
            bs = batch_labels.size(0)
            total_loss += batch_loss_val * bs
            total_count += bs

            # Store predictions & labels for global NSE
            all_preds.append(predictions.cpu())
            all_labels.append(batch_labels.cpu())

    # 4) Compute average loss across all samples
    avg_loss = total_loss / total_count if total_count > 0 else 0.0

    # 5) Compute global NSE: flatten all predictions & labels
    all_preds = torch.cat(all_preds, dim=0).reshape(-1)
    all_labels = torch.cat(all_labels, dim=0).reshape(-1)

    # SSE
    sse = ((all_labels - all_preds)**2).sum()
    # SST
    sst = ((all_labels - all_labels.mean())**2).sum()
    if sst > 0:
        nse = 1 - sse / sst
    else:
        nse = float('nan')

    return avg_loss, nse.item()

def debug_data_statistics(data, name="Data"):
    data_np = data.cpu().numpy()
    print(f"{name} shape: {data_np.shape}")
    print(f"{name} min: {data_np.min():.4f}, max: {data_np.max():.4f}")
    print(f"{name} mean: {data_np.mean():.4f}, std: {data_np.std():.4f}")

def evaluate(model, graph, loader, target_node_indices, device):
    model.eval()

    # ------ FIRST PASS: gather all labels to compute their global mean for NSE ------
    all_targets = []
    with torch.no_grad():
        for batch_inputs, batch_future_precip, batch_labels in loader:
            all_targets.append(batch_labels.to(device))  # shape [batch, output_steps, #targets]

    all_targets = torch.cat(all_targets, dim=0).reshape(-1)
    global_sum = all_targets.sum()
    global_count = torch.tensor(all_targets.numel(), device=device, dtype=torch.float)

    dist.all_reduce(global_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
    global_mean = global_sum / global_count

    # ------ SECOND PASS: compute SSE, SST, and also track total MSE ------
    sse = torch.tensor(0.0, device=device)
    sst = torch.tensor(0.0, device=device)
    count_agg = torch.tensor(0.0, device=device)  # count how many elements we processed

    with torch.no_grad():
        for batch_inputs, batch_future_precip, batch_labels in loader:
            batch_inputs = batch_inputs.permute(0, 3, 1, 2).to(device)
            batch_future_precip = batch_future_precip.permute(0, 3, 1, 2).to(device)
            batch_labels = batch_labels.to(device)

            # forward pass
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

    # ------ Compute average MSE (val_loss) ------
    if count_agg > 0:
        val_loss = sse / count_agg  # MSE
    else:
        val_loss = torch.tensor(float('nan'), device=device)

    # ------ Compute global NSE ------
    nse_global = 1.0 - sse / sst if sst > 0 else torch.tensor(float('nan'), device=device)

    return val_loss.item(), nse_global.item()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduler", type=str, required=True, choices=["slurm", "pbs"])
    parser.add_argument("--mode", type=str, required=True, choices=["train", "evaluate"])
    parser.add_argument("--checkpoint", type=str, required=False, help="Path to checkpoint (required for evaluation)")
    args = parser.parse_args()

    # Define hyperparameters dictionary
    params = {
        "epochs": 10,
        "batch_size": 8,
        "learning_rate": 0.001,
        "input_steps": 72,
        "output_steps": 12,
        "control_str": "TTSS",
        "optimizer": "adamw",
        "lr_weight_decay": 1e-4,
        "lr_scheduler_patience": 5,
        "lr_scheduler_factor": 0.5,
        "rmsprop_step_size": 0.5,
        "rmsprop_gamma": 0.7,
        "hidden_channels": [2, 16, 32, 32, 16, 32],
        "train_seasons": 4,
        "val_seasons": 1,
        "test_seasons": 2,
        "criterion": "mse",
        "year_start": 2012,
        "year_end": 2018,
        "month_start": 5,
        "month_end": 9,
        "num_heads": 4,
        "basin_name": 'cedar-river-basin'
    }
    
    rank, world_size, device, local_rank = init_distributed(args.scheduler)
    graph_file = f"data/{params['basin_name']}/{params['basin_name']}_graph_{params['year_start']}_{params['year_end']}_months_{params['month_start']}-{params['month_end']}.dgl"

    # Set random seed for reproducibility
    set_seed(42)
    
    if args.mode == "train":
        checkpoint_path = f"checkpoints/{params['basin_name']}_stgcnwave_heads{params['num_heads']}_epoch{params['epochs']}_lr{params['learning_rate']}_patience{params['lr_scheduler_patience']}_input{params['input_steps']}_output{params['output_steps']}_batch{params['batch_size']}_control{params['control_str']}_y{params['year_start']}_{params['year_end']}_m{params['month_start']}-{params['month_end']}.pt"
        print(f"Training model")
        total_time, total_time_minutes, best_val_loss = train_stgcn(graph_file, checkpoint_path, args, params, device=device, rank=rank, world_size=world_size, local_rank=local_rank)
        print(f"Evaluating model at {checkpoint_path}")
        if rank == 0:
            best_loss, best_nse = evaluate_best_model(graph_file, checkpoint_path, params, device)
            print(f"\n========== Training Summary ==========")
            print(f"Total Training Time: {total_time:.2f} seconds ({total_time_minutes:.2f} minutes)")
            print(f"Final Validation Loss: {best_val_loss:.4f}")
            print(f"Checkpoint saved at: {checkpoint_path}")
            print(f"\n========== Evaluation Summary ==========")
            print(f"Best Test Loss: {best_loss:.4f}, Best Test NSE: {best_nse:.4f}")
            print("======================================\n")
    elif args.mode == "evaluate":
        print(f"Evaluating model at {args.checkpoint}")
        if rank == 0:
            best_loss, best_nse = evaluate_best_model(graph_file, args.checkpoint, params, device)
            print(f"\n========== Evaluation Summary ==========")
            print(f"Best Test Loss: {best_loss:.4f}, Best Test NSE: {best_nse:.4f}")
            print("======================================\n")

    
    


    


    
