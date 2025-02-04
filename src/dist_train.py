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
        rank = int(os.environ["SLURM_PROCID"])  # Global rank
        local_rank = int(os.environ["SLURM_LOCALID"])  # Local rank on node
    elif scheduler.lower() == "pbs":
        rank = int(os.environ["PMI_RANK"])  # Global rank
        local_rank = int(os.environ["PMI_LOCAL_RANK"])  # Local rank
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler}")
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://", world_size=world_size, rank=rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    print(f"Rank {rank} initialized with world size {world_size} on device {device}.")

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


def standardize_features_and_labels(graph, valid_mask):
    """Standardize node features and discharge labels using z-score normalization,
       while keeping invalid labels (-1) unchanged."""

    # Extract only valid node features & labels
    valid_features = graph.ndata['features'][valid_mask]
    valid_labels = graph.ndata['labels'][valid_mask]

    # Combine valid features & labels for computing mean and std
    combined_data = torch.cat((valid_features.flatten(), valid_labels.flatten()))

    # Compute mean and std only on valid data
    combined_mean = combined_data.mean()
    combined_std = combined_data.std()

    print(f"Standardizing Only Valid Nodes: Mean={combined_mean.item()}, Std={combined_std.item()}")

    # Standardize only valid node features & labels
    graph.ndata['features'][valid_mask] = (valid_features - combined_mean) / combined_std
    graph.ndata['labels'][valid_mask] = (valid_labels - combined_mean) / combined_std

    return graph, combined_mean, combined_std


class SlidingWindowDataset(torch.utils.data.Dataset):
    def __init__(self, node_features, discharge_labels, input_steps, output_steps, target_node_indices):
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
        inputs = self.node_features[:, idx:idx + self.input_steps].permute(1, 0).unsqueeze(-1)
        labels = self.discharge_labels[self.target_node_indices, idx + self.input_steps:idx + self.input_steps + self.output_steps]
        return inputs, labels


def compute_nse(predictions, targets):
    """Compute Nash-Sutcliffe Efficiency (NSE) score."""
    numerator = torch.sum((targets - predictions) ** 2)
    denominator = torch.sum((targets - torch.mean(targets)) ** 2)
    return 1 - (numerator / denominator)

def initialize_dataloader(graph_file, params):
    graph = dgl.load_graphs(graph_file)[0][0].to(device)
    graph = dgl.add_self_loop(graph)

    if rank == 0:
        print("Extracting node features and labels...")
    graph.ndata['features'] = graph.ndata['features'].to(device)
    graph.ndata['labels'] = graph.ndata['labels'].to(device)

    node_features = graph.ndata['features']
    discharge_labels = graph.ndata['labels']

    # Extract indices of valid target nodes BEFORE standardization
    valid_target_mask = (discharge_labels != -1).any(dim=1)  # Boolean mask
    target_node_indices = torch.where(valid_target_mask)[0].to(device)  # Indices of valid nodes

    num_target_nodes = len(target_node_indices)
    if rank == 0:
        print(f"Number of Valid Target Nodes: {num_target_nodes}")

    # Standardize ONLY valid target nodes
    graph, combined_mean, combined_std = standardize_features_and_labels(graph, valid_target_mask)

    if rank == 0:
        print(f"After Standardization: Features Shape: {graph.ndata['features'].shape}, Labels Shape: {graph.ndata['labels'].shape}")

    # Start timing
    start_time = time.time()

    dataset = SlidingWindowDataset(node_features, discharge_labels, params["input_steps"], params["output_steps"], target_node_indices)
    
    train_end = int(len(dataset) * params["train_ratio"])
    val_end = train_end + int(len(dataset) * params["val_ratio"])

    train_indices = list(range(0, train_end))
    val_indices = list(range(train_end, val_end))
    test_indices = list(range(val_end, len(dataset)))

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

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
        raise ValueError(f"Unsupported criterion: {params['criterion']}")

    best_val_loss = float('inf')

    if rank == 0:
        print("Starting training loop...")

    for epoch in range(params["epochs"]):
        train_sampler.set_epoch(epoch)
        model.train()

        for batch_inputs, batch_labels in train_loader:
            batch_inputs = batch_inputs.permute(0, 3, 1, 2).to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            predictions = model(batch_inputs, graph)
            predictions = predictions[:, :, :, target_node_indices].squeeze(1).permute(0, 2, 1)
            loss = criterion(predictions, batch_labels)
            loss.backward()
            optimizer.step()

        # Validate model
        val_loss, val_nse = evaluate(model, graph, val_loader, target_node_indices, criterion, device)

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


def evaluate_best_model(graph, checkpoint_path, params, device):
    """Load the best model and evaluate (rank 0 only, no all_reduce)."""
    if dist.get_rank() != 0:
        return  # Only rank 0 evaluates the best model

    _, _, test_loader, graph, target_node_indices = initialize_dataloader(graph_file, params) # graph is now standardized
    model = STGCN_WAVE(
        c=params["hidden_channels"],
        bw_size=params["input_steps"],
        fw_size=params["output_steps"],
        device=device,
        control_str=params["control_str"]
    ).to(device)

    if params["criterion"].lower() == "mse":
        criterion = nn.MSELoss()
    elif params["criterion"].lower() == "mae":
        criterion = nn.L1Loss()
    else:
        raise ValueError(f"Unsupported criterion: {params['criterion']}")

    print(f"Rank 0: Loading best model from {checkpoint_path}...")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    new_state_dict = {k.replace("module.", ""): v for k, v in checkpoint.items()}  # Fix DDP prefix
    model.load_state_dict(new_state_dict, strict=False)  # Allow missing keys
    model.eval()

    total_loss, total_nse = 0.0, 0.0
    num_batches = 0

    with torch.no_grad():
        for batch_inputs, batch_labels in test_loader:
            batch_inputs = batch_inputs.permute(0, 3, 1, 2).to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            predictions = model(batch_inputs, graph)
            predictions = predictions[:, :, :, target_node_indices].squeeze(1).permute(0, 2, 1)
            loss = criterion(predictions, batch_labels)

            total_loss += loss.item()
            total_nse += compute_nse(predictions, batch_labels).item()
            num_batches += 1

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    avg_nse = total_nse / num_batches if num_batches > 0 else 0.0

    return avg_loss, avg_nse


def evaluate(model, graph, test_loader, target_node_indices, criterion, device):
    """Evaluate model and compute test loss & NSE across all ranks."""
    model.eval()
    total_loss = torch.tensor(0.0, device=device)
    total_nse = torch.tensor(0.0, device=device)
    num_batches = torch.tensor(0, device=device)

    with torch.no_grad():
        for batch_inputs, batch_labels in test_loader:
            batch_inputs = batch_inputs.permute(0, 3, 1, 2)
            batch_inputs = batch_inputs.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            predictions = model(batch_inputs, graph)
            predictions = predictions[:,:, :, target_node_indices].squeeze(1).permute(0, 2, 1)
            loss = criterion(predictions, batch_labels)

            total_loss += loss.item()
            total_nse += compute_nse(predictions, batch_labels).item()
            num_batches += 1

    # Aggregate results across all ranks
    dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_nse, op=dist.ReduceOp.SUM)
    dist.all_reduce(num_batches, op=dist.ReduceOp.SUM)

    # Compute averages after all_reduce
    avg_loss = total_loss.item() / num_batches.item() if num_batches.item() > 0 else 0.0
    avg_nse = total_nse.item() / num_batches.item() if num_batches.item() > 0 else 0.0

    return avg_loss, avg_nse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduler", type=str, required=True, choices=["slurm", "pbs"])
    parser.add_argument("--mode", type=str, required=True, choices=["train", "evaluate"])
    parser.add_argument("--checkpoint", type=str, required=False, help="Path to checkpoint (required for evaluation)")
    args = parser.parse_args()

    # Define hyperparameters dictionary
    params = {
        "epochs": 50,
        "batch_size": 32,
        "learning_rate": 0.001,
        "input_steps": 72,
        "output_steps": 24,
        "control_str": "TSTGT",
        "optimizer": "rmsprop",
        "lr_weight_decay": 1e-4,
        "lr_scheduler_patience": 25,
        "lr_scheduler_factor": 0.5,
        "rmsprop_step_size": 0.5,
        "rmsprop_gamma": 0.7,
        "hidden_channels": [1, 16, 32, 64, 32, 128],
        "train_ratio": 0.8,
        "val_ratio": 0.1,
        "test_ratio": 0.1,
        "criterion": "mse"
    }
    rank, world_size, device, local_rank = init_distributed(args.scheduler)
    graph_file = "data/graph.dgl"

    # Set random seed for reproducibility
    set_seed(42)
    
    if args.mode == "train":
        checkpoint_path = f"checkpoints/stgcnwave_epoch{params['epochs']}_lr{params['learning_rate']}_input{params['input_steps']}_output{params['output_steps']}_batch{params['batch_size']}_control{params['control_str']}.pth"
        print(f"Training model")
        total_time, total_time_minutes, best_val_loss = train_stgcn(graph_file, checkpoint_path, args, params, device=device, rank=rank, world_size=world_size, local_rank=local_rank)
        print(f"Evaluating model at {checkpoint_path}")
        best_loss, best_nse = evaluate_best_model(graph_file, checkpoint_path, params, device)
        if rank == 0:
            print(f"\n========== Training Summary ==========")
            print(f"Total Training Time: {total_time:.2f} seconds ({total_time_minutes:.2f} minutes)")
            print(f"Final Validation Loss: {best_val_loss:.4f}")
            print(f"Checkpoint saved at: {checkpoint_path}")
            print(f"\n========== Evaluation Summary ==========")
            print(f"Best Test Loss: {best_loss:.4f}, Best Test NSE: {best_nse:.4f}")
            print("======================================\n")
    elif args.mode == "evaluate":
        print(f"Evaluating model at {args.checkpoint}")
        best_loss, best_nse = evaluate_best_model(graph_file, args.checkpoint, params, device)
        if rank == 0:
            print(f"\n========== Evaluation Summary ==========")
            print(f"Best Test Loss: {best_loss:.4f}, Best Test NSE: {best_nse:.4f}")
            print("======================================\n")

    
    


    


    
