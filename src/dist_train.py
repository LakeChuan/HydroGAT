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

def init_distributed():
    """Initialize the distributed environment and set the device accordingly."""
    rank = int(os.environ["PMI_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["PMI_LOCAL_RANK"])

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

def train_stgcn(graph_file, epochs, batch_size, learning_rate, input_steps, output_steps, checkpoint_path, control_str):
    rank, world_size, device, local_rank = init_distributed()
    if rank == 0:
        print("Loading graph...")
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
    print(f"Number of Valid Target Nodes: {num_target_nodes}")  # Should match expected count (40)

    # Standardize ONLY valid target nodes
    graph, combined_mean, combined_std = standardize_features_and_labels(graph, valid_target_mask)

    # Check post-standardization
    print(f"After Standardization: Features Shape: {graph.ndata['features'].shape}, Labels Shape: {graph.ndata['labels'].shape}")
    

    dataset = SlidingWindowDataset(node_features, discharge_labels, input_steps, output_steps, target_node_indices)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    train_sampler = SequentialDistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
    test_sampler = SequentialDistributedSampler(test_dataset, num_replicas=world_size, rank=rank)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, num_workers=1, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, sampler=test_sampler, num_workers=1, pin_memory=True)

    if rank == 0:
        print(f"Initializing model on device {device}...")
    
    hidden_channels = [1, 16, 32, 64, 32, 128]

    model = STGCN_WAVE(
        c=hidden_channels,
        bw_size=input_steps,  # Number of past time steps (48)
        fw_size=output_steps,  # Number of future time steps (12)
        device=device,
        control_str=control_str
    ).to(device)

    # Fix DDP model setup
    model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None, find_unused_parameters=True)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.MSELoss()

    if rank == 0:
        print("Starting training loop...")

    for epoch in range(epochs):
        train_sampler.set_epoch(epoch)
        model.train()

        for batch_inputs, batch_labels in train_loader:
            # print shapes of batch_inputs and batch_labels
            # print(f"Batch Inputs Shape: {batch_inputs.shape}, Batch Labels Shape: {batch_labels.shape}") # Outputs (1, 48, 1749, 1) and (1, 40, 12)
            batch_inputs = batch_inputs.permute(0, 3, 1, 2)
            # print(f"Batch Inputs Shape After Permute: {batch_inputs.shape}") # Outputs (1, 1, 48, 1749)
            batch_inputs = batch_inputs.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            predictions = model(batch_inputs, graph)
            # print(f"Predictions Shape: {predictions.shape}, Labels Shape: {batch_labels.shape}") # Outputs (1, 12, 40, 1) and (1, 40, 12)
            predictions = predictions[:,:, :, target_node_indices].squeeze(1).permute(0, 2, 1)
            # print(f"Predictions Shape of target nodes: {predictions.shape}, Labels Shape: {batch_labels.shape}") # Outputs (1, 12, 40, 1) and (1, 40, 12)
            loss = criterion(predictions, batch_labels)
            loss.backward()
            optimizer.step()
        # print loss after each epoch
        print(f"Rank {rank} Epoch {epoch+1}/{epochs} Loss: {loss.item()}")
    # calculate NSE for training data
    train_loss, train_nse = evaluate(model, graph, train_loader, target_node_indices, criterion, device)
    test_loss, test_nse = evaluate(model, graph, test_loader, target_node_indices, criterion, device)
    if rank == 0:
        print(f"Train Loss: {train_loss:.4f}, NSE: {train_nse:.4f}")
        print(f"Test Loss: {test_loss:.4f}, NSE: {test_nse:.4f}")

    dist.destroy_process_group()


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
    parser.add_argument("--job_id", type=int, help="Job ID for tracking")
    parser.add_argument("--local-rank", type=int, default=0, help="Local rank passed by torchrun")
    args = parser.parse_args()

    epochs = 25
    batch_size = 64
    learning_rate = 0.001
    input_steps = 72
    output_steps = 24
    checkpoint_path = f"checkpoints/distributed_gcn_epoch_{epochs}.pt"
    control_str = "TNTGT"

    train_stgcn("data/graph.dgl", epochs, batch_size, learning_rate, input_steps, output_steps, checkpoint_path, control_str)
