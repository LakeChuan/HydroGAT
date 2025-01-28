import torch
import torch.nn as nn
import torch.optim as optim
import dgl
import numpy as np
import argparse
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from model import STGCN
from torch.utils.data import DataLoader, DistributedSampler, Sampler
import os
import torch.multiprocessing as mp
import math

def init_distributed():
    """
    Initialize the distributed environment and set device accordingly.
    Choose the appropriate backend based on the device type.
    """
    backend = 'nccl' if torch.cuda.is_available() else 'gloo'
    dist.init_process_group(backend=backend, init_method='env://')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ['LOCAL_RANK'])
    
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "Not Set")
        num_devices = torch.cuda.device_count()
        print(f"Rank {rank}: CUDA_VISIBLE_DEVICES = {visible_devices}, Number of GPUs available: {num_devices}")
        for i in range(num_devices):
            print(f"Rank {rank}: GPU {i} - {torch.cuda.get_device_name(i)}")
    else:
        print(f"Rank {rank}: No GPUs available.")

    torch.cuda.set_device(local_rank) # Set the device for this process
    return rank, world_size, device, local_rank


class SequentialDistributedSampler(Sampler):
    """
    A sequential sampler for distributed training that ensures that each rank gets 
    a non-overlapping subset of the dataset in sequential order.
    """
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=False):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.epoch = 0

        # Calculate the number of samples per rank
        self.num_samples = int(math.ceil(len(self.dataset) / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

        # Create indices
        self.indices = list(range(len(self.dataset)))

    def set_epoch(self, epoch):
        """
        Sets the epoch for deterministic shuffling, ensuring different orders across epochs.
        """
        self.epoch = epoch
        if self.shuffle:
            torch.manual_seed(self.epoch)

    def __iter__(self):
        # Shuffle indices if needed
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = self.indices

        # Add extra samples to make it evenly divisible
        indices += indices[:(self.total_size - len(indices))]
        assert len(indices) == self.total_size

        # Subsample for the current rank
        start = self.rank * self.num_samples
        end = start + self.num_samples
        indices = indices[start:end]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples


def standardize_features_and_labels(graph):
    """
    Standardize precipitation (node features) and discharge (labels) together using z-score normalization.

    Parameters:
    - graph (DGLGraph): Input graph with node features and labels.

    Returns:
    - graph: Updated graph with standardized features and labels.
    - mean: The computed mean used for standardization.
    - std: The computed standard deviation used for standardization.
    """
    # Flatten and combine features and labels
    combined_data = torch.cat((graph.ndata['features'].flatten(), graph.ndata['labels'].flatten()))

    # Compute mean and standard deviation
    combined_mean = combined_data.mean()
    combined_std = combined_data.std()

    print(f"Combined Mean: {combined_mean.item()}, Combined Std: {combined_std.item()}")

    # Apply z-score normalization (standardization)
    graph.ndata['features'] = (graph.ndata['features'] - combined_mean) / combined_std
    graph.ndata['labels'] = (graph.ndata['labels'] - combined_mean) / combined_std

    return graph, combined_mean, combined_std

class SlidingWindowDataset(torch.utils.data.Dataset):
    def __init__(self, node_features, discharge_labels, input_steps, output_steps, target_node_indices):
        self.node_features = node_features.cpu()  # Ensure data stays on CPU for DataLoader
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


def train_stgcn(graph_file, epochs, batch_size, learning_rate, input_steps, output_steps, checkpoint_path):
    rank, world_size, device, local_rank = init_distributed()
    mp.set_start_method('spawn', force=True)

    if rank == 0:
        print("Loading graph...")
    graph = dgl.load_graphs(graph_file)[0][0].to(device)  # Move the entire graph to device
    graph = dgl.add_self_loop(graph)

    if rank == 0:
        print("Extracting node features and labels...")
    graph.ndata['features'] = graph.ndata['features'].to(device)
    graph.ndata['labels'] = graph.ndata['labels'].to(device)

    # Standardize features and labels
    graph, combined_mean, combined_std = standardize_features_and_labels(graph)

    node_features = graph.ndata['features']
    discharge_labels = graph.ndata['labels']
    
    target_node_indices = torch.where(discharge_labels[:, 0] != -1)[0].to(device)
    num_target_nodes = len(target_node_indices)

    dataset = SlidingWindowDataset(node_features, discharge_labels, input_steps, output_steps, target_node_indices)

    num_workers = int(os.environ.get('OMP_NUM_THREADS', 4))  # Set worker count based on available threads

    train_sampler = SequentialDistributedSampler(dataset, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(dataset, batch_size=batch_size, sampler=train_sampler, num_workers=num_workers, pin_memory=True)

    if rank == 0:
        print(f"Initializing model on device {device}...")
    model = STGCN(
        in_feats=1,
        hidden_feats=32,
        num_timesteps=input_steps,
        num_target_nodes=num_target_nodes,
        output_steps=output_steps
    ).to(device)

    # Distributed training setup
    model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    best_loss = float('inf')
    
    if rank == 0:
        print("Starting training loop...")
    
    for epoch in range(epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0

        progress_bar = tqdm(train_loader, desc=f"Rank {rank} Epoch {epoch+1}/{epochs}", position=rank, leave=True)

        for batch_inputs, batch_labels in progress_bar:
            batch_inputs = batch_inputs.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            discharge_predictions = model(graph, batch_inputs, target_node_indices)
            loss = criterion(discharge_predictions, batch_labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        # Synchronize loss across all processes
        total_loss = torch.tensor(epoch_loss, device=device)
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        epoch_loss = total_loss.item() / world_size

        if rank == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss:.4f}")

            if epoch_loss < best_loss:
                best_loss = epoch_loss
                torch.save(model.module.state_dict(), checkpoint_path)
                print(f"Checkpoint saved with loss {best_loss:.4f}.")

    if rank == 0:
        print("Training complete.")

    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job_id", type=int, help="Job ID for tracking")
    parser.add_argument("--local-rank", type=int, default=0, help="Local rank passed by torchrun")
    args = parser.parse_args()

    epochs = 25
    batch_size = 64
    learning_rate = 0.01
    input_steps = 48
    output_steps = 12
    checkpoint_path = f"checkpoints/distributed_gcn_epoch_{epochs}.pt"

    train_stgcn("data/graph.dgl", epochs, batch_size, learning_rate, input_steps, output_steps, checkpoint_path)
