import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import dgl
import numpy as np
from tqdm import tqdm
from sklearn.metrics import mean_squared_error
from model import STGCN

def setup(rank, world_size, backend):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    if backend == "nccl":
        torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

def create_graph(node_features_file, adjacency_matrix_file, discharge_file):
    print("Loading node features, adjacency matrix, and discharge data...")
    node_features = np.load(node_features_file)
    print(f"Node features loaded with shape: {node_features.shape}")
    node_features = torch.tensor(node_features, dtype=torch.float32)

    discharge_data = np.load(discharge_file, allow_pickle=True)
    discharge_data = np.array(discharge_data[:, 10], dtype=np.float32) # 10th column holds discharge
    discharge_labels = torch.tensor(discharge_data, dtype=torch.float32).unsqueeze(1) # Convert to tensor and match shape

    adjacency_data = np.load(adjacency_matrix_file)
    print(f"Adjacency matrix loaded with keys: {adjacency_data.files}")
    adj_row = adjacency_data["row"]
    adj_col = adjacency_data["col"]

    g = dgl.graph((adj_row, adj_col))
    g = dgl.add_self_loop(g)
    print(f"Graph created with {g.num_nodes()} nodes and {g.num_edges()} edges (including self-loops).")

    return g, node_features, discharge_labels

class SlidingWindowDataset(torch.utils.data.Dataset):
    def __init__(self, node_features, discharge_labels, input_steps, output_steps, fixed_target_node_index):
        self.node_features = node_features
        self.discharge_labels = discharge_labels
        self.input_steps = input_steps
        self.output_steps = output_steps
        self.num_nodes, self.total_timesteps = node_features.shape
        self.num_samples = self.total_timesteps - input_steps - output_steps + 1
        self.fixed_target_node_index = fixed_target_node_index

        print(f"Dataset initialized with {self.num_samples} samples.")
        print(f"Node features shape: {self.node_features.shape}")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Input: sliding window of node features
        inputs = self.node_features[:, idx:idx + self.input_steps].permute(1, 0).unsqueeze(-1)  # [input_steps, num_nodes, 1]

        # Labels: discharge data for the fixed target node
        labels = self.discharge_labels[self.fixed_target_node_index]  # Single discharge value for target node
        return inputs, labels

def train_stgcn(rank, world_size, use_gpu, node_features_file, adjacency_matrix_file, discharge_file, epochs, batch_size, learning_rate, input_steps, output_steps):
    backend = "nccl" if use_gpu else "gloo"
    print(f"Rank {rank}/{world_size} is setting up with backend {backend}...")
    setup(rank, world_size, backend)

    device = torch.device(f"cuda:{rank}" if use_gpu else "cpu")
    print(f"Rank {rank}: Creating graph and loading features...")
    graph, node_features, discharge_labels = create_graph(node_features_file, adjacency_matrix_file, discharge_file)

    print(f"Rank {rank}: Randomly selecting a fixed target node...")
    num_nodes = graph.num_nodes()
    fixed_target_node_index = torch.randint(0, num_nodes, (1,)).item()
    print(f"Rank {rank}: Fixed target node index: {fixed_target_node_index}")

    print(f"Rank {rank}: Splitting dataset into train and test...")
    dataset = SlidingWindowDataset(node_features, discharge_labels, input_steps, output_steps, fixed_target_node_index)
    train_size = len(dataset) - (24 * 365)  # 1 year of data
    train_dataset = torch.utils.data.Subset(dataset, range(0, train_size))
    test_dataset = torch.utils.data.Subset(dataset, range(train_size, len(dataset)))

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Rank {rank}: Initializing model...")
    model = STGCN(in_feats=1, hidden_feats=32, out_feats=output_steps, num_timesteps=input_steps).to(device)
    model = DDP(model, device_ids=[rank] if use_gpu else None)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    print(f"Rank {rank}: Starting training loop...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        print(f"Rank {rank}: Epoch [{epoch + 1}/{epochs}]")
        progress_bar = tqdm(train_loader, desc=f"Rank {rank} Epoch {epoch + 1}/{epochs}", position=rank)

        for batch_inputs, batch_labels in progress_bar:
            batch_inputs = batch_inputs.to(device)  # [batch_size, input_steps, num_nodes, 1]
            batch_labels = batch_labels.to(device)  # [batch_size, output_steps]

            try:
                outputs = model(graph.to(device), batch_inputs, fixed_target_node_index)  # [batch_size, out_feats]
            except Exception as e:
                print(f"Rank {rank}: Error during model forward pass: {e}")
                raise

            try:
                loss = criterion(outputs, batch_labels)
            except Exception as e:
                print(f"Rank {rank}: Error during loss computation: {e}")
                raise

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

            progress_bar.set_postfix(loss=loss.item())

        print(f"Rank {rank}: Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss:.4f}")

    print(f"Rank {rank}: Training complete. Evaluating on test set...")
    model.eval()
    test_loss = 0
    predictions = []
    targets = []

    with torch.no_grad():
        for batch_inputs, batch_labels in test_loader:
            batch_inputs = batch_inputs.to(device)
            batch_labels = batch_labels.to(device)

            outputs = model(graph.to(device), batch_inputs, fixed_target_node_index)
            test_loss += criterion(outputs, batch_labels).item()

            predictions.append(outputs.cpu().numpy())
            targets.append(batch_labels.cpu().numpy())

    predictions = np.concatenate(predictions, axis=0)
    targets = np.concatenate(targets, axis=0)

    mse = mean_squared_error(targets, predictions)
    nse = 1 - (np.sum((predictions - targets) ** 2) / np.sum((targets - np.mean(targets)) ** 2))

    print(f"Rank {rank}: Final Test Loss (MSE): {mse:.4f}")
    print(f"Rank {rank}: Nash-Sutcliffe Efficiency (NSE): {nse:.4f}")

    if rank == 0:
        torch.save(model.module.state_dict(), "stgcn_model_target_node.pth")
        print("Model saved to stgcn_model_target_node.pth.")

    cleanup()

if __name__ == "__main__":
    print("Starting distributed training script...")
    node_features_file = "../data/node_features.npy"
    adjacency_matrix_file = "../data/adjacency_matrix.npz"
    discharge_file = "../data/target_discharge.npy"
    epochs = 20
    batch_size = 64
    learning_rate = 2e-3
    input_steps = 24
    output_steps = 12
    
    world_size = 4
    use_gpu = torch.cuda.is_available()
    # world_size = torch.cuda.device_count()

    mp.spawn(train_stgcn, args=(world_size, use_gpu, node_features_file, adjacency_matrix_file, discharge_file, epochs, batch_size, learning_rate, input_steps, output_steps), nprocs=world_size, join=True)
