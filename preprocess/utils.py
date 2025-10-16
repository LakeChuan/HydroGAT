import numpy as np
import torch
import dgl
import networkx as nx
import random
import os

def set_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dgl.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def standardize_precipitation(graph):
    """
    Applies a log1p transformation followed by min-max scaling to the precipitation data.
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

def min_max_normalize(
    data: torch.Tensor,
    log_transform: bool = False,
    replace_neg_with_zero: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Optionally apply log1p transform, then min-max normalize a torch tensor.
    The final output is scaled to [0, 1].

    Parameters:
    -----------
    data : torch.Tensor
        Input tensor. Must be non-negative if log_transform=True (unless you first replace negatives).
    log_transform : bool
        If True, apply torch.log1p(data) before min-max normalization.
    replace_neg_with_zero : bool
        If True, replace negative values with 0. This is useful if you have missing values
        encoded as -1, or if log_transform is True and you want to avoid log1p of negative data.

    Returns:
    --------
    normalized_data : torch.Tensor
        Data scaled to [0, 1].
    min_val : torch.Tensor
        Minimum value (after optional log transform) used for normalization.
    max_val : torch.Tensor
        Maximum value (after optional log transform) used for normalization.
    """

    # 1) Optionally replace negative values with zero
    if replace_neg_with_zero: # this flag is only used to be safe in case of edge cases. But normally the data does not have any neg values at this point.
        data = torch.where(data < 0, torch.zeros_like(data), data)

    # 2) Optionally apply log1p transform
    if log_transform:
        data = torch.log1p(data)  # log1p(x) = log(x+1)

    # 3) Perform min-max normalization
    min_val = data.min()
    max_val = data.max()
    range_val = max_val - min_val

    if range_val == 0:
        # If data is constant or empty, just return data as is
        normalized_data = data
    else:
        normalized_data = (data - min_val) / range_val

    return normalized_data, min_val, max_val

def invert_min_max_normalize(normalized_data: torch.Tensor,
                             min_val: torch.Tensor,
                             max_val: torch.Tensor,
                             log_transform: bool = False) -> torch.Tensor:
    """
    Invert the min-max normalization (and optionally a log1p transform).

    Parameters:
    -----------
    normalized_data : torch.Tensor
        Data scaled to [0, 1].
    min_val : torch.Tensor
        The min value (after log transform, if applied) used during normalization.
    max_val : torch.Tensor
        The max value (after log transform, if applied) used during normalization.
    log_transform : bool
        If True, then the original transformation was log1p(data). Invert it by applying expm1.

    Returns:
    --------
    torch.Tensor: Data restored to original scale.
    """
    data_log = normalized_data * (max_val - min_val) + min_val
    if log_transform:
        return torch.expm1(data_log)
    else:
        return data_log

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

def debug_data_statistics(data, name="Data"):
    data_np = data.cpu().numpy()
    print(f"{name} shape: {data_np.shape}")
    print(f"{name} min: {data_np.min():.4f}, max: {data_np.max():.4f}")
    print(f"{name} mean: {data_np.mean():.4f}, std: {data_np.std():.4f}")


def _to_numpy(x):
    """Helper: turn a torch.Tensor into a NumPy array, else return as-is."""
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return x

def compute_nse(obs, pred) -> float:
    """Nash-Sutcliffe efficiency."""
    obs = _to_numpy(obs)
    pred = _to_numpy(pred)
    obs_mean = obs.mean()
    denom = np.sum((obs - obs_mean) ** 2)
    num   = np.sum((obs - pred) ** 2)
    return float(1 - num / denom) if denom > 0 else float('nan')

def compute_rmse(obs, pred) -> float:
    """Root mean squared error."""
    obs = _to_numpy(obs)
    pred = _to_numpy(pred)
    return float(np.sqrt(np.mean((obs - pred) ** 2)))

def compute_mae(obs, pred) -> float:
    """Mean absolute error."""
    obs = _to_numpy(obs)
    pred = _to_numpy(pred)
    return float(np.mean(np.abs(obs - pred)))

def compute_mape(obs, pred) -> float:
    """Mean absolute percentage error (in percent)."""
    obs = _to_numpy(obs)
    pred = _to_numpy(pred)
    mask = obs != 0
    if not mask.any():
        return float('nan')
    return float(np.mean(np.abs((obs[mask] - pred[mask]) / obs[mask])) * 100)

def compute_nrmse(obs, pred) -> float:
    """
    Normalized RMSE: RMSE / mean(obs) * 100%
    """
    rmse = compute_rmse(obs, pred)
    obs = _to_numpy(obs)
    m = obs.mean()
    return float(rmse / m * 100.0) if m != 0 else float("nan")

def compute_nmae(obs, pred) -> float:
    """
    Normalized MAE: MAE / mean(obs) * 100%
    """
    mae = compute_mae(obs, pred)
    obs = _to_numpy(obs)
    m = obs.mean()
    return float(mae / m * 100.0) if m != 0 else float("nan")


def compute_kge(obs, pred) -> float:
    """Kling-Gupta efficiency."""
    obs = _to_numpy(obs)
    pred = _to_numpy(pred)
    # if zero variance or zero mean, KGE ill-defined
    if obs.std() == 0 or pred.std() == 0 or obs.mean() == 0:
        return float('nan')
    r = np.corrcoef(obs, pred)[0,1]
    alpha = pred.std() / obs.std()
    beta  = pred.mean() / obs.mean()
    return float(1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2))

def compute_pbias(obs, pred) -> float:
    """Percent bias."""
    obs = _to_numpy(obs)
    pred = _to_numpy(pred)
    denom = obs.sum()
    num   = np.sum(obs - pred)
    return float(100 * num / denom) if denom != 0 else float('nan')

def convert_to_hetero(graph, rank):
    etype = graph.edata["edge_type"]
    flow_mask  = (etype == 0)
    catch_mask = (etype == 1)

    flow_src,  flow_dst  = graph.find_edges(flow_mask.nonzero(as_tuple=False).squeeze())
    catch_src, catch_dst = graph.find_edges(catch_mask.nonzero(as_tuple=False).squeeze())

    edge_dict = {
        ("node", "flow", "node")     : (flow_src, flow_dst),
        ("node", "catchment", "node"): (catch_src, catch_dst),
    }

    hetero_graph = dgl.heterograph(
        edge_dict,
        num_nodes_dict={'node': graph.num_nodes()}
    )

    # add self-loops to the new hetero graph
    hetero_graph = dgl.add_self_loop(hetero_graph, etype='flow')
    hetero_graph = dgl.add_self_loop(hetero_graph, etype='catchment')

    # copy node data
    for k,v in graph.ndata.items():
        hetero_graph.ndata[k] = v

    # copy your original edge‐data
    # tt = graph.edata['travel_time']
    # hetero_graph.edges['flow'].data['travel_time']     = tt[flow_mask]
    # hetero_graph.edges['catchment'].data['travel_time']= tt[catch_mask]

    # if you also need the original edge_type field on your new het‐graph edges:
    # et = graph.edata['edge_type']
    # hetero_graph.edges['flow'].data['edge_type']     = et[flow_mask]
    # hetero_graph.edges['catchment'].data['edge_type']= et[catch_mask]

    if rank == 0:
        print("[INFO] Converted to hetero:", hetero_graph)

    return hetero_graph


def _get_components(adj_row, adj_col, num_nodes):
    """Return list of sets (undirected components)."""
    g_undir = dgl.graph(
        (adj_row + adj_col, adj_col + adj_row), num_nodes=num_nodes
    )
    return list(nx.connected_components(dgl.to_networkx(g_undir).to_undirected()))

def _euclid_sq(coord_a, coord_b):
    dy = coord_a[0] - coord_b[0]
    dx = coord_a[1] - coord_b[1]
    return dy*dy + dx*dx