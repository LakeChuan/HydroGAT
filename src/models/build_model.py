import torch, numpy as np
from models.baselines.stgcnwave import STGCN_WAVE
from models.hydrogat import HydroGAT
from models.baselines.rgcn import RecurrentGCN
from models.baselines.dcrnn import DCRNN
from models.baselines.graphwavenet import GraphWaveNet
from models.baselines.gcrnn import GCRNN

def build_model(name, params, device, g, use_distance=False, target_node_indices=None, args=None):
    if name == "stgcnwave":
        return STGCN_WAVE(
            c=params["hidden_channels"],
            bw_size=params["input_steps"],
            fw_size=params["output_steps"],
            device=device,
            control_str="TST"  # strictly TST
        ).to(device)
    elif name == "hydrogat":
        n_flow  = g.number_of_edges('flow')
        n_catch = g.number_of_edges('catchment')
        # convert target node to tensor if not already
        if isinstance(target_node_indices, list):
            target_node_indices = torch.tensor(target_node_indices)
        elif isinstance(target_node_indices, np.ndarray):
            target_node_indices = torch.from_numpy(target_node_indices)
        print(f"Running Convolutional Type: {params['conv_type']} with hops: {params['hops']}")
        return HydroGAT(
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
            args=args            
        ).to(device)
    elif name == "rgcn":
        return RecurrentGCN(
            C_in=2,
            T_past=params["input_steps"],
            T_future=params["output_steps"],
            hidden=32,
            K=1,
            device=device
        ).to(device)
    elif name == "dcrnn":
        return DCRNN(
            C_in=2,
            T_past=params["input_steps"],
            T_future=params["output_steps"],
            hidden=32,
            K=1,
            device=device
        ).to(device)
    elif name == "graphwavenet":
        return GraphWaveNet(
            C_in=2,
            T_past=params["input_steps"],
            T_future=params["output_steps"],
            hidden_dim=32,
            K=1,
            layers=6,
            device=device
        ).to(device)
    elif name == "gcrnn":
        return GCRNN(
            C_in=2,
            T_past=params["input_steps"],
            T_future=params["output_steps"],
            hidden_dim=32,
            K=1,
            lstm_layers=4,
            device=device
        ).to(device)
    else:
        raise ValueError(f"Unknown model {name}")
