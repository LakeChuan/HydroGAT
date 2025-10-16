import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.nn as dglnn
import numpy as np

from dgl.nn import EdgeWeightNorm

class TemporalGraphConv(nn.Module):
    def __init__(self, in_feats, out_feats, num_timesteps):
        super(TemporalGraphConv, self).__init__()
        self.num_timesteps = num_timesteps
        self.gcn = nn.ModuleList([
            dgl.nn.GraphConv(in_feats, out_feats, norm='both', weight=True) for _ in range(num_timesteps)
        ])
        self.gru = nn.GRU(out_feats, out_feats, batch_first=True)
        self.edge_weight_norm = EdgeWeightNorm()  # Normalize edge weights

    def forward(self, graph, features):
        batch_size, num_timesteps, num_nodes, in_feats = features.shape
        outputs = []

        for t in range(self.num_timesteps):
            timestep_features = features[:, t, :, :]  # [batch_size, num_nodes, in_feats]
            timestep_outputs = []

            for b in range(batch_size):
                # Normalize edge weights for stability
                # norm_edge_weights = self.edge_weight_norm(graph, graph.edata['weights'])
                # Apply GCN with edge weights
                # gcn_output = self.gcn[t](graph, timestep_features[b], edge_weight=norm_edge_weights)  # [num_nodes, out_feats]
                gcn_output = self.gcn[t](graph, timestep_features[b])  # [num_nodes, out_feats]
                timestep_outputs.append(gcn_output)

            timestep_outputs = torch.stack(timestep_outputs, dim=0)  # [batch_size, num_nodes, out_feats]
            outputs.append(timestep_outputs)

        outputs = torch.stack(outputs, dim=1)  # [batch_size, num_timesteps, num_nodes, out_feats]

        # Reshape for GRU input
        outputs = outputs.permute(0, 2, 1, 3).reshape(batch_size * num_nodes, num_timesteps, -1)

        # Apply GRU
        outputs, _ = self.gru(outputs)  # [batch_size * num_nodes, num_timesteps, out_feats]

        # Extract the last hidden state
        outputs = outputs[:, -1, :]  # [batch_size * num_nodes, out_feats]

        return outputs.view(batch_size, num_nodes, -1)  # [batch_size, num_nodes, out_feats]


class STGCN(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_timesteps, num_target_nodes, output_steps):
        """
        Spatio-temporal GCN for discharge prediction.
        """
        super(STGCN, self).__init__()
        self.temporal_gcn = TemporalGraphConv(in_feats, hidden_feats, num_timesteps)
        self.fc_discharge = nn.Linear(hidden_feats, output_steps)  # Predict discharge for target nodes

    def forward(self, graph, features, target_node_indices):
        """
        Forward pass of the STGCN.
        """
        # Spatio-temporal features from TemporalGraphConv
        h = self.temporal_gcn(graph, features)  # [batch_size, num_nodes, hidden_feats]

        # Extract features for target nodes
        target_features = h[:, target_node_indices, :]  # [batch_size, target_nodes, hidden_feats]

        # Predict discharge for target nodes
        discharge_predictions = self.fc_discharge(target_features)  # [batch_size, target_nodes, output_steps]

        return discharge_predictions



