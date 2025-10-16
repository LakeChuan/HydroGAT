import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from dgl.nn.pytorch import GATConv
import dgl

class PositionalEncoding(nn.Module):
    """
    Adds sinusoidal positional encodings to a tensor.
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # shape (1, max_len, d_model)

    def forward(self, x: torch.Tensor):
        # x: (batch, seq_len, d_model)
        return x + self.pe[:, : x.size(1)]


class SpatialGATGRUCell(nn.Module):
    """
    A single timestep GAT‐based GRU cell.

    Args:
        in_feats:    number of input features per node
        hidden_size: size of the hidden state per node
        num_heads:   number of attention heads in GATConv
    """
    def __init__(self, in_feats: int, hidden_size: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        per_head = hidden_size // num_heads

        # update gate
        self.gat_z = GATConv(in_feats + hidden_size, per_head, num_heads, allow_zero_in_degree=True)
        # reset gate
        self.gat_r = GATConv(in_feats + hidden_size, per_head, num_heads, allow_zero_in_degree=True)
        # candidate hidden
        self.gat_h = GATConv(in_feats + hidden_size, per_head, num_heads, allow_zero_in_degree=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, graph: dgl.DGLGraph) -> torch.Tensor:
        """
        x:      (B*N, in_feats)
        h_prev: (B*N, hidden_size)
        graph:  batched DGLGraph of B copies
        """
        combined = torch.cat([x, h_prev], dim=1)  # (B*N, in_feats+hidden_size)

        # update gate
        z = self.gat_z(graph, combined).flatten(1)
        z = torch.sigmoid(self.dropout(z))

        # reset gate
        r = self.gat_r(graph, combined).flatten(1)
        r = torch.sigmoid(self.dropout(r))

        # candidate hidden
        combined_r = torch.cat([x, r * h_prev], dim=1)
        h_tilde = self.gat_h(graph, combined_r).flatten(1)
        h_tilde = torch.tanh(self.dropout(h_tilde))

        # GRU‐style update
        return (1 - z) * h_prev + z * h_tilde


class HydroTransformer(nn.Module):
    """
    Spatial‐Temporal model using a Transformer for temporal dynamics
    and a GAT‐based GRU cell for spatial propagation.
    """
    def __init__(
        self,
        in_feats: int,
        d_model: int,
        t_heads: int,
        t_layers: int,
        hidden_size: int,
        s_heads: int,
        output_steps: int,
        dropout: float = 0.1
    ):
        super().__init__()
        # -- temporal transformer --
        self.in_proj     = nn.Linear(in_feats, d_model)
        self.pos_enc     = PositionalEncoding(d_model)
        encoder_layer    = TransformerEncoderLayer(
            d_model=d_model,
            nhead=t_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='relu'
        )
        self.transformer = TransformerEncoder(encoder_layer, t_layers)
        self.out_proj    = nn.Linear(d_model, in_feats)
        self.hidden_size = hidden_size
        # -- spatial GRU‐GAT cell --
        self.cell = SpatialGATGRUCell(in_feats, hidden_size, s_heads, dropout)

        # -- forecasting & fusion --
        self.predict     = nn.Linear(hidden_size, output_steps)
        self.future_conv = nn.Conv2d(1, 1, kernel_size=1)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1)
        )

    def forward(self, past_inputs: torch.Tensor, future_precip: torch.Tensor, graph: dgl.DGLGraph):
        """
        past_inputs:  (B, C_in, T_past, N)
        future_precip:(B, 1, T_future, N)
        """
        B, C_in, T_past, N = past_inputs.shape
        device = past_inputs.device

        # -- temporal transformer per node --
        x = past_inputs.permute(0, 3, 2, 1)          # (B, N, T_past, C_in)
        x = x.reshape(B * N, T_past, C_in)           # (B*N, T_past, C_in)
        x = self.in_proj(x) * math.sqrt(self.in_proj.out_features)
        x = self.pos_enc(x)
        # transformer expects (T_past, B*N, d_model)
        x = self.transformer(x.permute(1, 0, 2))
        x = x.permute(1, 0, 2)                       # (B*N, T_past, d_model)
        x = self.out_proj(x)                         # (B*N, T_past, C_in)
        x_seq = x.view(B, N, T_past, C_in).permute(0, 3, 2, 1)  # (B, C_in, T_past, N)

        # -- spatial propagation via GRU‐GAT cell --
        g_batched = dgl.batch([graph] * B).to(device)
        h_flat = torch.zeros(B * N, self.hidden_size, device=device)

        seq = x_seq.permute(2, 0, 3, 1)  # (T_past, B, N, C_in)
        for t in range(T_past):
            x_t = seq[t].reshape(B * N, C_in)
            h_flat = self.cell(x_t, h_flat, g_batched)

        # -- forecast & fuse with future precip --
        h = h_flat.view(B, N, -1)                      # (B, N, hidden_size)
        raw = self.predict(h).permute(0, 2, 1).unsqueeze(1)  # (B,1,T_future,N)
        future_adj = self.future_conv(future_precip)         # (B,1,T_future,N)
        fusion_in = torch.cat([raw, future_adj], dim=1)      # (B,2,T_future,N)
        fusion_out = self.fusion_conv(fusion_in)             # (B,1,T_future,N)
        return fusion_out.squeeze(1)                         # (B,T_future,N)
