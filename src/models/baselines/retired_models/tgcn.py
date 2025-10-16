# This model has GAT and multi-head attention -- changes made to pure TGCN
import torch
import torch.nn as nn
from dgl.nn.pytorch import GATConv
from dgl.nn.pytorch.conv import ChebConv
import dgl

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor):
        # x: (batch_size, seq_len, d_model)
        x = x + self.pe[:, : x.size(1)]
        return x


class TemporalTransformer(nn.Module):
    """
    Transformer that takes C_in → d_model → C_in
    Input : x_perm (B, T, N, C_in)
    Output: x_red  (B, T, N, C_in)
    """
    def __init__(self, C_in, d_model=32, nhead=4, num_layers=2, dropout=0.1, window=None):
        super().__init__()
        # project raw 2d → 32d
        self.proj_in  = nn.Linear(C_in, d_model)
        # positional encoding on the 32d streams
        self.pos_enc  = PositionalEncoding(d_model)
        # a small transformer stack
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model*4,
            dropout=dropout,
            activation="relu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.window      = window
        # back to original 2d
        self.proj_out = nn.Linear(d_model, C_in)
        # pre‐norm style
        self.norm    = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_perm, precipitation_mask):
        B, T, N, C = x_perm.shape       # C == C_in
        # reshape to (B*N, T, C_in)
        x_t = x_perm.view(B*N, T, C)

        # 1) project up
        x_t = self.proj_in(x_t)         # (B*N, T, d_model)
        # 2) positional encoding
        x_t = self.pos_enc(x_t)

        # 3) build causal/window mask if desired
        if self.window is not None:
            mask = torch.ones(T, T, dtype=torch.bool, device=x_t.device)
            for i in range(T):
                start = max(0, i - self.window)
                mask[i, start : i+1] = False
            attn_mask = mask
        else:
            attn_mask = None

        # 4) transformer (pre‐norm)
        y = self.norm(x_t)
        y = self.transformer(y, mask=attn_mask)
        y = self.dropout(y)
        # residual back onto x_t
        x_t2 = x_t + y                   # still (B*N, T, d_model)

        # 5) project down
        x_t2 = self.proj_out(x_t2)       # (B*N, T, C_in)

        # reshape back to (B, T, N, C_in)
        return x_t2.view(B, T, N, C)


class TGCNCell(nn.Module):
    """
    A single TGCN cell combining graph convolution with GRU gates.

    Args:
        in_feats: Number of input features per node.
        hidden_size: Number of hidden units per node.
    """
    def __init__(self, 
        in_feats: int, 
        hidden_size: int, 
        num_heads: int, 
        conv_type: str = "cheb", 
        dropout=0.1, 
        use_distance: bool = False, 
        K: int = 2):
        super().__init__()
        self.in_feats = in_feats
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        assert hidden_size % self.num_heads == 0, "hidden_size must be divisible by num_heads"
        self.per_head = hidden_size // self.num_heads

        self.conv_type = conv_type.lower()
        if self.conv_type == "gat":
            # for GAT we split hidden_size into num_heads * per_head
            self.gc_z = GATConv(in_feats + hidden_size,
                                self.per_head,
                                num_heads,
                                allow_zero_in_degree=True)
            self.gc_r = GATConv(in_feats + hidden_size,
                                self.per_head,
                                num_heads,
                                allow_zero_in_degree=True)
            self.gc_h = GATConv(in_feats + hidden_size,
                                self.per_head,
                                num_heads,
                                allow_zero_in_degree=True)
        elif self.conv_type == "cheb":
            self.gc_z = ChebConv(in_feats + hidden_size, hidden_size, K)
            self.gc_r = ChebConv(in_feats + hidden_size, hidden_size, K)
            self.gc_h = ChebConv(in_feats + hidden_size, hidden_size, K)
        self.use_distance = use_distance

    def forward(self, x, h_prev, graph):
        combined = torch.cat([x, h_prev], dim=1)
        # only load weights if use_distance
        ew = graph.edata['weights'] if self.use_distance else None

        # --- z gate ---
        if isinstance(self.gc_z, GATConv):
            z = self.gc_z(graph, combined).flatten(1)
        else:
            # pass edge_weight only when use_distance
            if self.use_distance:
                z = self.gc_z(graph, combined, edge_weight=ew)
            else:
                z = self.gc_z(graph, combined)
        z = torch.sigmoid(z)

        # --- r gate ---
        if isinstance(self.gc_r, GATConv):
            r = self.gc_r(graph, combined).flatten(1)
        else:
            if self.use_distance:
                r = self.gc_r(graph, combined, edge_weight=ew)
            else:
                r = self.gc_r(graph, combined)
        r = torch.sigmoid(r)

        # --- candidate ---
        combined_r = torch.cat([x, r * h_prev], dim=1)
        if isinstance(self.gc_h, GATConv):
            h_tilde = self.gc_h(graph, combined_r).flatten(1)
        else:
            if self.use_distance:
                h_tilde = self.gc_h(graph, combined_r, edge_weight=ew)
            else:
                h_tilde = self.gc_h(graph, combined_r)
        h_tilde = torch.tanh(h_tilde)

        return (1 - z) * h_prev + z * h_tilde
    # def forward(self, x: torch.Tensor, h_prev: torch.Tensor, graph) -> torch.Tensor:
    #     """
    #     x: input features for one timestep, shape (N, in_feats)
    #     h_prev: previous hidden state, shape (N, hidden_size)
    #     graph: DGLGraph

    #     Returns:
    #         h: updated hidden state, shape (N, hidden_size)
    #     """
    #     # 1) Combine inputs
    #     combined = torch.cat([x, h_prev], dim=1)         # (N, in_feats + hidden_size)
    #     if self.use_distance:
    #         edges_w = graph.edata.get('weights', None)
        
    #     # 2) Update gate
    #     if self.use_distance:
    #         gates_z = self.gc_z(graph, combined, edge_weight=edges_w)
    #     else:
    #         gates_z = self.gc_z(graph, combined)             # (N, num_heads, per_head)
    #     gates_z = gates_z.flatten(1)                     # (N, num_heads * per_head == hidden_size)
    #     # gates_z = self.dropout(gates_z)
    #     z = torch.sigmoid(gates_z)                       # (N, hidden_size)

    #     # 3) Reset gate
    #     if self.use_distance:
    #         gates_r = self.gc_r(graph, combined, edge_weight=edges_w).flatten(1)  # (N, num_heads * per_head == hidden_size)
    #     else:
    #         gates_r = self.gc_r(graph, combined).flatten(1)  # (N, hidden_size)
    #     # gates_r = self.dropout(gates_r)
    #     r = torch.sigmoid(gates_r)                       # (N, hidden_size)

    #     # 4) Candidate hidden state
    #     combined_r = torch.cat([x, r * h_prev], dim=1)   # (N, in_feats + hidden_size)
    #     if self.use_distance:
    #         cand = self.gc_h(graph, combined_r, edge_weight=edges_w).flatten(1)   # (N, num_heads * per_head == hidden_size)
    #     else:
    #         cand = self.gc_h(graph, combined_r).flatten(1)   # (N, hidden_size)
    #     # cand = self.dropout(cand)
    #     h_tilde = torch.tanh(cand)                       # (N, hidden_size)

    #     # 5) GRU‐style update
    #     h = (1 - z) * h_prev + z * h_tilde                # (N, hidden_size)
    #     return h

class TGCN(nn.Module):
    """
    Temporal Graph Convolutional Network with future precipitation branch for multi-step forecasting.

    Args:
        in_feats: Number of input features per node.
        hidden_size: Number of hidden units per node.
        output_steps: Number of future steps to forecast.
    """
    def __init__(self, 
        in_feats: int, 
        hidden_size: int, 
        output_steps: int, 
        s_heads: int, 
        t_heads: int, 
        conv_type: str = "cheb",
        use_distance: bool = False, 
        K: int = 2):
        super().__init__() 
        # self.temporal_attn = MultiHeadTemporalAttention(in_feats, t_heads)
        # self.attn_reduce   = nn.Linear(in_feats * t_heads, in_feats)
        self.temporal_trans = TemporalTransformer(
            C_in=in_feats,
            d_model=32, # gives each head 32/4 = 8 dim
            nhead=t_heads,          # head_dim ~ in_feats//4
            num_layers=1,
            dropout=0.1,
            window=24
        )
        # Temporal Graph Convolutional Network cell
        self.cell = TGCNCell(
            in_feats, 
            hidden_size, 
            s_heads, 
            conv_type=conv_type,
            dropout=0.1, 
            use_distance=use_distance, 
            K=K)
        # Linear layer maps hidden state to multi-step forecast per node
        self.predict = nn.Linear(hidden_size, output_steps)
        # Future precipitation branch (1x1 conv)
        self.future_conv = nn.Conv2d(1, 1, kernel_size=1)
        # Fusion module: merge TGCN and precip adjustment
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1)
        )
        self.dropout_attn = nn.Dropout(p=0.1) # for attention

    def forward(self, past_inputs: torch.Tensor, future_precip: torch.Tensor, graph: dgl.DGLGraph) -> torch.Tensor:
        """
        past_inputs: (B, C_in, T_past, N)
        future_precip: (B, 1, T_future, N)
        """
        B, C_in, T_past, N = past_inputs.shape
        device = past_inputs.device

        # 0) Temporal attention
        mask = (past_inputs[:,0] > 0).float()                     # (B,T,N)
        # mask = past_inputs[:, 0, :, :]         # (B, T, N) # no more binary mask
        x_perm = past_inputs.permute(0,2,3,1).contiguous()        # (B,T,N,C_in)
        # add dropout to attention
        # x_perm = self.dropout_attn(x_perm)                        # (B,T,N,C_in)
        # x_attn = self.temporal_attn(x_perm, mask)                 # (B,T,N,C_in * H)
        # x_red  = self.attn_reduce(x_attn)                         # (B,T,N,C_in)
        x_red = self.temporal_trans(x_perm, mask)
        # back to channels-first for your cell
        x_seq  = x_red.permute(0,3,1,2).contiguous()              # (B,C_in,T,N)

        # 1) Make one batched graph of size B
        g_batched = dgl.batch([graph] * B).to(device)

        # 2) init flattened hidden state: (B*N, hidden_size)
        h_flat = torch.zeros(B * N, self.cell.hidden_size, device=device)

        # 3) iterate through the T_past timesteps
        #    flatten each x_t to (B*N, C_in)
        seq = past_inputs.permute(2, 0, 3, 1)  # (T_past, B, N, C_in)
        for t in range(T_past):
            x_t = seq[t].reshape(B * N, C_in)
            h_flat = self.cell(x_t, h_flat, g_batched)

        # 4) un-flatten to (B, N, hidden_size), predict -> (B, N, T_future)
        h = h_flat.view(B, N, self.cell.hidden_size)
        raw = self.predict(h)                      # (B, N, T_future)
        raw = raw.permute(0, 2, 1).unsqueeze(1)    # (B, 1, T_future, N)

        # 5) future precip branch and fusion
        future_adj = self.future_conv(future_precip)           # (B,1,T_future,N)
        fusion_in  = torch.cat([raw, future_adj], dim=1)       # (B,2,T_future,N)
        fusion_out = self.fusion_conv(fusion_in)               # (B,1,T_future,N)
        return fusion_out.squeeze(1)                           # (B,T_future,N)
