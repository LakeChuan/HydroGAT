import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.nn.pytorch import GATConv


class MultiHeadTemporalAttention(nn.Module):
    """
    Multi-Head Temporal Attention with optional precipitation masking.

    Input:
      x: Tensor of shape (B, T, N, num_feats)
      precipitation_mask: Tensor of shape (B, T, N) with 1 where precip > 0, else 0

    Output:
      Tensor of shape (B, T, N, num_feats * num_heads)
    """
    def __init__(self, num_features, num_heads, query_chunk_size=32):
        super().__init__()
        self.num_heads = num_heads
        self.query_chunk_size = query_chunk_size
        self.query = nn.Linear(num_features, num_features * num_heads, bias=False)
        self.key   = nn.Linear(num_features, num_features * num_heads, bias=False)
        self.value = nn.Linear(num_features, num_features * num_heads, bias=False)
        self.scale_factor = nn.Parameter(torch.ones(1))

    def forward(self, x, precipitation_mask):
        B, T, N, feat = x.shape
        H = self.num_heads
        q = self.query(x).view(B, T, N, H, -1)
        k = self.key(x).view(B, T, N, H, -1)
        v = self.value(x).view(B, T, N, H, -1)

        head_dim = q.size(-1)
        scale = math.sqrt(head_dim)

        m = precipitation_mask
        if m.dim() == 4:
            m = m.squeeze(-1)
        mask = m.unsqueeze(1).unsqueeze(2)  # (B,1,1,T,N)

        outputs = []
        for i in range(0, T, self.query_chunk_size):
            q_chunk = q[:, i:i+self.query_chunk_size]
            scores = torch.einsum("bqnhd,bTnhd->bhqTn", q_chunk, k) / scale
            scores = scores * (1 + mask)
            weights = F.softmax(scores, dim=3) * self.scale_factor
            out_chunk = torch.einsum("bhqTn,bTnhd->bqnhd", weights, v)
            outputs.append(out_chunk)

        out = torch.cat(outputs, dim=1)
        return out.reshape(B, T, N, H * head_dim)


class TGCNCell(nn.Module):
    """
    A single TGCN cell combining graph convolution with GRU gates.

    Args:
        in_feats: Number of input features per node.
        hidden_size: Number of hidden units per node.
    """
    def __init__(self, in_feats: int, hidden_size: int, num_heads: int):
        super().__init__()
        self.in_feats = in_feats
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        self.per_head = hidden_size // num_heads

        self.gc_z = GATConv(in_feats + hidden_size, self.per_head, num_heads, allow_zero_in_degree=True)
        self.gc_r = GATConv(in_feats + hidden_size, self.per_head, num_heads, allow_zero_in_degree=True)
        self.gc_h = GATConv(in_feats + hidden_size, self.per_head, num_heads, allow_zero_in_degree=True)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, graph) -> torch.Tensor:
        combined = torch.cat([x, h_prev], dim=1)
        gates_z = self.gc_z(graph, combined).flatten(1)
        z = torch.sigmoid(gates_z)

        gates_r = self.gc_r(graph, combined).flatten(1)
        r = torch.sigmoid(gates_r)

        combined_r = torch.cat([x, r * h_prev], dim=1)
        cand    = self.gc_h(graph, combined_r).flatten(1)
        h_tilde = torch.tanh(cand)

        return (1 - z) * h_prev + z * h_tilde

class TGCNCellWithTravelTime(nn.Module):
    def __init__(self, in_feats, hidden_size, num_heads):
        super().__init__()
        self.in_feats = in_feats
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.per_head = hidden_size // num_heads

        self.gc_z = GATConv(in_feats + hidden_size, self.per_head, num_heads, allow_zero_in_degree=True)
        self.gc_r = GATConv(in_feats + hidden_size, self.per_head, num_heads, allow_zero_in_degree=True)
        self.gc_h = GATConv(in_feats + hidden_size, self.per_head, num_heads, allow_zero_in_degree=True)

    def forward(self, x, h_prev, graph):
        combined = torch.cat([x, h_prev], dim=1)
        edge_weight = graph.edata['tt_weight']

        z = torch.sigmoid(self.gc_z(graph, combined, edge_weight=edge_weight).flatten(1))
        r = torch.sigmoid(self.gc_r(graph, combined, edge_weight=edge_weight).flatten(1))

        combined_r = torch.cat([x, r * h_prev], dim=1)
        h_tilde = torch.tanh(self.gc_h(graph, combined_r, edge_weight=edge_weight).flatten(1))

        return (1 - z) * h_prev + z * h_tilde

class TGCN_Hetero_TT(nn.Module):
    """
    Temporal Graph Convolutional Network with dual spatial branches
    (flow vs catchment) and future precipitation fusion.
    """
    def __init__(
        self,
        in_feats: int,
        hidden_size: int,
        output_steps: int,
        s_heads: int,
        t_heads: int,
        n_flow_edges: int,
        n_catch_edges: int,
        graph: dgl.DGLHeteroGraph,
        target_nodes: torch.Tensor
    ):
        super().__init__()
        print(f"Graph: {graph}")
        # store edge counts (for bookkeeping)
        self.n_flow_edges  = n_flow_edges
        self.n_catch_edges = n_catch_edges

        flow_sub = graph.edge_type_subgraph([('node','flow','node')])
        catch_sub = graph.edge_type_subgraph([('node','catchment','node')])

        # now collapse each to a plain DGLGraph
        self.g_flow  = dgl.to_homogeneous(flow_sub)
        self.g_catch = dgl.to_homogeneous(catch_sub)

        # now copy travel_time from the *hetero* subgraph
        tt_flow  = flow_sub.edata['travel_time']
        tt_catch = catch_sub.edata['travel_time']

        self.g_flow.edata['travel_time'] = tt_flow
        self.g_catch.edata['travel_time'] = tt_catch

        raw_tt = self.g_catch.edata['travel_time']    # shape (E,)
        clipped = torch.clamp(raw_tt, min=0.0, max=1e4)
        tt_norm = (clipped - clipped.min()) / (clipped.max() - clipped.min() + 1e-6)
        precomp_weight = torch.exp(-tt_norm)          # shape (E,)
        # store as a buffer so it moves with the module onto GPU/CPU as needed
        self.register_buffer('catch_edge_weight', precomp_weight)

        # temporal attention
        self.temporal_attn = MultiHeadTemporalAttention(in_feats, t_heads)
        self.attn_reduce   = nn.Linear(in_feats * t_heads, in_feats)

        # two spatial TGCN branches
        self.cell_flow  = TGCNCell(in_feats, hidden_size, s_heads)
        self.cell_catch = TGCNCellWithTravelTime(in_feats, hidden_size, s_heads)
        self.catch_hops  = 2

        # learnable fusion weight between branches
        # self.alpha = nn.Parameter(torch.tensor(0.0))
        # self.alpha = nn.Parameter(torch.zeros(s_heads)) # Learnable alpha for each head

        self.head_gate = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.ReLU(),
            # add dropout
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, s_heads),    # one logit per head
        )

        # prediction head and precip branch
        self.predict     = nn.Linear(hidden_size, output_steps)
        self.future_conv = nn.Conv2d(1, 1, kernel_size=1)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1)
        )
        self.per_head = hidden_size // s_heads
        N = graph.num_nodes("node")
        is_target = torch.zeros(N, dtype=torch.bool)
        is_target[target_nodes] = True
        self.register_buffer("is_target", is_target)       # shape (N,)

        self.register_buffer(
            'h_flat',
            torch.zeros(1, self.cell_flow.hidden_size)  # we'll expand to (B*N,hidden)
        )

        self._h_flat = None # persistent hidden state for all nodes
        self._cached_B = None
        self._g_flow_b  = None
        self._g_catch_b = None
        
    def reset_hidden(self):
        """Call this whenever you start a fresh sequence."""
        self._h_flat = None

    def _get_batched_graphs(self, B, device):
        if self._cached_B != B or self._g_flow_b.device != device:
            self._g_flow_b  = dgl.batch([self.g_flow]  * B).to(device)
            self._g_catch_b = dgl.batch([self.g_catch] * B).to(device)
            self._cached_B = B
        return self._g_flow_b, self._g_catch_b

    def forward(self, past_inputs: torch.Tensor, future_precip: torch.Tensor, graph: dgl.DGLGraph) -> torch.Tensor:
        """
        past_inputs: (B, C_in, T_past, N)
        future_precip: (B, 1, T_future, N)
        """
        B, C_in, T_past, N = past_inputs.shape
        is_target_flat = self.is_target.unsqueeze(0).repeat(B, 1).view(-1)  # shape: (B*N,) #NEW
        device = past_inputs.device

        # h_flat = self.h_flat.expand(B * N, -1).clone().to(device)

        # Stateful variables
        if self._h_flat is None or self._h_flat.shape[0] != B * N:
            # first time or batch size changed
            self._h_flat = torch.zeros(B * N, self.cell_flow.hidden_size, device=device)
        h_flat = self._h_flat  # reuse last hidden

        # 0) Temporal attention exactly like old model
        mask   = (past_inputs[:,0] > 0).float()                  
        x_perm = past_inputs.permute(0,2,3,1).contiguous()       
        x_attn = self.temporal_attn(x_perm, mask)                
        x_red  = self.attn_reduce(x_attn)                        
        x_seq  = x_red.permute(0,3,1,2).contiguous()              # (B, C_in, T_past, N)

        # 1) batch each subgraph
        g_flow_b, g_catch_b = self._get_batched_graphs(B, device)

        # repeat weights to match batch size
        g_catch_b.edata['tt_weight'] = self.catch_edge_weight.repeat(B)


        # 2) init hidden
        # h_flat = torch.zeros(B * N, self.cell_flow.hidden_size, device=device)

        # alpha = torch.sigmoid(self.alpha)                            # (s_heads,)
        # alpha_exp = alpha.repeat_interleave(self.cell_flow.per_head)      # (hidden_size,)
        # beta_mask = alpha_exp.unsqueeze(0).expand(B * N, -1)              # (B*N, hidden_size)

        # prepare your target‐node mask once
        idx = torch.nonzero(is_target_flat, as_tuple=False).squeeze(-1)  # (17,) 
        # 3) step through time
        seq = x_seq.permute(2, 0, 3, 1).contiguous()              # (T_past, B, N, C_in)
        for t in range(T_past):
            x_t = seq[t].reshape(B * N, C_in)

            # 3a) one hop on the FLOW graph
            h_f = self.cell_flow(x_t, h_flat, g_flow_b)

            # 3b) K hops on the CATCHMENT graph
            h_c = h_flat
            for _ in range(self.catch_hops):
                h_c = self.cell_catch(x_t, h_c, g_catch_b)

            # 3c) fuse ONLY at target nodes
            h_next = h_f.clone()
            if idx.numel() > 0:
                hf_t = h_f[idx]    # (num_targets, hidden)
                hc_t = h_c[idx]    # (num_targets, hidden)

                gate_logits = self.head_gate(torch.cat([hf_t, hc_t], dim=1))
                alpha = torch.sigmoid(gate_logits)                            # (num_targets, s_heads)
                alpha = alpha.repeat_interleave(self.per_head, dim=1)              # expand to hidden

                h_next[idx] = alpha * hf_t + (1-alpha) * hc_t # fused only at targets

            h_flat = h_next


            # h_flat = beta_mask * h_f + (1 - beta_mask) * h_c
        self._h_flat = h_flat.detach()
        # 4) forecast + precip fusion
        h_out = h_flat.view(B, N, -1)
        raw   = self.predict(h_out).permute(0,2,1).unsqueeze(1)
        future_adj = self.future_conv(future_precip)
        fusion_in  = torch.cat([raw, future_adj], dim=1)
        fusion_out = self.fusion_conv(fusion_in)
        return fusion_out.squeeze(1)  # (B, T_future, N)
