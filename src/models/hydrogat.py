import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.nn.pytorch import GATConv, ChebConv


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
    def __init__(self, in_feats: int, hidden_size: int, num_heads: int, conv_type: str, K: int):
        super().__init__()
        self.in_feats = in_feats
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        self.per_head = hidden_size // num_heads
        self.conv_type = conv_type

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
    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, graph) -> torch.Tensor:
        combined = torch.cat([x, h_prev], dim=1)
        if isinstance(self.gc_z, GATConv):
            gates_z = self.gc_z(graph, combined).flatten(1)
        else:
            gates_z = self.gc_z(graph, combined)
        z = torch.sigmoid(gates_z)

        if isinstance(self.gc_r, GATConv):  
            gates_r = self.gc_r(graph, combined).flatten(1)
        else:
            gates_r = self.gc_r(graph, combined)
        r = torch.sigmoid(gates_r)

        combined_r = torch.cat([x, r * h_prev], dim=1)
        if isinstance(self.gc_h, GATConv):
            cand    = self.gc_h(graph, combined_r).flatten(1)
        else:
            cand    = self.gc_h(graph, combined_r)
        h_tilde = torch.tanh(cand)

        return (1 - z) * h_prev + z * h_tilde


class HydroGAT(nn.Module):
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
        target_nodes: torch.Tensor,
        conv_type: str,
        K: int,
        args: None
    ):
        super().__init__()
        self.args = args
        # store edge counts (for bookkeeping)
        self.n_flow_edges  = n_flow_edges
        self.n_catch_edges = n_catch_edges

        flow_sub = graph.edge_type_subgraph([('node','flow','node')])
        catch_sub = graph.edge_type_subgraph([('node','catchment','node')])

        # now collapse each to a plain DGLGraph
        self.g_flow  = dgl.to_homogeneous(flow_sub)
        self.g_catch = dgl.to_homogeneous(catch_sub)

        print("#flow self-loops    :", (self.g_flow.edges()[0] == self.g_flow.edges()[1]).sum().item())
        print("#catchment self-loops:", (self.g_catch.edges()[0] == self.g_catch.edges()[1]).sum().item())


        # temporal attention
        # self.temporal_attn = MultiHeadTemporalAttention(in_feats, t_heads)
        # self.attn_reduce   = nn.Linear(in_feats * t_heads, in_feats)
        self.temporal_trans = TemporalTransformer(
            in_feats, 
            d_model=32, 
            nhead=t_heads, 
            num_layers=1, 
            dropout=0.1,
            window=24)

        # two spatial TGCN branches
        self.cell_flow  = TGCNCell(in_feats, hidden_size, s_heads, conv_type, K)
        self.cell_catch = TGCNCell(in_feats, hidden_size, s_heads, conv_type, K)

        # learnable fusion weight between branches
        # self.alpha = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.zeros(s_heads)) # Learnable alpha for each head

        ## TODO: Uncomment for Tiny MLP
        # self.alpha_fc = nn.Linear(2, s_heads)

        #### TODO: Uncomment for MLP ###### 
        # self.head_gate = nn.Sequential(
        #     nn.Linear(2 * hidden_size, hidden_size),
        #     nn.ReLU(),
        #     # add dropout
        #     nn.Dropout(p=0.2),
        #     nn.Linear(hidden_size, s_heads),    # one logit per head
        # )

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
        

    def forward(self, past_inputs: torch.Tensor, future_precip: torch.Tensor):
        """
        past_inputs: (B, C_in, T_past, N)
        future_precip: (B, 1, T_future, N)
        """
        B, C_in, T_past, N = past_inputs.shape
        is_target_flat = self.is_target.unsqueeze(0).repeat(B, 1).view(-1)  # shape: (B*N,) #NEW
        device = past_inputs.device

        # 0) Temporal attention exactly like old model
        mask   = (past_inputs[:,0] > 0).float()                  
        x_perm = past_inputs.permute(0,2,3,1).contiguous()       
        # x_attn = self.temporal_attn(x_perm, mask)                
        # x_red  = self.attn_reduce(x_attn) 
        x_red = self.temporal_trans(x_perm, mask)                       
        x_seq  = x_red.permute(0,3,1,2).contiguous()              # (B, C_in, T_past, N)

        # 1) batch each subgraph
        g_flow_b  = dgl.batch([self.g_flow]  * B).to(device)
        g_catch_b = dgl.batch([self.g_catch] * B).to(device)

        # 2) init hidden
        h_flat = torch.zeros(B * N, self.cell_flow.hidden_size, device=device)

        # # constant α fusion precompute; moving inside loop so that alpha is no more static
        #### TODO: Uncomment for per-head alpha ######
        alpha = torch.sigmoid(self.alpha)                            # (s_heads,)
        alpha_full = alpha.repeat_interleave(self.per_head) 

        mask_node = is_target_flat.unsqueeze(-1)              # (B*N,1)
        
        # prepare your target‐node mask once
        idx = torch.nonzero(is_target_flat, as_tuple=False).squeeze(-1)  # (17,) 
        # 3) step through time
        seq = x_seq.permute(2, 0, 3, 1).contiguous()              # (T_past, B, N, C_in)
        for t in range(T_past):
            x_t = seq[t].reshape(B * N, C_in)
            h_f = self.cell_flow(x_t, h_flat, g_flow_b)
            h_c = self.cell_catch(x_t, h_flat, g_catch_b) 
            
            ## TODO: Uncomment for Tiny MLP
            # gate_in = past_inputs[:, 0, t].mean(dim=1, keepdim=True)       # (B,1)
            # p_t = past_inputs[:, 0, t].mean(dim=1, keepdim=True)      # mean precip (B,1)
            # q_t = past_inputs[:, 1, t].mean(dim=1, keepdim=True)      # mean past discharge (B,1)
            # gate_in = torch.cat([p_t, q_t], dim=1)                    # (B,2)
            # alpha_t = torch.sigmoid(self.alpha_fc(gate_in))               # (B, s_heads)
            # # alpha_t = 0.1 + 0.8 * torch.sigmoid(z)               # (B, H)
            # alpha_rep = alpha_t.repeat_interleave(self.per_head, dim=1)  # (B, hidden_size)
            # alpha_exp = alpha_rep.unsqueeze(1).expand(-1, N, -1)         # (B, N, hidden_size)
            # alpha_full = alpha_exp.reshape(B * N, self.cell_flow.hidden_size)
            # h_fused = alpha_full * h_f + (1 - alpha_full) * h_c         # (B*N, hidden_size)
            # h_flat  = torch.where(mask_node, h_fused, h_f)

            #### TODO: Uncomment for per-head alpha ######
            # constant, shared-α fusion ONLY on target nodes
            # for time-step specific alpha - hurt performance in long run
            h_fused = (
                alpha_full.unsqueeze(0) * h_f
            + (1 - alpha_full).unsqueeze(0) * h_c
            )                                                      # (B*N, hidden_size)
            h_flat  = torch.where(mask_node, h_fused, h_f) 

            #### TODO: Uncomment for MLP ###### 
            # h_next = h_f.clone()                            # (B*N, d)
            # if idx.numel() > 0:
            #     # gather only target‐node embeddings
            #     hf_t = h_f[idx]  # (num_targets, H)
            #     hc_t = h_c[idx]  # (num_targets, H)

            #     # predict one gate‐logit per head
            #     gate_logits = self.head_gate(torch.cat([hf_t, hc_t], dim=1))
            #     alpha_t     = torch.sigmoid(gate_logits)               # (num_targets, s_heads)

            #     # expand each head‐gate across its head‐dim
            #     alpha_expanded = alpha_t.repeat_interleave(self.per_head, dim=1)  # (num_targets, H)

            #     # blend
            #     fused = alpha_expanded * hf_t + (1 - alpha_expanded) * hc_t
            #     fused = fused.to(h_next.dtype)

            #     # write back
            #     h_next[idx] = fused

            # h_flat = h_next
            ############ ###### ###### ###### ###### ######  

        # 4) forecast + precip fusion
        h_out = h_flat.view(B, N, -1)
        raw   = self.predict(h_out).permute(0,2,1).unsqueeze(1)


        if self.args.sensitivity_analysis:
            noise_std = self.args.noise_std
            noise = torch.randn_like(future_precip) * noise_std
            future_precip = future_precip + noise

        future_adj = self.future_conv(future_precip)
        fusion_in  = torch.cat([raw, future_adj], dim=1)
        fusion_out = self.fusion_conv(fusion_in)
        return fusion_out.squeeze(1)  # (B, T_future, N)
        # raw = self.predict(h_out).permute(0, 2, 1)  # (B, T_future, N)
        # return raw
