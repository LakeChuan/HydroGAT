import torch
import torch.nn as nn
import dgl
from dgl.nn.pytorch.conv import ChebConv


class GConvGRU(nn.Module):
    """
    A DGL implementation of PyG-Temporal's GConvGRU cell, using ChebConv for graph-aware gating.
    """
    def __init__(self, in_feats, hidden_feats, K):
        super(GConvGRU, self).__init__()
        self.K = K
        # update gate
        self.conv_z = ChebConv(in_feats + hidden_feats, hidden_feats, K)
        # reset gate
        self.conv_r = ChebConv(in_feats + hidden_feats, hidden_feats, K)
        # candidate hidden
        self.conv_h = ChebConv(in_feats + hidden_feats, hidden_feats, K)

    def forward(self, graph, x, h_prev):
        # graph: a (batched) DGLGraph
        # x:   node features at current time, shape (batch_nodes, in_feats)
        # h_prev: previous hidden,    shape (batch_nodes, hidden_feats)
        cat_xh = torch.cat([x, h_prev], dim=-1)
        z = torch.sigmoid(self.conv_z(graph, cat_xh))
        r = torch.sigmoid(self.conv_r(graph, cat_xh))
        r_h = r * h_prev
        cat_xrh = torch.cat([x, r_h], dim=-1)
        h_tilde = torch.tanh(self.conv_h(graph, cat_xrh))
        h_next = (1 - z) * h_prev + z * h_tilde
        return h_next


class RecurrentGCN(nn.Module):
    """
    DGL-based counterpart to RecurrentGCN2 using a GConvGRU cell.
    Signature matches STGCN_WAVE: forward(past_inputs, future_precip, g)
    - past_inputs: (B, C_in, T_past, N)
    - future_precip: untouched (B,1,T_future,N)
    - g: a DGLGraph
    Returns: (B, T_future, N)
    """
    def __init__(self, C_in, T_past, T_future, hidden, K, device):
        super(RecurrentGCN, self).__init__()
        self.device = device
        self.hidden = hidden
        # project raw features → hidden space
        self.input_proj = nn.Linear(C_in, hidden)
        # our GConvGRU cell
        self.rnn_cell = GConvGRU(hidden, hidden, K)
        # final projection to forecast window
        self.output_proj = nn.Linear(hidden, T_future)

    def forward(self, past_inputs, future_precip, g):
        B, C_in, T_past, N = past_inputs.shape
        # batch the graph B times
        g_b = dgl.batch([g] * B).to(self.device)
        # reshape past_inputs to sequence of node-features
        # (B, T_past, N, C_in)
        seq = past_inputs.permute(0, 2, 3, 1)
        # initialize hidden state
        h = torch.zeros(B * N, self.hidden, device=self.device)
        # iterate over time
        for t in range(T_past):
            x_t = seq[:, t, :, :].reshape(B * N, C_in)
            h_in = self.input_proj(x_t)
            h = self.rnn_cell(g_b, h_in, h)
        # project final hidden to forecast
        out = self.output_proj(h)  # (B*N, T_future)
        # reshape to (B, T_future, N)
        return out.view(B, N, -1).permute(0, 2, 1)
