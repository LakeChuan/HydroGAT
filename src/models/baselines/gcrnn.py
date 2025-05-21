# Graph Convolutional Recurrent Neural Networks for WaterDemand Forecasting - https://agupubs.onlinelibrary.wiley.com/doi/epdf/10.1029/2022WR032299
import torch
import torch.nn as nn
import dgl
from dgl.nn.pytorch import GraphConv

class GCRNN(nn.Module):
    """
    Spatio-temporal GCRNN using DGL's built-in GraphConv layers.
    Architecture: K layers of GraphConv -> ReLU, followed by LSTM -> projection.
    """
    def __init__(self, C_in, T_past, T_future, hidden_dim, K, lstm_layers, device):
        super(GCRNN, self).__init__()
        self.C_in = C_in
        self.T_past = T_past
        self.T_future = T_future
        self.hidden_dim = hidden_dim
        self.n_gcn = K
        self.n_lstm_layers = lstm_layers
        self.device = device

        # spatial: stack of GraphConv layers
        self.gcns = nn.ModuleList()
        for i in range(self.n_gcn):
            in_dim = C_in if i == 0 else hidden_dim
            self.gcns.append(GraphConv(in_dim, hidden_dim, norm='both', weight=True, bias=True))

        # temporal: multi-layer LSTM over sequence of node embeddings
        # input_size = hidden_dim, hidden_size = hidden_dim
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=self.n_lstm_layers,
            batch_first=False,
        )

        # final projection from last hidden state to forecast horizon
        self.proj = nn.Linear(hidden_dim, T_future)

        self.to(device)

    def forward(self, past_inputs, future_precip, g):
        """
        past_inputs:  (B, C_in, T_past, N)
        future_precip:(B, C_precip, T_future, N)  # unused here
        returns:      (B, T_future, N)
        """
        B, C_in, T_past, N = past_inputs.shape

        # batch the graph across batch dimension
        g_batched = dgl.batch([g] * B).to(self.device)

        # compute spatial embeddings for each timestep
        embeddings = []  # will hold tensors of shape (B*N, hidden_dim)
        for t in range(T_past):
            # extract features at time t and reshape to (B*N, C_in)
            x_t = past_inputs[:, :, t, :].permute(0, 2, 1).reshape(B * N, C_in).to(self.device)
            # apply each GraphConv + ReLU
            for gcn in self.gcns:
                x_t = gcn(g_batched, x_t)
                x_t = torch.relu(x_t)
            embeddings.append(x_t)

        # stack into shape (T_past, B*N, hidden_dim)
        seq = torch.stack(embeddings, dim=0)

        # temporal encoding via LSTM
        # seq_out: (T_past, B*N, hidden_dim)
        # h_n: (num_layers, B*N, hidden_dim)
        _, (h_n, _) = self.lstm(seq)
        # take last layer's hidden state: (B*N, hidden_dim)
        h_last = h_n[-1]

        # project to forecast horizon: (B*N, T_future)
        out = self.proj(h_last)
        # reshape to (B, T_future, N)
        out = out.view(B, N, self.T_future).permute(0, 2, 1)

        return out
