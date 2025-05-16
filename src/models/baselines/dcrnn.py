import torch
import torch.nn as nn
import dgl
import dgl.function as fn

class DiffusionConv(nn.Module):
    """
    Diffusion convolution layer: sums K-step forward/backward random-walk signals.
    """
    def __init__(self, in_feats, out_feats, K):
        super().__init__()
        self.K = K
        # learnable weights for each diffusion step: [0]=0-step (self), [1..K]=forward, [K+1..2K]=backward
        self.theta = nn.ParameterList([
            nn.Parameter(torch.Tensor(in_feats, out_feats))
            for _ in range(2*K + 1)
        ])
        self.reset_parameters()

    def reset_parameters(self):
        for t in self.theta:
            nn.init.xavier_uniform_(t)

    def forward(self, g, x):
        """
        g: homogeneous DGLGraph (with self-loops added)
        x: node features (N, in_feats)
        returns: (N, out_feats)
        """
        with g.local_scope():
            # precompute degree inverse for normalization
            degs = g.in_degrees().float().clamp(min=1).to(x.device)
            norm = 1.0 / degs

            # 0-step (self)
            out = x @ self.theta[0]
            x_prev = x

            # diffusion steps
            for step in range(1, self.K+1):
                # forward diffusion
                g.ndata['h'] = x_prev
                g.update_all(fn.copy_u('h','m'), fn.sum('m','h1'))
                h_fwd = g.ndata.pop('h1') * norm.unsqueeze(1)
                out = out + (h_fwd @ self.theta[step])

                # backward diffusion on reversed graph
                g_rev = dgl.reverse(g, copy_ndata=False, copy_edata=False)
                g_rev.ndata['h'] = x_prev
                g_rev.update_all(fn.copy_u('h','m'), fn.sum('m','h2'))
                h_bwd = g_rev.ndata.pop('h2') * norm.unsqueeze(1)
                out = out + (h_bwd @ self.theta[step + self.K])

                # prepare next step input (using forward for depth-wise)
                x_prev = h_fwd

            return out


class DCRNNCell(nn.Module):
    """
    DCRNN cell: diffusion convolution + GRU gating.
    """
    def __init__(self, in_feats, hidden_feats, K):
        super().__init__()
        self.hidden_feats = hidden_feats
        # gates: update z, reset r, candidate
        self.diff_z = DiffusionConv(in_feats + hidden_feats, hidden_feats, K)
        self.diff_r = DiffusionConv(in_feats + hidden_feats, hidden_feats, K)
        self.diff_h = DiffusionConv(in_feats + hidden_feats, hidden_feats, K)

    def forward(self, g, x, h_prev):
        # x: (N, in_feats), h_prev: (N, hidden_feats)
        inp = torch.cat([x, h_prev], dim=1)
        z    = torch.sigmoid(self.diff_z(g, inp))
        r    = torch.sigmoid(self.diff_r(g, inp))
        inp2 = torch.cat([x, r * h_prev], dim=1)
        h_tilde = torch.tanh(self.diff_h(g, inp2))
        h = (1 - z) * h_prev + z * h_tilde
        return h


class DCRNN(nn.Module):
    """
    Full DCRNN: stack of DCRNNCells + final projection to forecast horizon.
    Signature: forward(past_inputs, future_precip, g)
      - past_inputs: (B, C_in, T_past, N)
      - future_precip: unused (keep signature)
      - g: DGLGraph
    returns: (B, T_future, N)
    """
    def __init__(self, C_in, T_past, T_future, hidden, K, device):
        super().__init__()
        self.device = device
        self.cell = DCRNNCell(C_in, hidden, K).to(device)
        self.output = nn.Linear(hidden, T_future)

    def forward(self, past_inputs, future_precip, g):
        B, C_in, T_past, N = past_inputs.shape
        # batch graph
        g_b = dgl.batch([g] * B).to(self.device)

        # reshape features: (B, T_past, N, C_in)
        seq = past_inputs.permute(0, 2, 3, 1)
        # initial hidden state
        h = torch.zeros(B * N, self.cell.hidden_feats, device=self.device)

        # temporal unroll
        for t in range(T_past):
            x_t = seq[:, t, :, :].reshape(B * N, C_in)
            h   = self.cell(g_b, x_t, h)

        # project final hidden to forecast
        out = self.output(h)               # (B*N, T_future)
        out = out.view(B, N, -1)           # (B, N, T_future)
        out = out.permute(0, 2, 1)         # (B, T_future, N)
        return out
