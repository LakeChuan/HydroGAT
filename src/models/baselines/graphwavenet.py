import torch
import torch.nn as nn
import dgl
import dgl.function as fn

class DiffusionGraphConv(nn.Module):
    def __init__(self, in_feats, out_feats, K):
        super().__init__()
        self.K = K
        self.theta = nn.ParameterList([
            nn.Parameter(torch.Tensor(in_feats, out_feats))
            for _ in range(2 * K + 1)
        ])
        self.reset_parameters()

    def reset_parameters(self):
        for p in self.theta:
            nn.init.xavier_uniform_(p)

    def forward(self, g, x):
        with g.local_scope():
            degs = g.in_degrees().float().clamp(min=1).to(x.device)
            norm = degs.pow(-1).unsqueeze(1)

            out = x @ self.theta[0]
            x_prev = x
            for k in range(1, self.K + 1):
                # forward diffusion
                g.ndata['h'] = x_prev
                g.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h1'))
                h_fwd = g.ndata.pop('h1') * norm
                out   = out + (h_fwd @ self.theta[k])

                # backward diffusion
                g_rev = dgl.reverse(g, copy_ndata=False)
                g_rev.ndata['h'] = x_prev
                g_rev.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h2'))
                h_bwd = g_rev.ndata.pop('h2') * norm
                out   = out + (h_bwd @ self.theta[k + self.K])

                x_prev = h_fwd

            return out


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dilation):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch,
            kernel_size=(2,1),
            dilation=(dilation,1),
            padding=(dilation,0)
        )
        self.relu = nn.ReLU()
        self.dilation = dilation

    def forward(self, x):
        # x: (B, C, T, N)
        # pad only on “top” of time dim
        pad = (0, 0, self.dilation, 0)
        x = nn.functional.pad(x, pad)
        return self.relu(self.conv(x))


class GraphWaveNet(nn.Module):
    def __init__(self, C_in, T_past, T_future, hidden_dim, K, layers, device):
        super().__init__()
        self.device   = device
        self.hidden_dim = hidden_dim
        self.T_past   = T_past
        self.T_future = T_future

        # 1) diffusion conv
        self.gc = DiffusionGraphConv(C_in, hidden_dim, K)

        # 2) temporal conv stack
        #    keep track of dilations so we can compute final time dim
        self.dilations = [2**i for i in range(layers)]
        self.tcn = nn.ModuleList([
            TCNBlock(hidden_dim, hidden_dim, d)
            for d in self.dilations
        ])

        # 3) collapse channel → 1
        self.output_conv = nn.Conv2d(hidden_dim, 1, kernel_size=(1,1))

        # 4) figure out the time‐dim *after* all TCNBlocks:
        #    each block adds 2*d to T_past, so total increment is 2*sum(dilations)
        T_dash = T_past + 2 * sum(self.dilations)

        # 5) projection layer from T_dash → T_future
        self.proj = nn.Linear(T_dash, T_future)

        # and move to device
        self.to(device)

    def forward(self, past_inputs, future_precip, g):
        """
        past_inputs:  (B, C_in, T_past,    N)
        future_precip:(B, C_precip, T_future, N)
        returns:      (B, T_future, N)
        """
        B, C_in, T_past, N = past_inputs.shape
        # batch the graph
        g_b = dgl.batch([g] * B).to(self.device)

        # -- graph‐conv at each time slice --
        h_slices = []
        for t in range(T_past):
            x_t = past_inputs[:, :, t, :].permute(0,2,1).reshape(B*N, C_in)
            h_t = self.gc(g_b, x_t)                   # (B*N, hidden_dim)
            h_t = h_t.view(B, N, self.hidden_dim)     # (B, N, hidden_dim)
            h_slices.append(h_t)

        # stack → (B, hidden_dim, T_past, N)
        h = torch.stack(h_slices, dim=2).permute(0,3,2,1)

        # -- temporal conv stack --
        for block in self.tcn:
            h = block(h)

        # collapse channels → 1: (B, T_dash, N)
        out = self.output_conv(h).squeeze(1)

        # project to forecast window
        # flatten to (B*N, T_dash)
        flat = out.permute(0,2,1).reshape(B*N, -1)
        flat = self.proj(flat)                     # (B*N, T_future)

        # reshape → (B, T_future, N)
        result = flat.view(B, N, self.T_future).permute(0,2,1)

        # if you want to bound outputs to [0,1], uncomment:
        # result = torch.sigmoid(result)

        return result.to(self.device)
