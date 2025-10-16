import torch
import torch.nn.functional as F
from dgl.nn.pytorch.conv import ChebConv

class TemporalConvLayer(torch.nn.Module):
    def __init__(self, c_in, c_out, dia=1):
        super().__init__()
        self.conv = torch.nn.Conv2d(
            c_in, c_out,
            kernel_size=(2, 1),
            stride=1, dilation=dia, padding=(0, 0)
        )
        self.dia = dia

    def forward(self, x):
        # x: (B, C, T, N)
        x = F.pad(x, (0, 0, self.dia, 0))  # pad only the time “top”
        return torch.relu(self.conv(x))

class SpatioConvLayer(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gc = ChebConv(c, c, K=3)

    def forward(self, x, g):
        # x: (B, C, T, N)
        B, C, T, N = x.shape
        x_bt = x.permute(0, 2, 3, 1).contiguous()  # (B, T, N, C)
        out_ts = []
        for t in range(T):
            # apply graph conv per batch
            h = [self.gc(g, x_bt[b, t]) for b in range(B)]  # list of (N, C)
            out_ts.append(torch.stack(h, dim=0))            # (B, N, C)
        # back to (B, C, T, N)
        return torch.stack(out_ts, dim=1).permute(0, 3, 1, 2).contiguous()

class OutputLayer(torch.nn.Module):
    def __init__(self, c, T_future):
        super().__init__()
        # collapse time dimension from bw_size → fw_size = T_future
        self.tconv1 = torch.nn.Conv2d(c, c, kernel_size=(T_future, 1))
        self.ln     = torch.nn.LayerNorm([c])
        self.tconv2 = torch.nn.Conv2d(c, 1, kernel_size=(1, 1))

    def forward(self, x):
        # x: (B, C, T_past', N)
        x = self.tconv1(x)  #→ (B, C, fw_size, N)
        x = self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.tconv2(x)  #→ (B, 1, fw_size, N)

class STGCN(torch.nn.Module):
    def __init__(self, c, bw_size, fw_size, device, control_str="TST"):
        """
        c: list of channel sizes, length = len(control_str)+1
        bw_size: number of past timesteps
        fw_size: number of future timesteps to predict
        control_str: sequence of 'T' (temporal) and 'S' (spatial) blocks, e.g. "TST"
        """
        super().__init__()
        self.control_str = control_str
        cnt, diapower = 0, 0
        self.layers = torch.nn.ModuleList()

        # build the alternating T/S blocks
        for ch in control_str:
            if ch == "T":
                d = 2**diapower
                self.layers.append(TemporalConvLayer(c[cnt], c[cnt+1], dia=d))
                cnt += 1
                diapower += 1
            else:  # 'S'
                self.layers.append(SpatioConvLayer(c[cnt]))

        # compute temporal kernel height so that
        # bw_size - (T_future - 1) = fw_size  ⇒  T_future = bw_size - fw_size + 1
        T_future = bw_size - fw_size + 1
        assert T_future >= 1, "fw_size must be ≤ bw_size"

        # final output layer
        self.output = OutputLayer(c[cnt], T_future)

        self.to(device)

    def forward(self, past_inputs, future_precip, g):
        """
        past_inputs:    (B, C_in, bw_size, N)
        future_precip:  ignored (kept for signature compatibility)
        g:              DGLGraph
        returns:        (B, fw_size, N)
        """
        x = past_inputs
        for layer, ch in zip(self.layers, self.control_str):
            x = layer(x) if ch == "T" else layer(x, g)

        # discharge_pred: (B, 1, fw_size, N)
        discharge_pred = self.output(x)

        # drop the channel dim → (B, fw_size, N)
        return discharge_pred.squeeze(1)
