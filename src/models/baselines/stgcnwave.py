import torch
import torch.nn.functional as F
from dgl.nn.pytorch.conv import ChebConv

class TemporalConvLayer(torch.nn.Module):
    def __init__(self, c_in, c_out, dia=1):
        super().__init__()
        # No built-in padding in the conv itself:
        self.conv = torch.nn.Conv2d(
            c_in, c_out, kernel_size=(2, 1),
            stride=1, dilation=dia, padding=(0, 0)
        )
        self.dia = dia

    def forward(self, x):
        # x: (B, C, T, N)
        # Pad *only* on the “top” of the time dimension by `dia`:
        # F.pad takes pads as (w_left,w_right, h_top,h_bottom).
        x = F.pad(x, (0, 0, self.dia, 0))
        out = self.conv(x)
        return torch.relu(out)

class SpatioConvLayer(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gc = ChebConv(c, c, 3)

    def forward(self, x, g):
        B, C, T, N = x.shape
        x_bt = x.permute(0, 2, 3, 1).contiguous()  # (B, T, N, C)
        out_ts = []
        for t in range(T):
            h = [ self.gc(g, x_bt[b, t]) for b in range(B) ]  # list of (N,C)
            out_ts.append(torch.stack(h, dim=0))              # (B, N, C)
        out = torch.stack(out_ts, dim=1)  # (B, T, N, C)
        return out.permute(0, 3, 1, 2).contiguous()  # (B, C, T, N)

class OutputLayer(torch.nn.Module):
    def __init__(self, c, T):
        super().__init__()
        self.tconv1 = torch.nn.Conv2d(c, c, kernel_size=(T, 1),
                                      stride=1, dilation=1, padding=(0, 0))
        self.ln     = torch.nn.LayerNorm([c])
        self.tconv2 = torch.nn.Conv2d(c, 1, kernel_size=(1, 1),
                                      stride=1, dilation=1, padding=(0, 0))

    def forward(self, x):
        x = self.tconv1(x)
        x = self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.tconv2(x)

class STGCN_WAVE(torch.nn.Module):
    def __init__(self, c, bw_size, fw_size, device, control_str="TST"):
        super().__init__()
        cnt, diapower = 0, 0
        self.layers = torch.nn.ModuleList()
        self.control_str = control_str

        # build T/S blocks
        for ch in control_str:
            if ch == "T":
                d = 2**diapower
                self.layers.append(TemporalConvLayer(c[cnt], c[cnt+1], dia=d))
                diapower += 1; cnt += 1
            else:
                self.layers.append(SpatioConvLayer(c[cnt]))

        # now the feature‐map length after all T‐blocks is exactly bw_size
        # so kernel‐height T must satisfy: bw_size - (T-1) = fw_size  ⇒  T = bw_size - fw_size + 1
        T = bw_size - fw_size + 1
        assert T >= 1, f"Invalid T = {T}; need fw_size ≤ bw_size"

        self.output      = OutputLayer(c[cnt], T)
        self.future_conv = torch.nn.Conv2d(1, 1, kernel_size=1)
        self.fusion_conv = torch.nn.Sequential(
            torch.nn.Conv2d(2, 8, kernel_size=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(8, 1, kernel_size=1),
        )

        self.to(device)

    def forward(self, past_inputs, future_precip, g):
        x = past_inputs  # (B, C_in, T_past, N)
        for layer, ch in zip(self.layers, self.control_str):
            x = layer(x, g) if ch == "S" else layer(x)
        discharge_pred = self.output(x)           # (B,1,fw_size,N)
        future_adjust  = self.future_conv(future_precip)
        fuse = torch.cat([discharge_pred, future_adjust], dim=1)
        out  = self.fusion_conv(fuse).squeeze(1)  # (B, fw_size, N)
        return out
