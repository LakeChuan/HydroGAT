import math
import torch
from dgl.nn.pytorch.conv import ChebConv


class TemporalConvLayer(torch.nn.Module):
    """Temporal convolution layer.
    arguments
    ---------
    c_in : int
        The number of input channels (features)
    c_out : int
        The number of output channels (features)
    dia : int
        The dilation size
    """

    def __init__(self, c_in, c_out, dia=1):
        super(TemporalConvLayer, self).__init__()
        self.c_out = c_out
        self.c_in = c_in
        self.conv = torch.nn.Conv2d(
            c_in, c_out, (2, 1), 1, dilation=dia, padding=(0, 0)
        )

    def forward(self, x):
        # print("Temporal (inp):", x.shape)
        conv_out = self.conv(x)
        # print("Temporal (conv):", conv_out.shape)
        relu_out = torch.relu(conv_out) 
        # print("Temporal (relu):", relu_out.shape)
        return relu_out

class SpatioConvLayer(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gc = ChebConv(c, c, 3)

    def forward(self, x, g):
        # x: (B, C, T, N)
        B, C, T, N = x.shape

        # move time next to batch: (B, T, N, C)
        x_bt = x.permute(0, 2, 3, 1).contiguous()

        out_ts = []
        for t in range(T):
            # per-timestep slice: (B, N, C)
            h_bt = x_bt[:, t, :, :]  

            # apply ChebConv to each batch element
            h_out = []
            for b in range(B):
                # h_bt[b]: (N, C)
                h_node = self.gc(g, h_bt[b])  # → (N, C)
                h_out.append(h_node)
            # stack back to (B, N, C)
            h_out = torch.stack(h_out, dim=0)
            out_ts.append(h_out)

        # stack over time → (B, T, N, C)
        out = torch.stack(out_ts, dim=1)

        # permute back to (B, C, T, N)
        return out.permute(0, 3, 1, 2).contiguous()


class OutputLayer(torch.nn.Module):
    def __init__(self, c, T):
        super(OutputLayer, self).__init__()
        out = 1
        self.tconv1 = torch.nn.Conv2d(c, c, (T, 1), 1, dilation=1, padding=(0, 0))
        self.ln = torch.nn.LayerNorm([c])
        self.tconv2 = torch.nn.Conv2d(c, out, (1, 1), 1, dilation=1, padding=(0, 0))
        # self.fc = FullyConvLayer(out)

    def forward(self, x):
        # print("X (inp):", x.shape)
        x_t1 = self.tconv1(x)
        # print(x_t1.permute(0, 2, 3, 1).shape)
        # print("X_T1:", x_t1.shape)
        x_ln = self.ln(x_t1.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        # print("X_LN:", x_ln.shape)
        x_t2 = self.tconv2(x_ln)
        # print("X_T2:", x_t2.shape)
        # sys.exit(1)
        return x_t2
        # return self.fc(x_t2)


class STGCN_WAVE(torch.nn.Module):
    def __init__(self, c, bw_size, fw_size, device, control_str="TST"):
        super().__init__()
        self.control_str = control_str
        cnt, diapower = 0, 0
        self.layers = torch.nn.ModuleList()
        # build alternating T / S blocks
        for ch in control_str:
            if ch == "T":
                self.layers.append(TemporalConvLayer(c[cnt], c[cnt+1], dia=2**diapower))
                diapower += 1
                cnt += 1
            else:  # "S"
                self.layers.append(SpatioConvLayer(c[cnt]))
        # temporal-branch output conv
        self.output = OutputLayer(c[cnt], bw_size - fw_size + 2 - 2**diapower)
        # future-precip branch
        self.future_conv = torch.nn.Conv2d(1, 1, kernel_size=1)
        # fusion module
        self.fusion_conv = torch.nn.Sequential(
            torch.nn.Conv2d(2, 8, kernel_size=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(8, 1, kernel_size=1)
        )
        self.to(device)

    def forward(self, past_inputs, future_precip, g):
        """
        Args:
          past_inputs: (B, C_in, T_past, N)
          future_precip: (B, 1, T_future, N)
          g: DGLGraph
        Returns:
          final_pred: (B, T_future, N)
        """
        x = past_inputs
        # run through T/S layers
        for layer, ch in zip(self.layers, self.control_str):
            if ch == "S":
                x = layer(x, g)
            else:  # "T"
                x = layer(x)
        # temporal branch prediction: (B, 1, T_future, N)
        discharge_pred = self.output(x)
        # future precip adjustment: (B,1,T_future,N)
        future_adjust = self.future_conv(future_precip)
        # fuse the two: (B,2,T_future,N) → (B,1,T_future,N)
        fusion_in = torch.cat([discharge_pred, future_adjust], dim=1)
        fusion_out = self.fusion_conv(fusion_in)
        # squeeze channel dim → (B, T_future, N)
        return fusion_out.squeeze(1)
