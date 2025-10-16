import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import GRU, LayerNorm
from dgl.nn.pytorch import GATConv
import dgl

##############################################
# MultiHeadTemporalAttention
##############################################
class MultiHeadTemporalAttention(nn.Module):
    """
    Multi-Head Temporal Attention Layer with query chunking.
    
    Operates on an input of shape (B, T, N, num_feats) and returns
    an output of shape (B, T, N, num_heads * head_dim).
    """
    def __init__(self, num_features, num_heads, query_chunk_size=32, debug=False):
        super(MultiHeadTemporalAttention, self).__init__()
        self.num_heads = num_heads
        self.query_chunk_size = query_chunk_size
        self.query = nn.Linear(num_features, num_features * num_heads, bias=False)
        self.key   = nn.Linear(num_features, num_features * num_heads, bias=False)
        self.value = nn.Linear(num_features, num_features * num_heads, bias=False)
        self.scale_factor = nn.Parameter(torch.ones(1))
        self.debug = debug

    def forward(self, x, precipitation_mask):
        B, T, N, num_feats = x.shape
        if self.debug:
            print("[MHTA] Input x shape:", x.shape)
        H = self.num_heads
        q = self.query(x)
        if self.debug:
            print("[MHTA] After query linear, shape:", q.shape)
        q = q.view(B, T, N, H, -1)
        k = self.key(x).view(B, T, N, H, -1)
        v = self.value(x).view(B, T, N, H, -1)
        head_dim = q.shape[-1]
        scale = math.sqrt(head_dim)
        if precipitation_mask.dim() == 4:
            precipitation_mask = precipitation_mask.squeeze(-1)
        mask_full = precipitation_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T, N)

        outputs = []
        for i in range(0, T, self.query_chunk_size):
            q_chunk = q[:, i:i+self.query_chunk_size, :, :, :]
            q_chunk_size = q_chunk.size(1)
            attn_scores_chunk = torch.einsum("bqnhd,bTnhd->bhqTn", q_chunk, k) / scale
            mask_chunk = mask_full.expand(B, 1, q_chunk_size, T, N)
            attn_scores_chunk = attn_scores_chunk * (1 + mask_chunk)
            attn_weights_chunk = F.softmax(attn_scores_chunk, dim=3) * self.scale_factor
            out_chunk = torch.einsum("bhqTn,bTnhd->bqnhd", attn_weights_chunk, v)
            outputs.append(out_chunk)
            if self.debug:
                print(f"[MHTA] Chunk {i}-{i+q_chunk_size} output shape:", out_chunk.shape)
        out = torch.cat(outputs, dim=1)  # (B, T, N, H, d)
        out = out.contiguous().view(B, T, N, -1)
        if self.debug:
            print("[MHTA] Output shape:", out.shape)
        return out

##############################################
# TemporalConvLayer
##############################################
class TemporalConvLayer(nn.Module):
    def __init__(self, c_in, c_out, fw_size, num_heads, dia=1, gru_in_dim=2, keep_history=False, debug=False):
        """
        Args:
            c_in: number of input channels per node at each timestep (e.g., 2)
            c_out: number of output channels from the convolution (can be larger than 2).
            fw_size: number of future timesteps to produce.
            num_heads: number of attention heads.
            dia: dilation factor for conv.
            gru_in_dim: dimension expected by GRU at each timestep (set to 2 so that each timestep becomes 2-dim).
            keep_history: if True, this block keeps the full sequence instead of cropping.
            debug: if True, print debug statements.
        """
        super(TemporalConvLayer, self).__init__()
        self.attn = MultiHeadTemporalAttention(c_in, num_heads, debug=debug)
        self.conv = nn.Conv2d(
            c_in * num_heads,
            c_out,
            kernel_size=(1, dia),
            stride=1,
            dilation=(1, dia),
            padding=(0, (dia * (dia - 1)) // 2)
        )
        # Projection layer to reduce conv output to exactly gru_in_dim channels per timestep.
        self.proj = nn.Conv2d(c_out, gru_in_dim, kernel_size=1)

        # GRU used as encoder only
        self.gru = GRU(input_size=gru_in_dim, hidden_size=gru_in_dim, batch_first=True)
        # NEW: readout head mapping final hidden state to fw_size timesteps * gru_in_dim features
        self.readout = nn.Linear(gru_in_dim, gru_in_dim * fw_size)

        self.fw_size = fw_size
        self.keep_history = keep_history
        self.debug = debug

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (B, features, T, N) in channels-first format.
               Initially, features should be 2.
        Returns:
            Tensor of shape (B, gru_in_dim, fw_size, N), where gru_in_dim is 2.
        """
        if self.debug:
            print("[TempConv] Input x shape:", x.shape)

        # 1) attention
        precipitation_mask = (x[:, 0:1, :, :] > 0).float().permute(0, 2, 3, 1)  # (B, T, N, 1)
        if self.debug:
            print("[TempConv] Precipitation mask shape:", precipitation_mask.shape)
        x_perm = x.permute(0, 2, 3, 1)  # (B, T, N, features)
        if self.debug:
            print("[TempConv] x permuted for attention shape:", x_perm.shape)
        attn_out = self.attn(x_perm, precipitation_mask)  # (B, T, N, num_heads * features)
        if self.debug:
            print("[TempConv] After attention, shape:", attn_out.shape)

        # 2) conv + projection
        attn_out_cf = attn_out.contiguous().permute(0, 3, 1, 2)  # (B, channels, T, N)
        if self.debug:
            print("[TempConv] After permuting for conv, shape:", attn_out_cf.shape)
        conv_out = F.relu(self.conv(attn_out_cf))  # (B, c_out, T, N)
        if self.debug:
            print("[TempConv] After conv, shape:", conv_out.shape)
        proj_out = self.proj(conv_out)  # (B, gru_in_dim, T, N)
        if self.debug:
            print("[TempConv] After projection, shape:", proj_out.shape)

        # 3) prepare for GRU
        proj_out = proj_out.permute(0, 2, 3, 1).contiguous()  # (B, T, N, dim)
        B, T, N, dim = proj_out.shape
        if self.debug:
            print("[TempConv] Prepared GRU input shape (before view):", proj_out.shape)
        gru_in = proj_out.view(B * N, T, dim)  # (B·N, T, dim)
        if self.debug:
            print("[TempConv] GRU input shape:", gru_in.shape)

        # 4) encode with GRU
        _, h_n = self.gru(gru_in)  # h_n: (1, B·N, dim)
        h_last = h_n.squeeze(0)    # (B·N, dim)
        if self.debug:
            print("[TempConv] GRU final hidden state shape:", h_last.shape)

        # 5) read out all fw_size timesteps at once
        forecast = self.readout(h_last)  # (B·N, fw_size * dim)
        if self.debug:
            print("[TempConv] After readout linear, shape:", forecast.shape)
        forecast = forecast.view(B, N, self.fw_size, dim)  # (B, N, fw_size, dim)
        forecast = forecast.permute(0, 3, 2, 1).contiguous()  # (B, dim, fw_size, N)
        if self.debug:
            print("[TempConv] Final forecast shape:", forecast.shape)

        return forecast


##############################################
# SpatioConvLayerGAT
##############################################
class SpatioConvLayerGAT(nn.Module):
    def __init__(self, in_feats, out_feats, num_heads=1, feat_drop=0.0, attn_drop=0.0, debug=False):
        super(SpatioConvLayerGAT, self).__init__()
        # self.gat = GATConv(in_feats, out_feats, num_heads,
        #                    feat_drop=feat_drop, attn_drop=attn_drop,
        #                    allow_zero_in_degree=True) # Add the edge weights
        self.gat_flow = GATConv(in_feats, out_feats, num_heads, allow_zero_in_degree=True)
        self.gat_catchment = GATConv(in_feats, out_feats, num_heads, allow_zero_in_degree=True)
        self.debug = debug

    def forward(self, x, g, return_attention=False):
        """
        Args:
            x: Tensor of shape (B, features, T, N)
            g: DGLGraph
        Returns:
            Tensor of shape (B, out_feats, T, N)
        """
        if self.debug:
            print("[SpatioConv] Input x shape:", x.shape)
        # Permute to (B, T, N, features)
        x = x.permute(0,2,3,1).contiguous()
        B, T, N, F = x.shape

        # extract your edge_type mask
        et = g.edata["edge_type"]    # shape: (num_edges,)
        flow_mask  = (et == 0)       # original D8 edges
        catch_mask = (et == 1)       # catchment edges

        # build two edge‑subgraphs; preserve_nodes keeps the same node IDs
        g_flow  = dgl.edge_subgraph(g, flow_mask,  relabel_nodes=False)
        g_catch = dgl.edge_subgraph(g, catch_mask, relabel_nodes=False)


        outputs = []
        attn_frames = []

        for t in range(T):
            h_t = x[:, t, :, :]         # (B, N, F)
            out_t = []
            for i in range(B):
                h = h_t[i]              # (N, F)
                # run each GAT on its subgraph
                h_f = self.gat_flow(g_flow,  h)   # (N, out_feats * heads)
                # h_c = self.gat_catchment(g_catch, h)
                if return_attention and t == 0:
                    # ask DGL to return the attention
                    out_c, edge_att = self.gat_catchment(
                        g_catch, h_t[i], get_attention=True
                    )
                    # edge_att: (E_catch, heads, 1)
                    attn_frames.append(edge_att.squeeze(-1))  # -> (E_catch, heads)
                    h_c = out_c
                else:
                    h_c = self.gat_catchment(g_catch, h_t[i])
                # average across heads, then sum the two messages
                h_f = h_f.mean(dim=1)   # (N, out_feats)
                h_c = h_c.mean(dim=1)
                out_t.append(h_f + h_c)

            out_t = torch.stack(out_t, dim=0)    # (B, N, out_feats)
            outputs.append(out_t)

        # back to (B, out_feats, T, N)
        out = torch.stack(outputs, dim=1).permute(0,3,1,2).contiguous()
        if return_attention:
            return out, torch.stack(attn_frames, dim=0)
        else:
            return out

# without catchment edges
# class SpatioConvLayerGAT(nn.Module):
#     def __init__(self, in_feats, out_feats, num_heads=1, feat_drop=0.0, attn_drop=0.0, debug=False):
#         super(SpatioConvLayerGAT, self).__init__()
#         self.gat = GATConv(in_feats, out_feats, num_heads,
#                            feat_drop=feat_drop, attn_drop=attn_drop,
#                            allow_zero_in_degree=True) # Add the edge weights
#         self.debug = debug

#     def forward(self, x, g):
#         """
#         Args:
#             x: Tensor of shape (B, features, T, N)
#             g: DGLGraph
#         Returns:
#             Tensor of shape (B, out_feats, T, N)
#         """
#         if self.debug:
#             print("[SpatioConv] Input x shape:", x.shape)
#         # Permute to (B, T, N, features)
#         x = x.permute(0, 2, 3, 1).contiguous()
#         B, T, N, _ = x.shape
#         outputs = []
#         for t in range(T):
#             x_t = x[:, t, :, :]  # (B, N, features)
#             out_t_list = []
#             for i in range(B):
#                 out_i = self.gat(g, x_t[i])  # (N, out_feats * num_heads)
#                 out_i = out_i.mean(dim=1)     # average over heads -> (N, out_feats)
#                 out_t_list.append(out_i)
#             out_t = torch.stack(out_t_list, dim=0)  # (B, N, out_feats)
#             outputs.append(out_t)
#         out = torch.stack(outputs, dim=1)  # (B, T, N, out_feats)
#         out = out.permute(0, 3, 1, 2).contiguous()  # (B, out_feats, T, N)
#         if self.debug:
#             print("[SpatioConv] Output shape:", out.shape)
#         return out
##############################################
# OutputLayer
##############################################
class OutputLayer(nn.Module):
    def __init__(self, c, T, debug=False):
        """
        Args:
            c: number of input channels.
            T: number of output timesteps.
            debug: if True, print debug info.
        """
        super(OutputLayer, self).__init__()
        self.tconv = nn.Conv2d(c, 1, kernel_size=(1, 1), stride=1, padding=0)
        self.ln = LayerNorm([c])
        self.debug = debug

    def forward(self, x):
        if self.debug:
            print("[OutputLayer] Input x shape:", x.shape)
        x = self.ln(x.permute(0, 2, 3, 1))
        x = x.permute(0, 3, 1, 2)
        x = self.tconv(x)  # (B, 1, T, N)
        if self.debug:
            print("[OutputLayer] Output x shape:", x.shape)
        return x

class HydroNet(nn.Module):
    def __init__(self, c, bw_size, fw_size, s_heads, t_heads, device, control_str="TSTGT", debug=False):
        """
        Args:
            c: list of channel dimensions. For example, c[0] should be 2 (input channels).
            bw_size: number of past timesteps (input window).
            fw_size: number of future timesteps (output window) for the temporal branch.
            num_heads: number of attention heads.
            device: torch.device.
            control_str: string controlling layer order (e.g., "TSTGT").
            debug: if True, print debug statements.
        """
        super(HydroNet, self).__init__()
        self.control_str = control_str
        self.debug = debug
        self.layers = nn.ModuleList()
        cnt, diapower = 0, 0
        for i_layer in control_str:
            first_t = (cnt == 0)
            if i_layer == "T":
                self.layers.append(TemporalConvLayer(c[cnt], c[cnt+1], fw_size, t_heads, dia=2**diapower, gru_in_dim=c[cnt+1], keep_history=first_t, debug=debug))
                diapower += 1
                cnt += 1
            elif i_layer == "S":
                self.layers.append(SpatioConvLayerGAT(c[cnt], c[cnt], num_heads=s_heads, feat_drop=0.1, attn_drop=0.1, debug=debug))
        self.output = OutputLayer(c[cnt], bw_size - fw_size + 2 - 2**diapower, debug=debug)
        # Future precipitation branch: expects input shape (B, 1, output_steps, N)
        self.future_conv = nn.Conv2d(1, 1, kernel_size=1, stride=1, padding=0)
        # Fusion module: combine the past branch output and future adjustment.
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1, stride=1, padding=0)
        )
        if self.debug:
            print("[HydroNet] Initialized with control_str:", control_str)

    def forward(self, past_inputs, future_precip, g, return_attention=False):
        """
        Args:
            past_inputs: Tensor of shape (B, input_steps, N, num_features)
                         (Typically num_features = 2: [precipitation, historical discharge]).
            future_precip: Tensor of shape (B, output_steps, N, 1).
            g: DGLGraph.
        Returns:
            final_pred: Discharge predictions of shape (B, output_steps, N).
        """
        if self.debug:
            print("[HydroNet] past_inputs shape:", past_inputs.shape)
            print("[HydroNet] future_precip shape:", future_precip.shape)

        x = past_inputs
        catchment_attn = None
        # # Permute past_inputs to channels-first: (B, num_features, input_steps, N)
        # x = past_inputs.permute(0, 3, 1, 2)
        # if self.debug:
        #     print("[HydroNet] After permuting past_inputs, shape:", x.shape)
        for i, layer in enumerate(self.layers):
            if isinstance(layer, SpatioConvLayerGAT):
                if self.debug:
                    print(f"[HydroNet] Passing through SpatioConvLayerGAT {i}, x shape:", x.shape)
                if return_attention:
                    # expect layer to return (out_tensor, attn) when asked
                    x, attn = layer(x, g, return_attention=True)
                    # keep the first GAT layer's attention (or replace as needed)
                    if catchment_attn is None:
                        catchment_attn = attn
                else:
                    x = layer(x, g)
            else:
                if self.debug:
                    print(f"[HydroNet] Passing through TemporalConvLayer {i}, x shape:", x.shape)
                x = layer(x)
            if self.debug:
                print(f"[HydroNet] After layer {i}, x shape:", x.shape)
        # x now is the output from the temporal branch.
        discharge_pred = self.output(x)  # (B, 1, output_steps, N)
        if self.debug:
            print("[HydroNet] discharge_pred shape:", discharge_pred.shape)
        # Process future precipitation branch.
        fut = future_precip
        if self.debug:
            print("[HydroNet] After permuting future_precip, shape:", fut.shape)
        future_adjust = self.future_conv(fut)    # (B, 1, output_steps, N)
        if self.debug:
            print("[HydroNet] future_adjust shape:", future_adjust.shape)
        # Fuse the two branches.
        fused = torch.cat([discharge_pred, future_adjust], dim=1)  # (B, 2, output_steps, N)
        if self.debug:
            print("[HydroNet] Fused tensor shape:", fused.shape)
        fusion_out = self.fusion_conv(fused)  # (B, 1, output_steps, N)
        if self.debug:
            print("[HydroNet] Fusion output shape:", fusion_out.shape)
        final_pred = fusion_out.squeeze(1)    # (B, output_steps, N)
        if self.debug:
            print("[HydroNet] Final prediction shape:", final_pred.shape)
        if return_attention:
            return final_pred, catchment_attn
        else:
            return final_pred
