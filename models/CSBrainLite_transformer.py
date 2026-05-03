import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


# Encoder
class CSBrainLiteEncoder(nn.Module):

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward,
        num_layers,
        temporal_kernels,
        region_layout,
        dropout,
        ffn_mode="glu"
    ):
        super().__init__()

        layer = CSBrainLiteBlock(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            temporal_kernels=temporal_kernels,
            region_layout=region_layout,
            dropout=dropout,
            ffn_mode=ffn_mode
        )

        self.layers = nn.ModuleList(
            [copy.deepcopy(layer) for _ in range(num_layers)]
        )


    def forward(self, x):

        for layer in self.layers:
            x = layer(x)

        return x


# Transformer Block 
class CSBrainLiteBlock(nn.Module):

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward,
        temporal_kernels,
        region_layout,
        dropout,
        ffn_mode
    ):
        super().__init__()

        self.temporal = TemporalMixer(
            d_model,
            temporal_kernels,
            dropout
        )

        self.spatial = SpatialMixer(
            d_model,
            region_layout,
            dropout
        )

        self.window_attn = InterWindowAttention(
            d_model,
            nhead,
            dropout
        )

        self.region_attn = SparseRegionAttention(
            d_model,
            nhead,
            region_layout,
            dropout
        )

        self.ffn = FeedForwardBlock(
            d_model,
            dim_feedforward,
            ffn_mode,
            dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.norm5 = nn.LayerNorm(d_model)

        # learnable residual scaling to stabilize training
        # each alpha controls the contribution of a specific module
        self.alpha_t = nn.Parameter(torch.ones(1) * 1e-2)
        self.alpha_s = nn.Parameter(torch.ones(1) * 1e-2)
        self.alpha_w = nn.Parameter(torch.ones(1) * 1e-2)
        self.alpha_r = nn.Parameter(torch.ones(1) * 1e-2)
        self.alpha_f = nn.Parameter(torch.ones(1) * 1e-2)


    def forward(self, x):

        x = x + self.alpha_t * self.temporal(self.norm1(x))
        x = x + self.alpha_s * self.spatial(self.norm2(x))
        x = x + self.alpha_w * self.window_attn(self.norm3(x))
        x = x + self.alpha_r * self.region_attn(self.norm4(x))
        x = x + self.alpha_f * self.ffn(self.norm5(x))

        return x


# Temporal Branch
class TemporalMixer(nn.Module):

    def __init__(self, d_model, kernels, dropout):
        super().__init__()

        self.num_branches = len(kernels)

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    d_model,
                    d_model,
                    kernel_size=k,
                    padding=k // 2,
                ),
                nn.GELU()
            )
            for k in kernels
        ])

        self.fuse = nn.Conv1d(
            d_model * self.num_branches,
            d_model,
            kernel_size=1
        )

        self.dropout = nn.Dropout(dropout)


    def forward(self, x):

        B, C, T, D = x.shape

        # [B, C, T, D] -> [B*C, D, T]
        y = x.reshape(B * C, T, D).transpose(1, 2)

        feats = [m(y) for m in self.branches]   # list of [B*C, D, T]

        out = self.fuse(torch.cat(feats, dim=1))

        out = out.transpose(1, 2).reshape(B, C, T, D)

        return self.dropout(out)


# Spatial Branch
class SpatialMixer(nn.Module):
    def __init__(self, d_model, region_layout, dropout, kernels=(1,3,5)):
        super().__init__()

        self.region_layout = region_layout
        self.kernels = kernels
        self.num_branches = len(kernels)

        self.blocks = nn.ModuleDict()

        if region_layout is not None:
            for name in region_layout.keys():
                self.blocks[name] = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv1d(
                            d_model,
                            d_model,
                            kernel_size=k,
                            padding=0,  
                        ),
                        nn.GELU()
                    )
                    for k in kernels
                ])

        self.fuse = nn.Conv1d(
            d_model * self.num_branches,
            d_model,
            kernel_size=1
        )

        self.dropout = nn.Dropout(dropout)


    def forward(self, x):

        if self.region_layout is None:
            return torch.zeros_like(x)

        B, C, T, D = x.shape
        out = torch.zeros_like(x)

        for name, info in self.region_layout.items():
            s = info["slice"]
            n = info["count"]

            # [B, n, T, D] -> [B*T, D, n]
            xr = x[:, s, :, :]
            xr = xr.permute(0, 2, 3, 1).reshape(B*T, D, n)

            feats = []

            for conv, k in zip(self.blocks[name], self.kernels):

                p = k // 2

                if k > 1:
                    if n == 1:
                        xp = F.pad(xr, (p, p))  # constant
                    else:
                        xp = F.pad(xr, (p, p), mode="circular")
                else:
                    xp = xr

                feats.append(conv(xp))

            fmap = self.fuse(
                torch.cat(feats, dim=1)
            )

            # reshape lại
            fmap = fmap.permute(0, 2, 1).reshape(B, T, n, D)
            fmap = fmap.permute(0, 2, 1, 3)

            out[:, s, :, :] = fmap

        return self.dropout(out)


# Inter-window attention branch
class InterWindowAttention(nn.Module):

    def __init__(self, d_model, nhead, dropout, window_size=5):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True
        )

        self.norm = nn.LayerNorm(d_model)
        self.window_size = window_size


    def forward(self, x):

        B, C, T, D = x.shape

        w = min(T, self.window_size)

        if T % w != 0:
            pad = w - (T % w)
            x = F.pad(x, (0,0,0,pad))
            T2 = T + pad
        else:
            T2 = T

        nw = T2 // w

        # [B, C, T, D] -> [B, C, nw, w, D]
        y = x.reshape(B, C, nw, w, D)

        # -> [B*w*C, nw, D]
        y = y.permute(0, 3, 1, 2, 4).reshape(B * w * C, nw, D)

        # attention
        y = self.attn(y, y, y, need_weights=False)[0]

        y = self.norm(y)

        y = y.reshape(B, w, C, nw, D)
        y = y.permute(0, 2, 3, 1, 4)
        y = y.reshape(B, C, T2, D)

        return y[:, :, :T, :]


# Sparse region attention branch
class SparseRegionAttention(nn.Module):

    def __init__(self, d_model, nhead, region_layout, dropout):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        self.norm = nn.LayerNorm(d_model)
        self.global_proj = nn.Linear(d_model, d_model)

        self.cached_mask = None
        self.region_indices = []

        if region_layout is not None:
            for _, info in region_layout.items():
                s = info["slice"]
                self.region_indices.append(
                    list(range(s.start, s.stop, s.step or 1))
                )


    def build_mask(self, C, device):

        mask = torch.ones(C, C, device=device) * float("-inf")

        G = max(len(ids) for ids in self.region_indices)

        for g in range(G):
            grp = [ids[g % len(ids)] for ids in self.region_indices]
            for i in grp:
                for j in grp:
                    mask[i, j] = 0

        return mask


    def forward(self, x):

        B, C, T, D = x.shape

        if self.cached_mask is None or self.cached_mask.shape[0] != C:
            self.cached_mask = self.build_mask(C, x.device)

        # region global features
        global_feat = torch.zeros_like(x)

        for ids in self.region_indices:
            region_feat = x[:, ids].mean(dim=1, keepdim=True)  # [B,1,T,D]
            global_feat[:, ids] = region_feat.expand(-1, len(ids), -1, -1)

        y = x.permute(0,2,1,3).reshape(B*T, C, D)
        global_feat = global_feat.permute(0,2,1,3).reshape(B*T, C, D)

        # project global
        global_feat = self.global_proj(global_feat)

        y = y + global_feat

        # attention
        y = self.attn(
            y, y, y,
            attn_mask=self.cached_mask,
            need_weights=False
        )[0]

        y = self.norm(y)

        y = y.reshape(B, T, C, D).permute(0,2,1,3)

        return y


# FFN branch
import math

class FeedForwardBlock(nn.Module):

    def __init__(
        self,
        d_model,
        hidden_dim,
        mode,
        dropout
    ):
        super().__init__()

        self.mode = mode
        self.dropout = nn.Dropout(dropout)

        if mode == "linear":

            self.fc1 = nn.Linear(d_model, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, d_model)

        else:
            
            hidden_dim = int(hidden_dim * 2 / 3)

            self.u = nn.Linear(d_model, hidden_dim)
            self.v = nn.Linear(d_model, hidden_dim)
            self.out = nn.Linear(hidden_dim, d_model)


    def forward(self, x):
        h = None
        
        if self.mode == "linear":
            h = F.gelu(self.fc1(x))
            h = self.dropout(h)
            return self.fc2(h)
        
        elif self.mode == "glu":
            h = F.silu(self.u(x)) * self.v(x)
            h = h / math.sqrt(2)

            h = self.dropout(h)

        return self.dropout(self.out(h))
    
    
if __name__ == '__main__':
    pass