import torch
import ast
import torch.nn as nn

from .CSBrainLite import *

from configs.bciciv2a import (
    CHANNEL_NAMES,
    REGION_IDS,
    REGION_TOPOLOGY
)

from utils.montage import (
    build_channel_order,
    reorder_region_ids,
    build_region_layout,
    describe_layout
)

class Model(nn.Module):
    def __init__(self, param):
        super(Model, self).__init__()

        channel_order = build_channel_order(
            REGION_IDS,
            CHANNEL_NAMES,
            REGION_TOPOLOGY
        )

        reordered_regions = reorder_region_ids(
            REGION_IDS,
            channel_order
        )

        region_layout = build_region_layout(
            reordered_regions
        )

        print("Channel order:", channel_order)
        describe_layout(region_layout)

        temporal_kernels = ast.literal_eval(
            param.temporal_kernels
        )

        self.backbone = CSBrainLite(
            in_dim=param.in_dim,
            out_dim=param.out_dim,
            d_model=param.d_model,
            dim_feedforward=param.dim_feedforward,
            n_layer=param.n_layer,
            nhead=param.nhead,
            temporal_kernels=temporal_kernels,
            channel_order=channel_order,
            region_layout=region_layout
        )
        
        if param.use_pretrained_weights:
            map_location = torch.device(f'cuda:{param.cuda}')
            state_dict = torch.load(param.foundation_dir, map_location=map_location)
            # remove "module." prefix
            new_state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
            
            model_state_dict = self.backbone.state_dict()

            # filter matching weights by shape
            matching_dict = {k: v for k, v in new_state_dict.items() if k in model_state_dict and v.size() == model_state_dict[k].size()}

            model_state_dict.update(matching_dict)
            self.backbone.load_state_dict(model_state_dict)

        self.backbone.proj_out = nn.Sequential()
        
        # enable if linear probing
        # for p in self.backbone.parameters():
        #     p.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(22 * 4 * 200, 4 * 200), # bottleneck, need to further upgrade
            nn.ELU(),
            nn.Dropout(param.dropout),
            nn.Linear(4 * 200, 200),
            nn.ELU(),
            nn.Dropout(param.dropout),
            nn.Linear(200, param.num_of_classes)
        )

    def forward(self, x):
        bz, ch_num, seq_len, patch_size = x.shape
        feats = self.backbone(x)
        feats = feats.contiguous().view(bz, ch_num * seq_len * patch_size)

        out = self.classifier(feats)
        return out