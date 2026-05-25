"""
TransFusion detection head — corrected to match original implementation.
"""

import torch
from torch import nn
from torch.nn import functional as F


class PositionEmbeddingLearned(nn.Module):
    def __init__(self, input_dim=2, embed_dim=128):
        super().__init__()
        self.position_embedding_head = nn.Sequential(
            nn.Conv1d(input_dim, embed_dim, 1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(True),
            nn.Conv1d(embed_dim, embed_dim, 1),
        )

    def forward(self, xyz):
        return self.position_embedding_head(xyz)


class TransFusionDecoderLayer(nn.Module):
    """Matches original mmdet3d TransformerDecoderLayer.
    Input/output format: (B, C, N) — NOT (N, B, C)."""

    def __init__(self, d_model=128, nhead=8, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.self_posembed = PositionEmbeddingLearned(2, d_model)
        self.cross_posembed = PositionEmbeddingLearned(2, d_model)

    def with_pos_embed(self, tensor, pos_embed):
        return tensor + pos_embed

    def forward(self, query, key, query_pos, key_pos):
        """
        Args:
            query:     (B, C, num_queries)
            key:       (B, C, H*W) — BEV features
            query_pos: (B, num_queries, 2)
            key_pos:   (B, H*W, 2)
        Returns:
            (B, C, num_queries)
        """
        # Position embeddings: (B, 2, N) → (B, C, N)
        query_pos_embed = self.self_posembed(query_pos.permute(0, 2, 1))  # (B, C, Nq)
        key_pos_embed = self.cross_posembed(key_pos.permute(0, 2, 1))      # (B, C, Nk)

        # Convert to (N, B, C) for nn.MultiheadAttention
        q = query.permute(2, 0, 1)              # (Nq, B, C)
        q_pos = query_pos_embed.permute(2, 0, 1) # (Nq, B, C)
        k = key.permute(2, 0, 1)                # (Nk, B, C)
        k_pos = key_pos_embed.permute(2, 0, 1)  # (Nk, B, C)

        # Self attention: pos on Q and K only
        q2 = self.self_attn(q + q_pos, q + q_pos, q)[0]
        q = self.norm1(q + q2)

        # Cross attention: pos on Q and K only, raw V
        q2 = self.multihead_attn(q + q_pos, k + k_pos, k)[0]
        q = self.norm2(q + q2)

        # FFN
        q2 = self.linear2(F.relu(self.linear1(q)))
        q = self.norm3(q + q2)

        # Back to (B, C, N)
        return q.permute(1, 2, 0)


class ConvBNReLU1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=1):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class ConvBNReLU2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class TransFusionHead(nn.Module):
    def __init__(
        self,
        in_channels=512,
        hidden_dim=128,
        num_classes=10,
        num_queries=200,
        num_heads=8,
        ffn_dim=256,
        nms_kernel_size=3,
        common_heads=None,
        bev_size=(180, 180),
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.bev_size = bev_size
        self.nms_kernel_size = nms_kernel_size

        if common_heads is None:
            common_heads = {
                "center": 2, "height": 1, "dim": 3,
                "rot": 2, "vel": 2, "heatmap": num_classes,
            }

        self.shared_conv = nn.Conv2d(in_channels, hidden_dim, 3, padding=1)

        self.heatmap_head = nn.Sequential(
            ConvBNReLU2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.Conv2d(hidden_dim, num_classes, 3, padding=1),
        )

        self.class_encoding = nn.Conv1d(num_classes, hidden_dim, 1)

        self.decoder = nn.ModuleList([
            TransFusionDecoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=ffn_dim,
                dropout=0.1,
            )
        ])

        self.prediction_heads = nn.ModuleList([
            nn.ModuleDict({
                name: nn.Sequential(
                    ConvBNReLU1d(hidden_dim, 64, 1),
                    nn.Conv1d(64, out_dim, 1),
                )
                for name, out_dim in common_heads.items()
            })
        ])

        # BEV grid positions with +0.5 offset (matches original create_2D_grid)
        H, W = bev_size
        batch_x, batch_y = torch.meshgrid(
            torch.linspace(0, H - 1, H),
            torch.linspace(0, W - 1, W),
            indexing="ij",
        )
        # +0.5 offset as in original
        coord_base = torch.stack([batch_x + 0.5, batch_y + 0.5], dim=0)  # (2, H, W)
        self.register_buffer("bev_pos",
                             coord_base.view(1, 2, -1).permute(0, 2, 1))  # (1, H*W, 2)

    def forward(self, x):
        B = x.shape[0]
        H, W = self.bev_size

        # Shared conv
        feat = self.shared_conv(x)  # (B, 128, H, W)
        feat_flat = feat.view(B, self.hidden_dim, -1)  # (B, 128, H*W)

        # Heatmap
        dense_heatmap = self.heatmap_head(feat)  # (B, 10, H, W)
        heatmap = dense_heatmap.detach().sigmoid()

        # Local NMS on heatmap (max_pool2d)
        padding = self.nms_kernel_size // 2
        local_max = torch.zeros_like(heatmap)
        local_max_inner = F.max_pool2d(
            heatmap, kernel_size=self.nms_kernel_size, stride=1, padding=0
        )
        local_max[:, :, padding:(-padding), padding:(-padding)] = local_max_inner
        # Pedestrian and traffic_cone get no NMS (kernel=1)
        local_max[:, 8] = F.max_pool2d(heatmap[:, 8], kernel_size=1, stride=1, padding=0)
        local_max[:, 9] = F.max_pool2d(heatmap[:, 9], kernel_size=1, stride=1, padding=0)
        heatmap = heatmap * (heatmap == local_max)
        heatmap = heatmap.view(B, self.num_classes, -1)  # (B, 10, H*W)

        # Top-K across ALL classes (flatten classes × spatial)
        _, top_proposals = heatmap.view(B, -1).topk(self.num_queries, dim=-1)
        top_proposals_class = top_proposals // heatmap.shape[-1]  # which class
        top_proposals_index = top_proposals % heatmap.shape[-1]    # which spatial position

        # Gather query features
        query_feat = feat_flat.gather(
            2, top_proposals_index.unsqueeze(1).expand(-1, self.hidden_dim, -1)
        )  # (B, 128, 200)

        # One-hot class encoding (NOT raw heatmap scores)
        one_hot = F.one_hot(top_proposals_class, num_classes=self.num_classes).permute(0, 2, 1).float()
        query_cat = self.class_encoding(one_hot)  # (B, 128, 200)
        query_feat = query_feat + query_cat

        # Query positions from BEV grid (+0.5 offset)
        bev_pos = self.bev_pos.repeat(B, 1, 1).to(x.device)  # (B, H*W, 2)
        query_pos = bev_pos.gather(
            1, top_proposals_index.unsqueeze(-1).expand(-1, -1, 2)
        )  # (B, 200, 2)

        # Store for decode
        self.query_labels = top_proposals_class

        # Transformer decoder
        query_feat = self.decoder[0](query_feat, feat_flat, query_pos, bev_pos)

        # Prediction heads
        preds = {}
        for name, head in self.prediction_heads[0].items():
            preds[name] = head(query_feat)

        # Center = residual + query_pos (absolute grid position)
        preds["center"] = preds["center"] + query_pos.permute(0, 2, 1)

        # Store scores for decode
        preds["query_heatmap_score"] = heatmap.gather(
            2, top_proposals_index.unsqueeze(1).expand(-1, self.num_classes, -1)
        )
        preds["dense_heatmap"] = dense_heatmap

        return [preds]

    def decode(self, preds, score_threshold=0.0):
        """Decode predictions to 3D boxes. Matches TransFusionBBoxCoder."""
        pred = preds[0]
        B = pred["center"].shape[0]

        # Scoring: heatmap * query_heatmap * one_hot_mask
        batch_score = pred["heatmap"].sigmoid()
        one_hot = F.one_hot(self.query_labels, num_classes=self.num_classes).permute(0, 2, 1)
        batch_score = batch_score * pred["query_heatmap_score"] * one_hot

        # BBox decode
        # center is already absolute grid position
        # Convert to meters using voxel_size and out_size_factor
        # voxel_size=0.075, out_size_factor=8 → each grid cell = 0.6m
        # pc_range = [-54, -54]
        voxel_size = 0.075
        out_size_factor = 8
        pc_range_x = -54.0
        pc_range_y = -54.0
        center_factor = voxel_size * out_size_factor  # 0.6m per cell

        results = []
        for b in range(B):
            scores, labels = batch_score[b].max(dim=0)  # (200,)

            cx = pred["center"][b, 0] * center_factor + pc_range_x
            cy = pred["center"][b, 1] * center_factor + pc_range_y
            cz = pred["height"][b, 0] - 1.5

            w = pred["dim"][b, 0].exp()
            l = pred["dim"][b, 1].exp()
            h = pred["dim"][b, 2].exp()

            yaw = torch.atan2(pred["rot"][b, 0], pred["rot"][b, 1])
            vx = pred["vel"][b, 0]
            vy = pred["vel"][b, 1]

            boxes = torch.stack([cx, cy, cz, w, l, h, yaw, vx, vy], dim=1)

            mask = scores > score_threshold
            results.append({
                "boxes_3d": boxes[mask],
                "scores_3d": scores[mask],
                "labels_3d": labels[mask],
            })
        return results

    def load_pretrained(self, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]

        prefix = "heads.object."
        head_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

        missing, unexpected = self.load_state_dict(head_sd, strict=False)
        print(f"TransFusion loaded: {len(head_sd)} params, "
              f"missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            print(f"  Missing: {missing}")
        if unexpected:
            print(f"  Unexpected: {unexpected}")
        return missing, unexpected