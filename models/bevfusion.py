"""
BEVFusion — Full pipeline.

cameras (B, N, 3, H, W) + lidar points + calibration
    → 3D detections + BEV segmentation
"""

import torch
from torch import nn

from models.backbone.resnet50 import ResNet50Backbone
from models.neck.fpn import FPN
from models.neck.lift_splat import DepthLSSTransform
from models.lidar_encoder import SECONDBackbone, voxelize
from models.fuse.conv_fuser import ConvFuser
from models.decoder import BEVDecoder
from models.head.det_head import TransFusionHead


class BEVFusion(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()

        # Camera branch
        self.backbone = ResNet50Backbone(out_indices=(1, 2, 3))
        self.neck = FPN(in_channels=(512, 1024, 2048), out_channels=256)
        self.lss = DepthLSSTransform()

        # LiDAR branch
        self.lidar_backbone = SECONDBackbone(
            in_channels=5,
            sparse_shape=(41, 1440, 1440),
        )

        # Fusion
        self.fuser = ConvFuser(in_channels=(80, 256), out_channels=256)

        # Decoder + heads
        self.decoder = BEVDecoder()
        self.det_head = TransFusionHead()

        # LiDAR voxelization params
        self.voxel_size = [0.075, 0.075, 0.2]
        self.point_cloud_range = [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]

    def forward(self, images, points, depth_img, calibration, skip_lidar=False):
        """
        Args:
            images:      (B, N, 3, 256, 704)
            points:      list of (N_i, 5) tensors, one per batch
            depth_img:   (B, N, 1, 256, 704) — projected LiDAR depth
            calibration: dict with camera2lidar, intrinsics, etc.

        Returns:
            dict with detections and segmentation
        """
        B, N = images.shape[:2]

        # Camera branch
        imgs = images.view(B * N, 3, 256, 704)
        cam_feats = self.backbone(imgs)
        cam_feats = self.neck(cam_feats)
        cam_feats = cam_feats.view(B, N, 256, 32, 88)
        cam_bev = self.lss(cam_feats, depth_img, calibration)

        if skip_lidar:
            # Use zeros as placeholder for LiDAR BEV
            lidar_bev = torch.zeros(B, 256, 180, 180, device=images.device)
            print("  [WARNING] LiDAR branch skipped — using zeros")
        else:
            # LiDAR branch
            lidar_feats = []
            for b in range(B):
                vf, vc = voxelize(points[b], self.voxel_size, self.point_cloud_range)
                batch_col = torch.full((vc.shape[0], 1), b, dtype=torch.int32, device=vc.device)
                vc = torch.cat([batch_col, vc], dim=1)
                lidar_feats.append((vf, vc))

            all_feats = torch.cat([lf[0] for lf in lidar_feats], dim=0)
            all_coords = torch.cat([lf[1] for lf in lidar_feats], dim=0)
            lidar_bev = self.lidar_backbone(all_feats, all_coords, B)
            lidar_bev = lidar_bev.transpose(2, 3)
            print(f"  lidar_bev: {lidar_bev.shape}")
        fused = self.fuser(cam_bev, lidar_bev)
        x = self.decoder(fused)

        detections = self.det_head(x)
        # segmentation = self.seg_head(x)

        return {"detections": detections}

    def load_pretrained(self, checkpoint_path: str):
        """Load all weights from single checkpoint."""
        print(f"Loading checkpoint: {checkpoint_path}")
        self.backbone.load_pretrained(checkpoint_path)
        self.neck.load_pretrained(checkpoint_path)
        self.lss.load_pretrained(checkpoint_path)
        self.lidar_backbone.load_pretrained(checkpoint_path)
        self.fuser.load_pretrained(checkpoint_path)
        self.decoder.load_pretrained(checkpoint_path)
        self.det_head.load_pretrained(checkpoint_path)
        print("All modules loaded.")