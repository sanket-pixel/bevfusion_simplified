"""Sensor fusion: concat + conv. 336 → 256."""
import torch
from torch import nn
from torch.nn import functional as F


class ConvFuser(nn.Module):
    def __init__(self, in_channels=(80, 256), out_channels=256):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(sum(in_channels), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, camera_bev, lidar_bev):
        # Match spatial dims if they differ slightly
        if camera_bev.shape[2:] != lidar_bev.shape[2:]:
            lidar_bev = F.interpolate(lidar_bev, size=camera_bev.shape[2:],
                                       mode="bilinear", align_corners=True)
        return self.fuse(torch.cat([camera_bev, lidar_bev], dim=1))

    def load_pretrained(self, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]
        prefix = "fuser."
        fuser_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        remapped = {"fuse." + k: v for k, v in fuser_sd.items()}
        missing, unexpected = self.load_state_dict(remapped, strict=True)
        print(f"Fuser loaded: {len(remapped)} params, "
              f"missing={len(missing)}, unexpected={len(unexpected)}")
        return missing, unexpected