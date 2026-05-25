import torch
from torch import nn
from torch.nn import functional as F


class ConvBN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(True)  # Strictly required to match mmdet3d ConvModule

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class FPN(nn.Module):
    def __init__(self, in_channels=(512, 1024, 2048), out_channels=256):
        super().__init__()

        # lateral_convs[1] takes C4 (1024) + C5 (2048) = 3072
        # lateral_convs[0] takes C3 (512)  + P4 (256)  = 768
        self.lateral_convs = nn.ModuleList([
            ConvBN(in_channels[0] + out_channels, out_channels, 1),
            ConvBN(in_channels[1] + in_channels[2], out_channels, 1),
        ])

        self.fpn_convs = nn.ModuleList([
            ConvBN(out_channels, out_channels, 3, padding=1),
            ConvBN(out_channels, out_channels, 3, padding=1),
        ])

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        c3, c4, c5 = features

        # --- LEVEL 4 (Top) ---
        c5_up = F.interpolate(c5, size=c4.shape[2:], mode="bilinear", align_corners=False)

        # ONNX shows Concat_152 takes c4 first, then c5_up
        x4 = torch.cat([c4, c5_up], dim=1)
        p4 = self.lateral_convs[1](x4)

        # MIT BEVFusion quirk: Refine P4 before passing it down!
        p4 = self.fpn_convs[1](p4)

        # --- LEVEL 3 (Bottom) ---
        p4_up = F.interpolate(p4, size=c3.shape[2:], mode="bilinear", align_corners=False)

        # ONNX shows c3 first, then p4_up
        x3 = torch.cat([c3, p4_up], dim=1)
        p3 = self.lateral_convs[0](x3)
        p3 = self.fpn_convs[0](p3)

        return p3

    def load_pretrained(self, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]

        prefix = "encoders.camera.neck."
        neck_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

        missing, unexpected = self.load_state_dict(neck_sd, strict=True)
        return missing, unexpected