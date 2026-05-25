"""
BEV Decoder: GeneralizedResNet backbone + LSSFPN neck.

Input:  (B, 256, 180, 180) from fuser
Output: (B, 512, 180, 180) for heads
"""

import torch
from torch import nn


def make_block(in_channels, out_channels, num_convs, stride):
    layers = []
    for i in range(num_convs):
        s = stride if i == 0 else 1
        c_in = in_channels if i == 0 else out_channels
        layers.extend([
            nn.Conv2d(c_in, out_channels, 3, stride=s, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        ])
    return nn.Sequential(*layers)


class BEVDecoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = nn.ModuleDict({
            "blocks": nn.ModuleList([
                make_block(256, 128, num_convs=6, stride=1),  # (128, 180, 180) — NO downsample
                make_block(128, 256, num_convs=6, stride=2),  # (256, 90, 90)
            ])
        })

        self.neck = nn.ModuleDict({
            "deblocks": nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(128, 256, 1, bias=False),
                    nn.BatchNorm2d(256),
                    nn.ReLU(True),
                ),
                nn.Sequential(
                    nn.ConvTranspose2d(256, 256, 2, stride=2, bias=False),
                    nn.BatchNorm2d(256),
                    nn.ReLU(True),
                ),
            ])
        })

    def forward(self, x):
        block_outputs = []
        for block in self.backbone["blocks"]:
            x = block(x)
            block_outputs.append(x)

        p0 = self.neck["deblocks"][0](block_outputs[0])  # (256, 180, 180)
        p1 = self.neck["deblocks"][1](block_outputs[1])  # (256, 90→180, 180)

        out = torch.cat([p0, p1], dim=1)  # (512, 180, 180)
        return out

    def load_pretrained(self, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]
        prefix = "decoder."
        dec_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        missing, unexpected = self.load_state_dict(dec_sd, strict=True)
        print(f"Decoder loaded: {len(dec_sd)} params, "
              f"missing={len(missing)}, unexpected={len(unexpected)}")
        return missing, unexpected