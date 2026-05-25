"""
ResNet-50 camera backbone.

Input:  (B*N, 3, H, W)
Output: list of feature maps at selected stages
        out_indices=[1,2,3] →
          C3: (B*N, 512,  H/8,  W/8)
          C4: (B*N, 1024, H/16, W/16)
          C5: (B*N, 2048, H/32, W/32)

Weight key mapping:
  checkpoint: encoders.camera.backbone.conv1.weight
  ours:       stem.0.weight  (via torchvision resnet50)

  checkpoint: encoders.camera.backbone.layer1.0.conv1.weight
  ours:       stages.0.0.conv1.weight
"""

import torch
from torch import nn
from torchvision.models import resnet50


class ResNet50Backbone(nn.Module):
    def __init__(self, out_indices=(1, 2, 3)):
        super().__init__()
        self.out_indices = out_indices

        r = resnet50(weights=None)
        self.conv1 = r.conv1
        self.bn1 = r.bn1
        self.relu = r.relu
        self.maxpool = r.maxpool
        self.layer1 = r.layer1
        self.layer2 = r.layer2
        self.layer3 = r.layer3
        self.layer4 = r.layer4

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        outputs = []
        for i, layer in enumerate([self.layer1, self.layer2, self.layer3, self.layer4]):
            x = layer(x)
            if i in self.out_indices:
                outputs.append(x)
        return outputs

    def load_pretrained(self, checkpoint_path: str):
        """Load weights from NVIDIA BEVFusion checkpoint."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]

        # Extract only camera backbone keys, strip prefix
        prefix = "encoders.camera.backbone."
        backbone_sd = {}
        for k, v in sd.items():
            if k.startswith(prefix):
                new_key = k[len(prefix):]
                backbone_sd[new_key] = v

        missing, unexpected = self.load_state_dict(backbone_sd, strict=True)
        print(f"Backbone loaded: {len(backbone_sd)} params, "
              f"missing={len(missing)}, unexpected={len(unexpected)}")
        return missing, unexpected