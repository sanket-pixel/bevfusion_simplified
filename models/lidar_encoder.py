"""
LiDAR encoder: SECOND sparse 3D backbone.

Pipeline:
    raw points → voxelize → sparse 3D convs → dense BEV

Weight structure from checkpoint:
    conv_input:      SparseConv3d(5→16, 3×3×3)
    encoder_layer1:  2× ResBlock(16) + downsample(16→32, stride=2)
    encoder_layer2:  2× ResBlock(32) + downsample(32→64, stride=2)
    encoder_layer3:  2× ResBlock(64) + downsample(64→128, stride=2)
    encoder_layer4:  2× ResBlock(128), no downsample
    conv_out:        SparseConv3d(128→128, (3,1,1), stride=(2,1,1))
                     collapses Z from 6→2, then flatten: 128*2 = 256

Input:  list of (N_i, 5) point clouds [x, y, z, intensity, ring]
Output: (B, 256, 180, 180) dense BEV feature map
"""

import torch
from torch import nn
from torch.nn import functional as F

try:
    import spconv.pytorch as spconv
    HAS_SPCONV = True
except ImportError:
    HAS_SPCONV = False
    print("WARNING: spconv not installed. LiDAR encoder will not work.")


class SparseResBlock(nn.Module):
    """Sparse 3D residual block: conv1→bn1→relu→conv2→bn2→(+skip)→relu"""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = spconv.SubMConv3d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = spconv.SubMConv3d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        identity = x.features
        out = self.conv1(x)
        out = out.replace_feature(F.relu(self.bn1(out.features)))
        out = self.conv2(out)
        out = out.replace_feature(F.relu(self.bn2(out.features) + identity))
        return out


class SECONDBackbone(nn.Module):
    """
    Sparse 3D encoder from SECOND (Yan et al.).

    sparse_shape: voxel grid dimensions [X, Y, Z] = [1440, 1440, 41]
    After 3× stride-2 downsamples: [180, 180, 6]
    conv_out collapses Z from 6→2
    Flatten Z into channels: 128 * 2 = 256
    """

    def __init__(self, in_channels=5, sparse_shape=(1440, 1440, 41)):
        super().__init__()
        self.sparse_shape = sparse_shape

        # Input conv: 5 → 16
        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(in_channels, 16, 3, padding=1, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(True),
        )

        # Encoder layers
        self.encoder_layers = nn.ModuleDict({
            "encoder_layer1": nn.ModuleList([
                SparseResBlock(16),
                SparseResBlock(16),
                spconv.SparseSequential(
                    spconv.SparseConv3d(16, 32, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm1d(32),
                    nn.ReLU(True),
                ),
            ]),
            "encoder_layer2": nn.ModuleList([
                SparseResBlock(32),
                SparseResBlock(32),
                spconv.SparseSequential(
                    spconv.SparseConv3d(32, 64, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm1d(64),
                    nn.ReLU(True),
                ),
            ]),
            "encoder_layer3": nn.ModuleList([
                SparseResBlock(64),
                SparseResBlock(64),
                spconv.SparseSequential(
                    spconv.SparseConv3d(64, 128, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm1d(128),
                    nn.ReLU(True),
                ),
            ]),
            "encoder_layer4": nn.ModuleList([
                SparseResBlock(128),
                SparseResBlock(128),
                # No downsample for layer4
            ]),
        })

        # Output conv: collapse Z dimension
        # kernel (3,1,1) stride (2,1,1): Z goes 6→2
        self.conv_out = spconv.SparseSequential(
            spconv.SparseConv3d(128, 128, (3, 1, 1), stride=(2, 1, 1), bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
        )
    def forward(self, voxel_features, voxel_coords, batch_size):
        """
        Args:
            voxel_features: (N_voxels, 5) — mean features per voxel
            voxel_coords: (N_voxels, 4) — (batch_idx, z, y, x)
            batch_size: int

        Returns:
            (B, 256, 180, 180) — dense BEV features
        """
        # Build sparse tensor
        x = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size,
        )

        # Input conv
        x = self.conv_input(x)

        # Encoder layers
        for layer_name in ["encoder_layer1", "encoder_layer2",
                           "encoder_layer3", "encoder_layer4"]:
            layer = self.encoder_layers[layer_name]
            for module in layer:
                x = module(x)

        # Output conv (collapse Z)
        x = self.conv_out(x)

        # Sparse → Dense: (B, C, Z, Y, X)
        dense = x.dense()

        # Flatten Z into channels: (B, C, Z, Y, X) → (B, C*Z, Y, X)
        B, C, Z, Y, X = dense.shape
        bev = dense.reshape(B, C * Z, Y, X)

        return bev

    def load_pretrained(self, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]

        prefix = "encoders.lidar.backbone."
        lidar_sd = {}
        for k, v in sd.items():
            if k.startswith(prefix):
                new_key = k[len(prefix):]
                if v.dim() == 5 and "weight" in new_key:
                    # v1 format: (kX, kY, kZ, C_in, C_out)
                    # v2 format: (C_out, kZ, kY, kX, C_in)
                    v = v.permute(4, 2, 1, 0, 3)
                lidar_sd[new_key] = v

        missing, unexpected = self.load_state_dict(lidar_sd, strict=True)
        print(f"SECOND loaded: {len(lidar_sd)} params, "
              f"missing={len(missing)}, unexpected={len(unexpected)}")
        return missing, unexpected

def voxelize(points, voxel_size, point_cloud_range, max_points=10, max_voxels=120000):
    """
    Simple PyTorch voxelization. For production, use CUDA kernel.

    Args:
        points: (N, 5) — x, y, z, intensity, ring
        voxel_size: [0.075, 0.075, 0.2]
        point_cloud_range: [-54, -54, -5, 54, 54, 3]
        max_points: max points per voxel (average if exceeded)
        max_voxels: max number of voxels

    Returns:
        voxel_features: (M, 5) — mean features per voxel
        voxel_coords: (M, 3) — (z, y, x) voxel indices
    """
    pc_range = torch.tensor(point_cloud_range[:3], device=points.device)
    vsize = torch.tensor(voxel_size, device=points.device)

    # Filter points within range
    mask = ((points[:, 0] >= point_cloud_range[0]) &
            (points[:, 0] < point_cloud_range[3]) &
            (points[:, 1] >= point_cloud_range[1]) &
            (points[:, 1] < point_cloud_range[4]) &
            (points[:, 2] >= point_cloud_range[2]) &
            (points[:, 2] < point_cloud_range[5]))
    points = points[mask]
    print(f"  [voxelize] points after filter: {points.shape}")

    coords = ((points[:, :3] - pc_range) / vsize).long()  # use long, not int

    # (z, y, x) for spconv
    zyx = coords[:, [2, 1, 0]]

    # Hash with long to avoid overflow
    Nz = round((point_cloud_range[5] - point_cloud_range[2]) / voxel_size[2])
    Ny = round((point_cloud_range[4] - point_cloud_range[1]) / voxel_size[1])
    Nx = round((point_cloud_range[3] - point_cloud_range[0]) / voxel_size[0])
    print(f"  [voxelize] grid: Z={Nz}, Y={Ny}, X={Nx}")

    hash_vals = (zyx[:, 0].long() * Ny * Nx +
                 zyx[:, 1].long() * Nx +
                 zyx[:, 2].long())

    unique_hashes, inverse = torch.unique(hash_vals, return_inverse=True)
    print(f"  [voxelize] unique voxels: {len(unique_hashes)}")

    if len(unique_hashes) > max_voxels:
        unique_hashes = unique_hashes[:max_voxels]
        valid = inverse < max_voxels
        points = points[valid]
        zyx = zyx[valid]
        inverse = inverse[valid]

    # Average features per voxel
    n_voxels = len(unique_hashes)
    voxel_features = torch.zeros(n_voxels, points.shape[1],
                                 dtype=points.dtype, device=points.device)
    voxel_counts = torch.zeros(n_voxels, dtype=torch.float32, device=points.device)

    voxel_features.scatter_add_(0, inverse.unsqueeze(1).expand(-1, points.shape[1]), points)
    voxel_counts.scatter_add_(0, inverse, torch.ones(len(points), device=points.device))
    voxel_features = voxel_features / voxel_counts.unsqueeze(1).clamp(min=1)

    # Get coords for each unique voxel
    first_idx = torch.zeros(n_voxels, dtype=torch.long, device=points.device)
    first_idx.scatter_(0, inverse, torch.arange(len(inverse), device=points.device))
    voxel_coords = zyx[first_idx]

    print(f"  [voxelize] output: feats={voxel_features.shape}, coords={voxel_coords.shape}")
    return voxel_features, voxel_coords.int()