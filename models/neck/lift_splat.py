"""
DepthLSS: Camera features + projected LiDAR depth → BEV features.

Pipeline:
  1. dtransform: process projected LiDAR depth (1,256,704) → (64,32,88)
  2. concat with FPN features (256,32,88) → (320,32,88)
  3. depthnet: predict depth distribution + context → (198,32,88)
  4. outer product: depth(118) × context(80) → lifted 3D features
  5. get_geometry: frustum pixel coords → 3D points via calibration
  6. bev_pool: scatter 3D features into BEV grid
  7. downsample: stride-2 conv to reduce BEV resolution
"""

import torch
from torch import nn
from torch.nn import functional as F


def gen_dx_bx(xbound, ybound, zbound):
    dx = torch.Tensor([xbound[2], ybound[2], zbound[2]])
    bx = torch.Tensor([xbound[0] + xbound[2] / 2.0,
                        ybound[0] + ybound[2] / 2.0,
                        zbound[0] + zbound[2] / 2.0])
    nx = torch.LongTensor([round((xbound[1] - xbound[0]) / xbound[2]),
                           round((ybound[1] - ybound[0]) / ybound[2]),
                           round((zbound[1] - zbound[0]) / zbound[2])])
    return dx, bx, nx


class DepthLSSTransform(nn.Module):
    def __init__(
        self,
        in_channels: int = 256,
        out_channels: int = 80,
        image_size=(256, 704),
        feature_size=(32, 88),
        xbound=(-54.0, 54.0, 0.3),
        ybound=(-54.0, 54.0, 0.3),
        zbound=(-10.0, 10.0, 20.0),
        dbound=(1.0, 60.0, 0.5),
        downsample: int = 2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.image_size = image_size
        self.feature_size = feature_size

        # BEV grid params
        dx, bx, nx = gen_dx_bx(xbound, ybound, zbound)
        self.dx = nn.Parameter(dx, requires_grad=False)
        self.bx = nn.Parameter(bx, requires_grad=False)
        self.nx = nn.Parameter(nx, requires_grad=False)

        # Depth bins
        self.D = int((dbound[1] - dbound[0]) / dbound[2])  # 118
        self.C = out_channels                                # 80

        # Frustum: (D, fH, fW, 3) — pixel coords at each depth
        self.frustum = nn.Parameter(self._create_frustum(dbound), requires_grad=False)

        # Depth image transform: (1, H, W) → (64, fH, fW)
        self.dtransform = nn.Sequential(
            nn.Conv2d(1, 8, 1),
            nn.BatchNorm2d(8),
            nn.ReLU(True),
            nn.Conv2d(8, 32, 5, stride=4, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(32, 64, 5, stride=2, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
        )

        # Depth + context prediction: (320, fH, fW) → (198, fH, fW)
        self.depthnet = nn.Sequential(
            nn.Conv2d(in_channels + 64, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(True),
            nn.Conv2d(in_channels, self.D + self.C, 1),
        )

        # BEV downsample (stride 2)
        if downsample > 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, stride=downsample, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
            )
        else:
            self.downsample = nn.Identity()

    def _create_frustum(self, dbound):
        """Create frustum grid: (D, fH, fW, 3) with (u, v, depth) per point."""
        iH, iW = self.image_size
        fH, fW = self.feature_size

        ds = torch.arange(dbound[0], dbound[1], dbound[2]).view(-1, 1, 1).expand(-1, fH, fW)
        D = ds.shape[0]
        xs = torch.linspace(0, iW - 1, fW).view(1, 1, fW).expand(D, fH, fW)
        ys = torch.linspace(0, iH - 1, fH).view(1, fH, 1).expand(D, fH, fW)

        return torch.stack((xs, ys, ds), -1)  # (D, fH, fW, 3)

    def get_geometry(self, camera2lidar_rots, camera2lidar_trans, intrins,
                     post_rots, post_trans, extra_rots=None, extra_trans=None):
        B, N, _ = camera2lidar_trans.shape

        # Undo image augmentation
        points = self.frustum - post_trans.view(B, N, 1, 1, 1, 3)
        points = (torch.inverse(post_rots).view(B, N, 1, 1, 1, 3, 3)
                  .matmul(points.unsqueeze(-1)))

        # Unproject: (u*d, v*d, d)
        points = torch.cat([
            points[:, :, :, :, :, :2] * points[:, :, :, :, :, 2:3],
            points[:, :, :, :, :, 2:3],
        ], dim=5)

        # Camera → LiDAR
        combine = camera2lidar_rots.matmul(torch.inverse(intrins))
        points = combine.view(B, N, 1, 1, 1, 3, 3).matmul(points).squeeze(-1)
        points += camera2lidar_trans.view(B, N, 1, 1, 1, 3)

        # Apply LiDAR augmentation
        if extra_rots is not None:
            points = (extra_rots.view(B, 1, 1, 1, 1, 3, 3)
                      .matmul(points.unsqueeze(-1)).squeeze(-1))
        if extra_trans is not None:
            points += extra_trans.view(B, 1, 1, 1, 1, 3)

        return points

    def get_cam_feats(self, img_feats, depth_img):
        """
        Lift camera features using depth prediction.

        Args:
            img_feats: (B, N, C, fH, fW) — FPN output
            depth_img: (B, N, 1, H, W) — projected LiDAR depth

        Returns:
            (B, N, D, fH, fW, C) — lifted features
        """
        B, N, C, fH, fW = img_feats.shape

        # Flatten batch and cameras
        d = depth_img.view(B * N, *depth_img.shape[2:])  # (B*N, 1, H, W)
        x = img_feats.view(B * N, C, fH, fW)

        # Process depth image
        d = self.dtransform(d)  # (B*N, 64, fH, fW)

        # Concat and predict
        x = torch.cat([d, x], dim=1)  # (B*N, 320, fH, fW)
        x = self.depthnet(x)           # (B*N, 198, fH, fW)

        # Split into depth distribution and context
        depth = x[:, :self.D].softmax(dim=1)           # (B*N, 118, fH, fW)
        context = x[:, self.D:(self.D + self.C)]        # (B*N, 80, fH, fW)

        # Outer product: smear context across depth bins
        x = depth.unsqueeze(1) * context.unsqueeze(2)   # (B*N, 80, 118, fH, fW)

        x = x.view(B, N, self.C, self.D, fH, fW)
        x = x.permute(0, 1, 3, 4, 5, 2)                # (B, N, D, fH, fW, C)
        return x

    def bev_pool(self, geom_feats, x):
        B, N, D, H, W, C = x.shape
        Nprime = B * N * D * H * W

        x = x.reshape(Nprime, C)
        geom_feats = ((geom_feats - (self.bx - self.dx / 2.0)) / self.dx).long()
        geom_feats = geom_feats.view(Nprime, 3)

        batch_ix = torch.cat([
            torch.full([Nprime // B, 1], ix, device=x.device, dtype=torch.long)
            for ix in range(B)
        ])
        geom_feats = torch.cat((geom_feats, batch_ix), 1)

        kept = (
                (geom_feats[:, 0] >= 0) & (geom_feats[:, 0] < self.nx[0]) &
                (geom_feats[:, 1] >= 0) & (geom_feats[:, 1] < self.nx[1]) &
                (geom_feats[:, 2] >= 0) & (geom_feats[:, 2] < self.nx[2])
        )
        x = x[kept]
        geom_feats = geom_feats[kept]

        nx, ny, nz = self.nx.tolist()
        flat_idx = (geom_feats[:, 3] * nz * nx * ny +
                    geom_feats[:, 2] * nx * ny +
                    geom_feats[:, 0] * ny +
                    geom_feats[:, 1])

        bev = torch.zeros(B * nz * nx * ny, C, device=x.device, dtype=x.dtype)
        bev.scatter_add_(0, flat_idx.unsqueeze(1).expand(-1, C), x)
        bev = bev.view(B, nz, nx, ny, C).permute(0, 4, 1, 2, 3)
        bev = bev.reshape(B, C * nz, nx, ny)
        return bev

    def forward(self, img_feats, depth_img, calibration):
        # Lidar aug matrix
        lidar_aug = calibration.get("lidar_aug_matrix", None)
        if lidar_aug is not None:
            extra_rots = lidar_aug[..., :3, :3]
            extra_trans = lidar_aug[..., :3, 3]
        else:
            extra_rots = None
            extra_trans = None

        geom = self.get_geometry(
            calibration["camera2lidar"][..., :3, :3],
            calibration["camera2lidar"][..., :3, 3],
            calibration["intrinsics"][..., :3, :3],
            calibration["img_aug_matrix"][..., :3, :3],
            calibration["img_aug_matrix"][..., :3, 3],
            extra_rots=extra_rots,
            extra_trans=extra_trans,
        )

        x = self.get_cam_feats(img_feats, depth_img)
        x = self.bev_pool(geom, x)
        x = self.downsample(x)
        return x

    def load_pretrained(self, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]

        prefix = "encoders.camera.vtransform."
        vt_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

        missing, unexpected = self.load_state_dict(vt_sd, strict=True)
        print(f"DepthLSS loaded: {len(vt_sd)} params, "
              f"missing={len(missing)}, unexpected={len(unexpected)}")
        return missing, unexpected