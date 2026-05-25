"""
Convert NVIDIA example-data.pth → binary files for C++ inference.
Usage: python scripts/export_sample_data.py
"""

import sys, types, os
import numpy as np
import torch

import torchvision

class MockModule(types.ModuleType):
    def __getattr__(self, name):
        return type(name, (), {"__init__": lambda self, *a, **k: None})
class MockFinder:
    def find_module(self, fullname, path=None):
        if fullname.startswith(("mmcv", "mmdet3d", "mmdet")):
            return self
    def load_module(self, fullname):
        if fullname not in sys.modules:
            mod = MockModule(fullname)
            mod.__path__ = []
            sys.modules[fullname] = mod
        return sys.modules[fullname]
sys.meta_path.insert(0, MockFinder())

DATA_PATH = "data/example-data/example-data.pth"
OUT_DIR = "weights/sample_bin"


def unwrap(obj):
    for attr in ["data", "_data"]:
        if hasattr(obj, attr):
            obj = getattr(obj, attr)
            break
    if isinstance(obj, list) and len(obj) == 1:
        return obj[0]
    return obj


def save_tensor(arr, path):
    arr = np.ascontiguousarray(arr if isinstance(arr, np.ndarray) else arr.cpu().float().numpy(),
                                dtype=np.float32)
    with open(path, "wb") as f:
        f.write(np.array(arr.ndim, dtype=np.int32).tobytes())
        f.write(np.array(arr.shape, dtype=np.int32).tobytes())
        f.write(arr.tobytes())
    print(f"  {os.path.basename(path):30s} {list(arr.shape)}")


def project_lidar_to_cameras(points, lidar2image, img_aug_matrix, H=256, W=704):
    depth = torch.zeros(1, 6, 1, H, W)
    xyz = points[:, :3]
    for c in range(6):
        hom = torch.cat([xyz, torch.ones(xyz.shape[0], 1)], dim=1)
        cam = (lidar2image[0, c] @ hom.T).T
        d = cam[:, 2]
        u = cam[:, 0] / d.clamp(min=1e-5)
        v = cam[:, 1] / d.clamp(min=1e-5)
        aug = img_aug_matrix[0, c]
        uv1 = torch.stack([u, v, torch.ones_like(d)], dim=1)
        uv1 = (aug[:3, :3] @ uv1.T).T
        u = uv1[:, 0] + aug[0, 3]
        v = uv1[:, 1] + aug[1, 3]
        valid = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (d > 0)
        depth[0, c, 0, v[valid].long(), u[valid].long()] = d[valid]
    return depth


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading example-data.pth...")
    pth = torch.load(DATA_PATH, map_location="cpu", weights_only=False)

    images = unwrap(pth["img"])
    points = unwrap(pth["points"])
    if isinstance(points, list): points = points[0]
    lidar2image = unwrap(pth["lidar2image"])
    img_aug_matrix = unwrap(pth["img_aug_matrix"])
    camera2lidar = unwrap(pth["camera2lidar"])
    intrinsics = unwrap(pth["camera_intrinsics"])
    lidar_aug_matrix = unwrap(pth["lidar_aug_matrix"])

    depth = project_lidar_to_cameras(points, lidar2image, img_aug_matrix)

    print(f"\nSaving to {OUT_DIR}/")
    save_tensor(images, f"{OUT_DIR}/images.bin")
    save_tensor(depth, f"{OUT_DIR}/depth.bin")
    save_tensor(points, f"{OUT_DIR}/points.bin")
    save_tensor(camera2lidar, f"{OUT_DIR}/camera2lidar.bin")
    save_tensor(intrinsics, f"{OUT_DIR}/intrinsics.bin")
    save_tensor(img_aug_matrix, f"{OUT_DIR}/img_aug_matrix.bin")
    save_tensor(lidar_aug_matrix, f"{OUT_DIR}/lidar_aug_matrix.bin")
    print("\nDone!")


if __name__ == "__main__":
    main()