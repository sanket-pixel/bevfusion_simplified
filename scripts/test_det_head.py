import torch, sys, types, numpy as np
sys.path.insert(0, ".")

import torchvision  # before mock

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

import onnxruntime as ort
from models.bevfusion import BEVFusion
from models.lidar_encoder import voxelize

DATA_DIR = "data/example-data"
CKPT_PATH = "weights/resnet50/bevfusion-det.pth"

def unwrap(obj):
    for attr in ["data", "_data"]:
        if hasattr(obj, attr):
            obj = getattr(obj, attr)
            break
    if isinstance(obj, list) and len(obj) == 1:
        return obj[0]
    return obj

def project_lidar_to_cameras(points, lidar2image, img_aug_matrix, image_size=(256, 704)):
    H, W = image_size
    N_cams = lidar2image.shape[1]
    depth = torch.zeros(1, N_cams, 1, H, W)
    coords_3d = points[:, :3]
    for c in range(N_cams):
        proj = lidar2image[0, c]
        ones = torch.ones(coords_3d.shape[0], 1)
        pts_hom = torch.cat([coords_3d, ones], dim=1)
        pts_cam = (proj @ pts_hom.T).T
        dist = pts_cam[:, 2]
        pts_cam[:, 0] /= pts_cam[:, 2].clamp(min=1e-5)
        pts_cam[:, 1] /= pts_cam[:, 2].clamp(min=1e-5)
        aug = img_aug_matrix[0, c]
        pts_2d = torch.stack([pts_cam[:, 0], pts_cam[:, 1], torch.ones_like(dist)], dim=1)
        pts_2d = (aug[:3, :3] @ pts_2d.T).T
        pts_2d[:, 0] += aug[0, 3]
        pts_2d[:, 1] += aug[1, 3]
        valid = ((pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < W) &
                 (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < H) & (dist > 0))
        u = pts_2d[valid, 0].long()
        v = pts_2d[valid, 1].long()
        depth[0, c, 0, v, u] = dist[valid]
    return depth

CLASS_NAMES = ["car", "truck", "construction_vehicle", "bus", "trailer",
               "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]

def main():
    pth = torch.load(f"{DATA_DIR}/example-data.pth", map_location="cpu", weights_only=False)
    images = unwrap(pth["img"])
    points_nested = unwrap(pth["points"])
    if isinstance(points_nested, list): points_nested = points_nested[0]
    lidar2image = unwrap(pth["lidar2image"])
    img_aug_matrix = unwrap(pth["img_aug_matrix"])
    depth_img = project_lidar_to_cameras(points_nested, lidar2image, img_aug_matrix)
    calibration = {
        "camera2lidar": unwrap(pth["camera2lidar"]),
        "intrinsics": unwrap(pth["camera_intrinsics"]),
        "img_aug_matrix": img_aug_matrix,
        "lidar_aug_matrix": unwrap(pth["lidar_aug_matrix"]),
    }

    device = torch.device("cuda")
    model = BEVFusion()
    model.load_pretrained(CKPT_PATH)
    model.eval().to(device)

    # Get decoded features
    with torch.no_grad():
        B, N = images.shape[:2]
        imgs = images.view(B * N, 3, 256, 704).to(device)
        cam_feats = model.backbone(imgs)
        cam_feats = model.neck(cam_feats)
        cam_feats = cam_feats.view(B, N, 256, 32, 88)
        cam_bev = model.lss(cam_feats, depth_img.to(device),
                            {k: v.to(device) for k, v in calibration.items()})
        vf, vc = voxelize(points_nested.to(device), model.voxel_size, model.point_cloud_range)
        batch_col = torch.full((vc.shape[0], 1), 0, dtype=torch.int32, device=device)
        vc = torch.cat([batch_col, vc], dim=1)
        lidar_bev = model.lidar_backbone(vf, vc, 1)
        fused = model.fuser(cam_bev, lidar_bev)
        decoded = model.decoder(fused)
        print(f"Decoded features: {decoded.shape}")

    # === OUR HEAD ===
    with torch.no_grad():
        our_preds = model.det_head(decoded)
    our = our_preds[0]

    # === NVIDIA ONNX HEAD ===
    sess = ort.InferenceSession("weights/resnet50/head.bbox.onnx",
                                 providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"middle": decoded.cpu().numpy()})
    onnx_names = [o.name for o in sess.get_outputs()]
    onnx = {name: torch.from_numpy(val) for name, val in zip(onnx_names, onnx_out)}

    # === COMPARE ===
    print(f"\n{'Output':<15} {'Ours shape':<25} {'ONNX shape':<25} {'Cosine Sim':<12} {'Max Diff'}")
    print("-" * 90)

    # Map our keys to ONNX keys
    key_map = {
        "center": "reg",
        "height": "height",
        "dim": "dim",
        "rot": "rot",
        "vel": "vel",
        "heatmap": "score",
    }

    for our_key, onnx_key in key_map.items():
        o = our[our_key].cpu()
        n = onnx[onnx_key]

        # For heatmap/score: ours is raw logits, ONNX is sigmoid
        if our_key == "heatmap":
            o = o.sigmoid()

        cos = torch.nn.functional.cosine_similarity(
            o.flatten().unsqueeze(0),
            n.flatten().unsqueeze(0)
        ).item()
        diff = (o - n).abs().max().item()

        print(f"  {our_key:<13} {str(o.shape):<25} {str(n.shape):<25} {cos:<12.6f} {diff:.4f}")

    # Print top detections from both
    print(f"\n--- Our top detections ---")
    results = model.det_head.decode(our_preds, score_threshold=0.05)
    res = results[0]
    for i in range(min(10, len(res["boxes_3d"]))):
        b = res["boxes_3d"][i].cpu()
        s = res["scores_3d"][i].item()
        l = res["labels_3d"][i].item()
        print(f"  {CLASS_NAMES[l]:20s} score={s:.3f}  xyz=({b[0]:.1f}, {b[1]:.1f}, {b[2]:.1f})")

    print(f"\n--- NVIDIA ONNX top detections ---")
    cell = 0.6
    ox = onnx["reg"][0, 0] * cell - 54.0
    oy = onnx["reg"][0, 1] * cell - 54.0
    oz = onnx["height"][0, 0]
    o_scores, o_labels = onnx["score"][0].max(dim=0)
    sorted_idx = o_scores.argsort(descending=True)
    for i in range(min(10, len(sorted_idx))):
        idx = sorted_idx[i]
        if o_scores[idx] < 0.05:
            break
        print(f"  {CLASS_NAMES[o_labels[idx]]:20s} score={o_scores[idx]:.3f}  "
              f"xyz=({ox[idx]:.1f}, {oy[idx]:.1f}, {oz[idx]:.1f})")


if __name__ == "__main__":
    main()