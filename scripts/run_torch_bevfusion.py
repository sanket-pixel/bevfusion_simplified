"""
BEVFusion Visualization — Clean, precise coordinate handling.

Coordinate system (nuScenes LiDAR frame):
    x → right of vehicle
    y → forward
    z → up

BEV image convention:
    column (px) → x (right)
    row (py)    → y (forward is UP, so py = max - y)

3D box convention (nuScenes):
    [x, y, z, w, l, h, yaw, vx, vy]
    w = width (x-axis), l = length (y-axis), h = height (z-axis)
    yaw = rotation around z-axis, 0 = aligned with x-axis

Camera projection:
    lidar2image (4x4) projects LiDAR → pixel: [u*d, v*d, d, 1] = M @ [x, y, z, 1]
    img_aug_matrix (4x4) applies image augmentation after projection
"""

import sys
import types
import os
import math

import torchvision  # must import before mock
import torch
import numpy as np
import cv2

sys.path.insert(0, ".")


# --- Mock mmcv/mmdet3d for loading example-data.pth ---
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

from models.bevfusion import BEVFusion
from models.lidar_encoder import voxelize

# --- Constants ---
DATA_DIR = "data/example-data"
CKPT_PATH = "weights/resnet50/bevfusion-det.pth"
OUT_DIR = "output/pure_torch"

CLASS_NAMES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]

# BGR colors for each class
CLASS_COLORS = {
    "car":                  (0, 255, 0),
    "truck":                (0, 200, 255),
    "construction_vehicle": (0, 150, 255),
    "bus":                  (255, 200, 0),
    "trailer":              (255, 100, 0),
    "barrier":              (128, 128, 128),
    "motorcycle":           (0, 0, 255),
    "bicycle":              (255, 0, 255),
    "pedestrian":           (0, 255, 255),
    "traffic_cone":         (0, 128, 255),
}

CAM_NAMES = ["FRONT", "FRONT_RIGHT", "FRONT_LEFT", "BACK", "BACK_LEFT", "BACK_RIGHT"]


# --- Data loading ---
def unwrap(obj):
    """Unwrap mmcv DataContainer → tensor or list."""
    for attr in ["data", "_data"]:
        if hasattr(obj, attr):
            obj = getattr(obj, attr)
            break
    if isinstance(obj, list) and len(obj) == 1:
        return obj[0]
    return obj


def project_lidar_to_cameras(points, lidar2image, img_aug_matrix, image_size=(256, 704)):
    """Create depth maps by projecting LiDAR points onto each camera."""
    H, W = image_size
    N_cams = lidar2image.shape[1]
    depth = torch.zeros(1, N_cams, 1, H, W)
    xyz = points[:, :3]

    for c in range(N_cams):
        # LiDAR → image
        hom = torch.cat([xyz, torch.ones(xyz.shape[0], 1)], dim=1)
        cam = (lidar2image[0, c] @ hom.T).T
        d = cam[:, 2]
        u = cam[:, 0] / d.clamp(min=1e-5)
        v = cam[:, 1] / d.clamp(min=1e-5)

        # Image augmentation
        aug = img_aug_matrix[0, c]
        uv1 = torch.stack([u, v, torch.ones_like(d)], dim=1)
        uv1 = (aug[:3, :3] @ uv1.T).T
        u = uv1[:, 0] + aug[0, 3]
        v = uv1[:, 1] + aug[1, 3]

        # Filter valid
        valid = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (d > 0)
        depth[0, c, 0, v[valid].long(), u[valid].long()] = d[valid]

    return depth


# --- 3D box geometry ---
def box3d_corners(x, y, z, w, l, h, yaw):
    """
    Compute 8 corners of a 3D bounding box.

    Args:
        x, y, z: center position
        w: width (x-extent), l: length (y-extent), h: height (z-extent)
        yaw: rotation around z-axis

    Returns:
        (8, 3) array of corners.
        Bottom face: indices 0-3, Top face: indices 4-7
    """
    cos, sin = math.cos(yaw), math.sin(yaw)
    dx, dy = w / 2, l / 2

    # 4 corners in BEV (bottom face), then top face
    # Order: (-dx,-dy), (+dx,-dy), (+dx,+dy), (-dx,+dy) — counterclockwise
    corners_bev = np.array([
        [-dx, -dy],
        [+dx, -dy],
        [+dx, +dy],
        [-dx, +dy],
    ])

    # Rotate around z-axis
    rot = np.array([[cos, -sin], [sin, cos]])
    corners_bev = corners_bev @ rot.T

    # Translate and stack bottom + top
    bottom = np.column_stack([corners_bev + [x, y], np.full(4, z - h / 2)])
    top = np.column_stack([corners_bev + [x, y], np.full(4, z + h / 2)])

    return np.vstack([bottom, top])  # (8, 3)


# --- BEV Drawing ---
def draw_bev(
    pred_boxes, pred_scores, pred_labels,
    gt_boxes=None, gt_labels=None,
    points=None,
    world_range=(-60, 60),
    img_size=900,
):
    """
    Draw Bird's Eye View.

    Coordinate mapping:
        world x → pixel column (right)
        world y → pixel row inverted (forward = up)
    """
    img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    span = world_range[1] - world_range[0]
    scale = img_size / span

    def world_to_pixel(wx, wy):
        px = int((wx - world_range[0]) * scale)
        py = int((world_range[1] - wy) * scale)
        return px, py

    # Draw ego vehicle cross at center
    cx, cy = world_to_pixel(0, 0)
    cv2.drawMarker(img, (cx, cy), (100, 100, 100), cv2.MARKER_CROSS, 20, 2)

    # Draw point cloud
    if points is not None:
        pts = points[:, :2].cpu().numpy()
        for p in pts[::3]:
            px, py = world_to_pixel(p[0], p[1])
            if 0 <= px < img_size and 0 <= py < img_size:
                img[py, px] = (50, 50, 50)

    # Draw GT boxes in white
    if gt_boxes is not None and len(gt_boxes) > 0:
        gt_np = gt_boxes.cpu().numpy() if hasattr(gt_boxes, "cpu") else gt_boxes
        gt_lab = gt_labels.cpu().numpy() if hasattr(gt_labels, "cpu") else gt_labels
        for i in range(len(gt_np)):
            b = gt_np[i]
            corners = box3d_corners(b[0], b[1], b[2], b[3], b[4], b[5], b[6])
            bev_pts = np.array([world_to_pixel(c[0], c[1]) for c in corners[:4]], dtype=np.int32)
            cv2.polylines(img, [bev_pts], True, (255, 255, 255), 1)
            cx, cy = world_to_pixel(b[0], b[1])
            name = CLASS_NAMES[int(gt_lab[i])] if int(gt_lab[i]) < len(CLASS_NAMES) else "?"
            cv2.putText(img, name, (cx + 5, cy - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

    # Draw predictions in color
    if pred_boxes is not None and len(pred_boxes) > 0:
        for i in range(len(pred_boxes)):
            b = pred_boxes[i].cpu().numpy()
            label = pred_labels[i].item()
            score = pred_scores[i].item()
            name = CLASS_NAMES[label]
            color = CLASS_COLORS[name]

            corners = box3d_corners(b[0], b[1], b[2], b[3], b[4], b[5], b[6])
            bev_pts = np.array([world_to_pixel(c[0], c[1]) for c in corners[:4]], dtype=np.int32)
            cv2.polylines(img, [bev_pts], True, color, 2)

            # Direction indicator (front of box)
            front = ((bev_pts[2] + bev_pts[3]) / 2).astype(int)
            center = np.array(world_to_pixel(b[0], b[1]))
            cv2.arrowedLine(img, tuple(center), tuple(front), color, 1, tipLength=0.3)

            cv2.putText(img, f"{name}:{score:.2f}", (center[0] + 5, center[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

    # Legend
    cv2.putText(img, "WHITE = Ground Truth", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, "COLOR = Predictions", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(img, "Range: [-60, 60]m", (10, img_size - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

    return img


# --- Camera projection ---
def project_box_to_camera(box_np, lidar2image_cam, img_aug_cam, img_h, img_w):
    """
    Project a 3D box onto a camera image.

    Returns list of (pt1, pt2, color_idx) edges to draw, or empty if not visible.
    """
    corners = box3d_corners(
        box_np[0], box_np[1], box_np[2],
        box_np[3], box_np[4], box_np[5], box_np[6],
    )

    # LiDAR → camera pixel
    hom = np.hstack([corners, np.ones((8, 1))])
    cam = (lidar2image_cam @ hom.T).T
    depth = cam[:, 2]

    if (depth <= 0).all():
        return [], []

    u = cam[:, 0] / np.clip(depth, 1e-5, None)
    v = cam[:, 1] / np.clip(depth, 1e-5, None)

    # Image augmentation
    uv1 = np.stack([u, v, np.ones(8)], axis=1)
    uv1 = (img_aug_cam[:3, :3] @ uv1.T).T
    u = uv1[:, 0] + img_aug_cam[0, 3]
    v = uv1[:, 1] + img_aug_cam[1, 3]

    # Check visibility
    visible = (u >= -100) & (u < img_w + 100) & (v >= -100) & (v < img_h + 100) & (depth > 0)
    if visible.sum() < 2:
        return [], []

    pixels = np.stack([u, v], axis=1).astype(int)

    # Box edges: bottom(0-3), top(4-7), pillars
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]

    valid_edges = []
    for a, b in edges:
        if depth[a] > 0 and depth[b] > 0:
            p1 = (np.clip(pixels[a][0], 0, img_w - 1), np.clip(pixels[a][1], 0, img_h - 1))
            p2 = (np.clip(pixels[b][0], 0, img_w - 1), np.clip(pixels[b][1], 0, img_h - 1))
            valid_edges.append((p1, p2))

    # Label position: top center of box
    top_center = pixels[4:8].mean(axis=0).astype(int)
    label_pos = (np.clip(top_center[0], 0, img_w - 1), np.clip(top_center[1], 10, img_h - 1))

    return valid_edges, label_pos


def draw_camera_with_detections(cam_tensor, boxes, scores, labels,
                                  lidar2image_cam, img_aug_cam):
    """
    Denormalize camera image and draw 3D box projections.

    Args:
        cam_tensor: (3, H, W) normalized image tensor
        boxes: (N, 9) detections
        scores: (N,) confidence scores
        labels: (N,) class indices
        lidar2image_cam: (4, 4) numpy
        img_aug_cam: (4, 4) numpy
    """
    # Denormalize: undo ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = cam_tensor.permute(1, 2, 0).cpu().numpy()
    img = img * std + mean
    img = (img * 255).clip(0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    H, W = img.shape[:2]

    for i in range(len(boxes)):
        box = boxes[i].cpu().numpy()
        score = scores[i].item()
        label = labels[i].item()
        name = CLASS_NAMES[label]
        color = CLASS_COLORS[name]

        edges, label_pos = project_box_to_camera(box, lidar2image_cam, img_aug_cam, H, W)

        for p1, p2 in edges:
            cv2.line(img, p1, p2, color, 2)

        if edges and label_pos:
            cv2.putText(img, f"{name}:{score:.2f}", label_pos,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    return img


# --- Main ---
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load data
    print("Loading data...")
    pth = torch.load(f"{DATA_DIR}/example-data.pth", map_location="cpu", weights_only=False)

    images = unwrap(pth["img"])                            # (1, 6, 3, 256, 704)
    points = unwrap(pth["points"])
    if isinstance(points, list):
        points = points[0]                                 # (N, 5)
    lidar2image = unwrap(pth["lidar2image"])               # (1, 6, 4, 4)
    img_aug_matrix = unwrap(pth["img_aug_matrix"])         # (1, 6, 4, 4)
    calibration = {
        "camera2lidar": unwrap(pth["camera2lidar"]),       # (1, 6, 4, 4)
        "intrinsics": unwrap(pth["camera_intrinsics"]),    # (1, 6, 4, 4)
        "img_aug_matrix": img_aug_matrix,
        "lidar_aug_matrix": unwrap(pth["lidar_aug_matrix"]),
    }

    # Ground truth
    gt_boxes = unwrap(pth.get("gt_bboxes_3d"))
    if isinstance(gt_boxes, list):
        gt_boxes = gt_boxes[0]
    if hasattr(gt_boxes, "tensor"):
        gt_boxes = gt_boxes.tensor
    gt_labels = unwrap(pth.get("gt_labels_3d"))
    if isinstance(gt_labels, list):
        gt_labels = gt_labels[0]

    depth_img = project_lidar_to_cameras(points, lidar2image, img_aug_matrix)

    # Build model
    print("Building model...")
    device = torch.device("cuda")
    model = BEVFusion()
    model.load_pretrained(CKPT_PATH)
    model.eval().to(device)

    # Inference
    print("Running inference...")
    with torch.no_grad():
        output = model(
            images=images.to(device),
            points=[points.to(device)],
            depth_img=depth_img.to(device),
            calibration={k: v.to(device) for k, v in calibration.items()},
        )

    # Decode
    results = model.det_head.decode(output["detections"], score_threshold=0.05)
    res = results[0]
    # Add this after decode, before drawing
    print(f"\nZ comparison:")
    print(f"  Our z range:  [{res['boxes_3d'][:, 2].min():.2f}, {res['boxes_3d'][:, 2].max():.2f}]")
    print(f"  GT z range:   [{gt_boxes[:, 2].min():.2f}, {gt_boxes[:, 2].max():.2f}]")
    print(f"  Offset needed: {res['boxes_3d'][:, 2].mean().item() - gt_boxes[:, 2].mean().item():.2f}")
    # Print detections
    print(f"\nDetections: {len(res['boxes_3d'])}")
    for i in range(min(len(res["boxes_3d"]), 15)):
        b = res["boxes_3d"][i].cpu()
        s = res["scores_3d"][i].item()
        l = res["labels_3d"][i].item()
        print(f"  {CLASS_NAMES[l]:20s} score={s:.3f}  "
              f"xyz=({b[0]:.1f}, {b[1]:.1f}, {b[2]:.1f})  "
              f"wlh=({b[3]:.1f}, {b[4]:.1f}, {b[5]:.1f})")

    # --- BEV ---
    print("\nDrawing BEV...")
    bev = draw_bev(
        res["boxes_3d"], res["scores_3d"], res["labels_3d"],
        gt_boxes=gt_boxes, gt_labels=gt_labels,
        points=points,
    )
    cv2.imwrite(f"{OUT_DIR}/bev.png", bev)

    # --- Camera views ---
    print("Drawing cameras...")
    cam_images = []
    l2i_np = lidar2image.cpu().numpy()
    aug_np = img_aug_matrix.cpu().numpy()

    for c in range(6):
        cam_img = draw_camera_with_detections(
            images[0, c],
            res["boxes_3d"], res["scores_3d"], res["labels_3d"],
            l2i_np[0, c], aug_np[0, c],
        )
        cv2.putText(cam_img, CAM_NAMES[c], (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cam_images.append(cam_img)
        cv2.imwrite(f"{OUT_DIR}/cam_{c}_{CAM_NAMES[c]}.png", cam_img)

    # --- Mosaic: 3×2 cameras + BEV ---
    print("Building mosaic...")
    # Row 1: FRONT_LEFT(2), FRONT(0), FRONT_RIGHT(1)
    # Row 2: BACK_LEFT(4),  BACK(3),  BACK_RIGHT(5)
    row1 = np.hstack([cam_images[2], cam_images[0], cam_images[1]])
    row2 = np.hstack([cam_images[4], cam_images[3], cam_images[5]])
    cams_mosaic = np.vstack([row1, row2])

    # Resize BEV to match mosaic height
    bev_h = cams_mosaic.shape[0]
    bev_resized = cv2.resize(bev, (bev_h, bev_h))
    mosaic = np.hstack([cams_mosaic, bev_resized])

    cv2.imwrite(f"{OUT_DIR}/mosaic.png", mosaic)

    print(f"\nSaved to {OUT_DIR}/")
    print(f"  bev.png     — Bird's eye view with GT + predictions")
    print(f"  cam_*.png   — Individual camera views")
    print(f"  mosaic.png  — Full surround view + BEV")
    print("Done!")

    # === Numeric comparison vs GT ===
    print(f"\n{'=' * 80}")
    print(f"DETECTION EVALUATION")
    print(f"{'=' * 80}")
    print(f"Predictions: {len(res['boxes_3d'])}  |  Ground Truth: {len(gt_boxes)}")

    gt_np = gt_boxes.cpu().numpy()
    gt_lab_np = gt_labels.cpu().numpy()
    pred_np = res["boxes_3d"].cpu().numpy()
    pred_scores = res["scores_3d"].cpu().numpy()
    pred_lab = res["labels_3d"].cpu().numpy()

    # Match each GT to nearest prediction
    print(f"\n--- GT → Nearest Prediction (class-aware) ---")
    print(f"  {'GT Class':<20s} {'GT xyz':>25s}   {'Pred xyz':>25s}   {'Dist':>6s} {'Score':>6s} {'Match'}")
    print(f"  {'-' * 100}")

    matched_gt = set()
    matched_pred = set()
    tp = 0

    for g in range(len(gt_np)):
        gt_xy = gt_np[g, :2]
        gt_z = gt_np[g, 2]
        gt_class = int(gt_lab_np[g])
        gt_name = CLASS_NAMES[gt_class]

        # Find nearest prediction of same class
        best_dist = float("inf")
        best_idx = -1
        for p in range(len(pred_np)):
            if pred_lab[p] != gt_class:
                continue
            dist = np.sqrt(((pred_np[p, :2] - gt_xy) ** 2).sum())
            if dist < best_dist:
                best_dist = dist
                best_idx = p

        if best_idx >= 0 and best_dist < 4.0:
            match = "✓"
            tp += 1
            matched_gt.add(g)
            matched_pred.add(best_idx)
            pred_xyz = f"({pred_np[best_idx, 0]:6.1f}, {pred_np[best_idx, 1]:6.1f}, {pred_np[best_idx, 2]:5.1f})"
            score = f"{pred_scores[best_idx]:.3f}"
        else:
            match = "✗ MISS"
            pred_xyz = "---"
            score = "---"
            best_dist = float("nan")

        gt_xyz = f"({gt_np[g, 0]:6.1f}, {gt_np[g, 1]:6.1f}, {gt_np[g, 2]:5.1f})"
        print(f"  {gt_name:<20s} {gt_xyz:>25s}   {pred_xyz:>25s}   {best_dist:6.2f} {score:>6s} {match}")

    # False positives
    fp_indices = [p for p in range(len(pred_np)) if p not in matched_pred and pred_scores[p] > 0.1]

    print(f"\n--- False Positives (score > 0.1, no GT match within 4m) ---")
    for p in fp_indices:
        name = CLASS_NAMES[pred_lab[p]]
        print(
            f"  {name:<20s} xyz=({pred_np[p, 0]:.1f}, {pred_np[p, 1]:.1f}, {pred_np[p, 2]:.1f})  score={pred_scores[p]:.3f}")

    # Summary
    n_gt = len(gt_np)
    n_pred = len([s for s in pred_scores if s > 0.1])
    fp = len(fp_indices)
    fn = n_gt - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(n_gt, 1)

    print(f"\n--- Summary (threshold=4m, score>0.1) ---")
    print(f"  TP={tp}  FP={fp}  FN={fn}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")

    # Per-class breakdown
    print(f"\n--- Per-class recall ---")
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        gt_count = (gt_lab_np == cls_idx).sum()
        if gt_count == 0:
            continue
        matched = sum(1 for g in range(len(gt_np))
                      if gt_lab_np[g] == cls_idx and g in matched_gt)
        print(f"  {cls_name:<20s}  {matched}/{gt_count}")


if __name__ == "__main__":
    main()