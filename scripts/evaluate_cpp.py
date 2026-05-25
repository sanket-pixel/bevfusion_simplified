"""
Evaluate + Visualize C++ BEVFusion detections.
Metrics: Precision, Recall, per-class recall, localization accuracy.
Visuals: BEV with GT, camera projections, mosaic.

Usage: python scripts/evaluate.py
"""

import csv, sys, os, math
import numpy as np
import cv2
import torch
import types

import torchvision

sys.path.insert(0, ".")

# --- Mock ---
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

# --- Constants ---
DATA_DIR = "data/example-data"
DET_CSV = "output/detections.csv"
OUT_DIR = "output/cpp_bevfusion"

CLASS_NAMES = ["car","truck","construction_vehicle","bus","trailer",
               "barrier","motorcycle","bicycle","pedestrian","traffic_cone"]

COLORS = {
    "car":(0,255,0), "truck":(0,200,255), "construction_vehicle":(0,150,255),
    "bus":(255,200,0), "trailer":(255,100,0), "barrier":(128,128,128),
    "motorcycle":(0,0,255), "bicycle":(255,0,255), "pedestrian":(0,255,255),
    "traffic_cone":(0,128,255),
}

CAM_NAMES = ["CAM_FRONT","CAM_FRONT_RIGHT","CAM_FRONT_LEFT",
             "CAM_BACK","CAM_BACK_LEFT","CAM_BACK_RIGHT"]

IMG_MEAN = np.array([0.485, 0.456, 0.406])
IMG_STD = np.array([0.229, 0.224, 0.225])


# --- Data loading ---
def unwrap(obj):
    for attr in ["data", "_data"]:
        if hasattr(obj, attr):
            obj = getattr(obj, attr)
            break
    if isinstance(obj, list) and len(obj) == 1:
        return obj[0]
    return obj


def load_detections(path):
    dets = []
    with open(path) as f:
        for row in csv.DictReader(f):
            dets.append({k: float(v) if k != "class" else v for k, v in row.items()})
    return dets


# --- Geometry ---
def box3d_corners(x, y, z, w, l, h, yaw):
    cos, sin = math.cos(yaw), math.sin(yaw)
    dx, dy = w/2, l/2
    corners = np.array([[-dx,-dy],[dx,-dy],[dx,dy],[-dx,dy]])
    rot = np.array([[cos,-sin],[sin,cos]])
    corners = corners @ rot.T
    bottom = np.column_stack([corners + [x,y], np.full(4, z - h/2)])
    top = np.column_stack([corners + [x,y], np.full(4, z + h/2)])
    return np.vstack([bottom, top])


# --- Evaluation ---
def evaluate(dets, gt_boxes, gt_labels, match_thresh=4.0, score_thresh=0.1):
    pred_np = np.array([[d["x"],d["y"],d["z"],d["w"],d["l"],d["h"],d["yaw"]] for d in dets])
    pred_scores = np.array([d["score"] for d in dets])
    pred_cls = np.array([CLASS_NAMES.index(d["class"]) for d in dets])
    gt_np = gt_boxes.cpu().numpy()
    gt_lab = gt_labels.cpu().numpy()

    # Filter by score
    keep = pred_scores > score_thresh
    pred_np = pred_np[keep]
    pred_scores = pred_scores[keep]
    pred_cls = pred_cls[keep]

    matched_gt = set()
    matched_pred = set()
    matches = []

    print(f"\n{'='*90}")
    print(f"DETECTION EVALUATION")
    print(f"{'='*90}")
    print(f"Predictions: {len(pred_np)} (score > {score_thresh})  |  Ground Truth: {len(gt_np)}")
    print(f"\n{'GT Class':<20s} {'GT (x,y)':<20s} {'Pred (x,y)':<20s} {'Dist':>6s} {'Score':>6s} {'Match'}")
    print(f"{'-'*80}")

    for g in range(len(gt_np)):
        gt_xy = gt_np[g, :2]
        gt_cls = int(gt_lab[g])
        name = CLASS_NAMES[gt_cls]

        best_dist = float("inf")
        best_idx = -1
        for p in range(len(pred_np)):
            if pred_cls[p] != gt_cls:
                continue
            dist = np.sqrt(((pred_np[p, :2] - gt_xy)**2).sum())
            if dist < best_dist:
                best_dist = dist
                best_idx = p

        if best_idx >= 0 and best_dist < match_thresh:
            matched_gt.add(g)
            matched_pred.add(best_idx)
            matches.append(best_dist)
            pred_str = f"({pred_np[best_idx,0]:6.1f},{pred_np[best_idx,1]:6.1f})"
            print(f"  {name:<18s} ({gt_np[g,0]:6.1f},{gt_np[g,1]:6.1f})   {pred_str:<20s} {best_dist:6.2f} {pred_scores[best_idx]:6.3f} ✓")
        else:
            print(f"  {name:<18s} ({gt_np[g,0]:6.1f},{gt_np[g,1]:6.1f})   {'---':<20s} {'---':>6s} {'---':>6s} ✗ MISS")

    # False positives
    fp_idx = [p for p in range(len(pred_np)) if p not in matched_pred]
    if fp_idx:
        print(f"\nFalse Positives:")
        for p in fp_idx:
            name = CLASS_NAMES[pred_cls[p]]
            print(f"  {name:<18s} ({pred_np[p,0]:6.1f},{pred_np[p,1]:6.1f})  score={pred_scores[p]:.3f}")

    # Summary
    tp = len(matched_gt)
    fp = len(fp_idx)
    fn = len(gt_np) - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(len(gt_np), 1)
    avg_dist = np.mean(matches) if matches else 0

    print(f"\n{'='*50}")
    print(f"SUMMARY")
    print(f"{'='*50}")
    print(f"  TP: {tp}  FP: {fp}  FN: {fn}")
    print(f"  Precision:              {precision:.3f}")
    print(f"  Recall:                 {recall:.3f}")
    print(f"  Avg localization error:  {avg_dist:.2f} m")
    print(f"  Match threshold:        {match_thresh:.1f} m")

    # Per-class
    print(f"\n  Per-class recall:")
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        gt_count = (gt_lab == cls_idx).sum()
        if gt_count == 0:
            continue
        matched = sum(1 for g in range(len(gt_np))
                      if gt_lab[g] == cls_idx and g in matched_gt)
        print(f"    {cls_name:<20s}  {matched}/{gt_count}")

    return {"precision": precision, "recall": recall, "avg_dist": avg_dist, "tp": tp, "fp": fp, "fn": fn}


# --- BEV Drawing ---
def draw_bev(dets, gt_boxes, gt_labels, points=None, bev_range=(-60,60), bev_size=800):
    img = np.zeros((bev_size, bev_size, 3), dtype=np.uint8)
    scale = bev_size / (bev_range[1] - bev_range[0])

    def w2p(wx, wy):
        return (int((wx - bev_range[0]) * scale),
                int((bev_range[1] - wy) * scale))

    # Ego
    cx, cy = w2p(0, 0)
    cv2.drawMarker(img, (cx, cy), (100,100,100), cv2.MARKER_CROSS, 20, 2)

    # Points
    if points is not None:
        pts = points[:, :2].cpu().numpy()
        for p in pts[::3]:
            px, py = w2p(p[0], p[1])
            if 0 <= px < bev_size and 0 <= py < bev_size:
                img[py, px] = (50, 50, 50)

    # GT white
    if gt_boxes is not None:
        gt_np = gt_boxes.cpu().numpy()
        gt_lab = gt_labels.cpu().numpy()
        for i in range(len(gt_np)):
            b = gt_np[i]
            corners = box3d_corners(b[0],b[1],b[2],b[3],b[4],b[5],b[6])
            pts = np.array([w2p(c[0],c[1]) for c in corners[:4]], dtype=np.int32)
            cv2.polylines(img, [pts], True, (255,255,255), 1)
            cx, cy = w2p(b[0], b[1])
            name = CLASS_NAMES[int(gt_lab[i])]
            cv2.putText(img, name, (cx+5,cy-5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,255,255), 1)

    # Predictions colored
    for d in dets:
        color = COLORS.get(d["class"], (255,255,255))
        corners = box3d_corners(d["x"],d["y"],d["z"],d["w"],d["l"],d["h"],d["yaw"])
        pts = np.array([w2p(c[0],c[1]) for c in corners[:4]], dtype=np.int32)
        cv2.polylines(img, [pts], True, color, 2)
        cx, cy = w2p(d["x"], d["y"])
        front = ((pts[2] + pts[3]) / 2).astype(int)
        cv2.arrowedLine(img, tuple(np.array(w2p(d["x"],d["y"]))), tuple(front), color, 1, tipLength=0.3)
        cv2.putText(img, f"{d['class']}:{d['score']:.2f}", (cx+5,cy-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

    cv2.putText(img, "WHITE = Ground Truth", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    cv2.putText(img, "COLOR = Predictions", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    return img


# --- Camera projection ---
def draw_camera(cam_tensor, dets, lidar2image, img_aug):
    img = cam_tensor.permute(1,2,0).cpu().numpy()
    img = img * IMG_STD + IMG_MEAN
    img = (img * 255).clip(0,255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]

    for d in dets:
        color = COLORS.get(d["class"], (255,255,255))
        corners = box3d_corners(d["x"],d["y"],d["z"],d["w"],d["l"],d["h"],d["yaw"])
        hom = np.hstack([corners, np.ones((8,1))])
        cam = (lidar2image @ hom.T).T
        depth = cam[:, 2]
        if (depth <= 0).all():
            continue
        u = cam[:,0] / np.clip(depth, 1e-5, None)
        v = cam[:,1] / np.clip(depth, 1e-5, None)
        uv1 = np.stack([u, v, np.ones(8)], axis=1)
        uv1 = (img_aug[:3,:3] @ uv1.T).T
        u = uv1[:,0] + img_aug[0,3]
        v = uv1[:,1] + img_aug[1,3]

        visible = (u >= -50) & (u < W+50) & (v >= -50) & (v < H+50) & (depth > 0)
        if visible.sum() < 2:
            continue

        px = np.stack([u, v], axis=1).astype(int)
        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
        for a, b in edges:
            if depth[a] > 0 and depth[b] > 0:
                p1 = (np.clip(px[a][0],0,W-1), np.clip(px[a][1],0,H-1))
                p2 = (np.clip(px[b][0],0,W-1), np.clip(px[b][1],0,H-1))
                cv2.line(img, p1, p2, color, 2)

        top = px[4:8].mean(axis=0).astype(int)
        cv2.putText(img, f"{d['class']}:{d['score']:.2f}",
                    (np.clip(top[0],0,W-1), np.clip(top[1],10,H-1)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return img


# --- Main ---
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load detections
    dets = load_detections(DET_CSV)
    print(f"Loaded {len(dets)} detections from {DET_CSV}")

    # Load GT
    pth = torch.load(f"{DATA_DIR}/example-data.pth", map_location="cpu", weights_only=False)
    images = unwrap(pth["img"])
    gt_boxes = unwrap(pth.get("gt_bboxes_3d"))
    if isinstance(gt_boxes, list): gt_boxes = gt_boxes[0]
    if hasattr(gt_boxes, "tensor"): gt_boxes = gt_boxes.tensor
    gt_labels = unwrap(pth.get("gt_labels_3d"))
    if isinstance(gt_labels, list): gt_labels = gt_labels[0]
    points = unwrap(pth["points"])
    if isinstance(points, list): points = points[0]
    lidar2image = unwrap(pth["lidar2image"]).cpu().numpy()
    img_aug_matrix = unwrap(pth["img_aug_matrix"]).cpu().numpy()

    # === Evaluate ===
    metrics = evaluate(dets, gt_boxes, gt_labels)

    # === Visualize BEV ===
    print("\nDrawing BEV...")
    bev = draw_bev(dets, gt_boxes, gt_labels, points)
    cv2.imwrite(f"{OUT_DIR}/bev.png", bev)

    # === Camera projections ===
    print("Drawing cameras...")
    cam_imgs = []
    for c in range(6):
        cam_img = draw_camera(images[0, c], dets, lidar2image[0, c], img_aug_matrix[0, c])
        cv2.putText(cam_img, CAM_NAMES[c], (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cam_imgs.append(cam_img)
        cv2.imwrite(f"{OUT_DIR}/cam_{CAM_NAMES[c]}.png", cam_img)

    # === Mosaic ===
    row1 = np.hstack([cam_imgs[2], cam_imgs[0], cam_imgs[1]])
    row2 = np.hstack([cam_imgs[4], cam_imgs[3], cam_imgs[5]])
    cams = np.vstack([row1, row2])
    bev_r = cv2.resize(bev, (cams.shape[0], cams.shape[0]))
    mosaic = np.hstack([cams, bev_r])

    # Add metrics bar
    bar = np.zeros((40, mosaic.shape[1], 3), dtype=np.uint8)
    text = (f"Precision: {metrics['precision']:.3f}  |  Recall: {metrics['recall']:.3f}  |  "
            f"Avg Error: {metrics['avg_dist']:.2f}m  |  TP:{metrics['tp']} FP:{metrics['fp']} FN:{metrics['fn']}")
    cv2.putText(bar, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
    mosaic = np.vstack([mosaic, bar])

    cv2.imwrite(f"{OUT_DIR}/mosaic.png", mosaic)

    print(f"\nSaved to {OUT_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()