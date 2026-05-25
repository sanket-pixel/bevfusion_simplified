import sys
import types
import torch
import numpy as np
import onnxruntime as ort
import os


# --- MOCKING BLOCK ---
class MockModule(types.ModuleType):
    def __getattr__(self, name): return type(name, (), {"__init__": lambda self, *a, **k: None})


class MockFinder:
    def find_module(self, fullname, path=None):
        if fullname.startswith(("mmcv", "mmdet3d", "mmdet")): return self

    def load_module(self, fullname):
        if fullname not in sys.modules:
            mod = MockModule(fullname)
            mod.__path__ = []
            sys.modules[fullname] = mod
        return sys.modules[fullname]


sys.meta_path.insert(0, MockFinder())
# ---------------------

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.bevfusion import BEVFusion
from scripts.run_torch_bevfusion import project_lidar_to_cameras


def unwrap(obj):
    for attr in ["data", "_data"]:
        if hasattr(obj, attr):
            obj = getattr(obj, attr)
            break
    if isinstance(obj, list) and len(obj) == 1: return obj[0]
    return obj


def compare_tensors(name, pt_tensor, onnx_tensor):
    pt_np = pt_tensor.detach().cpu().numpy()
    print(f"\n--- {name} ---")
    if pt_np.shape != onnx_tensor.shape:
        print(f"SHAPE MISMATCH: PyTorch {pt_np.shape} vs ONNX {onnx_tensor.shape}")
        return
    mae = np.abs(pt_np - onnx_tensor).mean()
    max_err = np.abs(pt_np - onnx_tensor).max()
    pt_flat = pt_np.flatten()
    onnx_flat = onnx_tensor.flatten()
    cos_sim = np.dot(pt_flat, onnx_flat) / (np.linalg.norm(pt_flat) * np.linalg.norm(onnx_flat) + 1e-9)

    print(f"MAE:               {mae:.6f}")
    print(f"Max Error:         {max_err:.6f}")
    print(f"Cosine Similarity: {cos_sim:.6f}")
    print(f"STATUS:            {'PASSED ✅' if cos_sim >= 0.99 else 'FAILED ❌'}")


def main():
    DATA_PATH = "data/example-data/example-data.pth"
    PT_CKPT = "weights/resnet50/bevfusion-det.pth"
    ONNX_CKPT = "weights/resnet50/camera.backbone.onnx"  # Back to the full ONNX

    print("1. Loading deterministic input data...")
    pth = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
    images = unwrap(pth["img"])
    points_tensor = unwrap(pth["points"])
    if isinstance(points_tensor, list): points_tensor = points_tensor[0]

    # Generate projected LiDAR depth
    depth_img = project_lidar_to_cameras(points_tensor, unwrap(pth["lidar2image"]), unwrap(pth["img_aug_matrix"]))

    print("2. Initializing PyTorch Backbone & LSS...")
    device = torch.device("cpu")
    model = BEVFusion()
    model.load_pretrained(PT_CKPT)
    model.eval().to(device)

    print("3. Initializing ONNX Runtime...")
    sess = ort.InferenceSession(ONNX_CKPT, providers=["CPUExecutionProvider"])

    print("4. Running PyTorch Inference...")
    # After bev_pool, before downsample
    with torch.no_grad():
        B, N = 1, 6
        imgs_flat = images.view(-1, 3, 256, 704)
        cam_feats = model.backbone(imgs_flat)
        cam_feats = model.neck(cam_feats)
        cam_feats = cam_feats.view(B, N, 256, 32, 88)

        calibration = {
            "camera2lidar": unwrap(pth["camera2lidar"]),
            "intrinsics": unwrap(pth["camera_intrinsics"]),
            "img_aug_matrix": unwrap(pth["img_aug_matrix"]),
            "lidar_aug_matrix": unwrap(pth["lidar_aug_matrix"]),
        }

        # Run LSS without downsample
        img_feats = cam_feats
        depth_input = depth_img

        # Get geometry
        geom = model.lss.get_geometry(
            calibration["camera2lidar"][..., :3, :3],
            calibration["camera2lidar"][..., :3, 3],
            calibration["intrinsics"][..., :3, :3],
            calibration["img_aug_matrix"][..., :3, :3],
            calibration["img_aug_matrix"][..., :3, 3],
        )

        # Lift
        lifted = model.lss.get_cam_feats(img_feats, depth_input)

        # Pool — this is what we need to verify
        bev_pre_downsample = model.lss.bev_pool(geom, lifted)
        print(f"BEV pre-downsample: {bev_pre_downsample.shape}")
        print(f"  min={bev_pre_downsample.min():.3f}, max={bev_pre_downsample.max():.3f}")
        print(f"  nonzero: {(bev_pre_downsample != 0).sum().item()} / {bev_pre_downsample.numel()}")

        # Our downsample
        our_output = model.lss.downsample(bev_pre_downsample)
        print(f"Our downsample: {our_output.shape}")

        # NVIDIA downsample
        sess_vt = ort.InferenceSession("weights/resnet50/camera.vtransform.onnx",
                                       providers=["CPUExecutionProvider"])
        for inp in sess_vt.get_inputs():
            print(f"  VT ONNX input: {inp.name} {inp.shape}")

        nvidia_output = sess_vt.run(None, {"feat_in": bev_pre_downsample.numpy()})
        nvidia_out = torch.from_numpy(nvidia_output[0])
        print(f"NVIDIA downsample: {nvidia_out.shape}")

        # Compare
        cos_sim = torch.nn.functional.cosine_similarity(
            our_output.flatten().unsqueeze(0),
            nvidia_out.flatten().unsqueeze(0)
        ).item()
        print(f"\nDownsample cosine similarity: {cos_sim:.6f}")
        print(f"Max abs diff: {(our_output - nvidia_out).abs().max():.6f}")


if __name__ == "__main__":
    main()