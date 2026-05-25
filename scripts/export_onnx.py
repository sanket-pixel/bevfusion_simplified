"""
Export BEVFusion to ONNX — matching NVIDIA's split.

Exported models:
  1. camera_backbone.onnx   — ResNet50 + FPN + dtransform + depthnet
                               Input:  img (1,6,3,256,704), depth (1,6,1,256,704)
                               Output: camera_feature (6,32,88,80), camera_depth_weights (6,118,32,88)

  2. camera_vtransform.onnx — BEV downsample (stride-2 convs)
                               Input:  feat_in (1,80,360,360)
                               Output: feat_out (1,80,180,180)

  3. fuser.onnx             — Camera BEV + LiDAR BEV concat + conv
                               Input:  camera (1,80,180,180), lidar (1,256,180,180)
                               Output: fused (1,256,180,180)

  4. decoder_head.onnx      — BEV decoder + TransFusion detection head
                               Input:  fused (1,256,180,180)
                               Output: score, rot, dim, reg, height, vel

NOT exported (requires custom CUDA kernels):
  - LiDAR backbone (spconv sparse 3D convolutions)
  - BEV pooling (scatter-add into BEV grid)
  - Voxelization (dynamic point count)

Usage:
    python scripts/export_onnx.py
"""

import os
import sys
import torch
from torch import nn

sys.path.insert(0, ".")

from models.bevfusion import BEVFusion

CKPT_PATH = "weights/resnet50/bevfusion-det.pth"
OUT_DIR = "weights/exported_onnx"
OPSET = 17


# ==============================================================================
# Wrapper modules for clean ONNX export
# ==============================================================================

class CameraBackboneExport(nn.Module):
    """
    Wraps: ResNet50 + FPN + dtransform + depthnet.
    Produces camera features and depth weights (before BEV pooling).
    """

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.neck = model.neck
        self.dtransform = model.lss.dtransform
        self.depthnet = model.lss.depthnet
        self.D = model.lss.D  # 118
        self.C = model.lss.C  # 80

    def forward(self, img, depth):
        """
        Args:
            img:   (1, 6, 3, 256, 704)
            depth: (1, 6, 1, 256, 704)
        Returns:
            camera_feature:       (6, 32, 88, 80) — context features, channels last
            camera_depth_weights: (6, 118, 32, 88) — depth distribution
        """
        B, N, C, H, W = img.shape

        # Backbone + FPN
        x = img.view(B * N, C, H, W)
        x = self.backbone(x)
        x = self.neck(x)                          # (6, 256, 32, 88)

        # Depth transform
        d = depth.view(B * N, 1, H, W)
        d = self.dtransform(d)                     # (6, 64, 32, 88)

        # Concat + depthnet
        x = torch.cat([d, x], dim=1)              # (6, 320, 32, 88)
        x = self.depthnet(x)                       # (6, 198, 32, 88)

        # Split into depth weights and context
        depth_weights = x[:, :self.D].softmax(dim=1)  # (6, 118, 32, 88)
        context = x[:, self.D:(self.D + self.C)]       # (6, 80, 32, 88)

        # Context to channels-last to match NVIDIA format
        context = context.permute(0, 2, 3, 1)          # (6, 32, 88, 80)

        return context, depth_weights


class CameraVTransformExport(nn.Module):
    """Wraps: BEV downsample (stride-2 conv block)."""

    def __init__(self, model):
        super().__init__()
        self.downsample = model.lss.downsample

    def forward(self, feat_in):
        """
        Args:
            feat_in:  (1, 80, 360, 360)
        Returns:
            feat_out: (1, 80, 180, 180)
        """
        return self.downsample(feat_in)


class FuserExport(nn.Module):
    """Wraps: ConvFuser + BEV Decoder."""

    def __init__(self, model):
        super().__init__()
        self.fuser = model.fuser
        self.decoder = model.decoder

    def forward(self, camera, lidar):
        """
        Args:
            camera: (1, 80, 180, 180)
            lidar:  (1, 256, 180, 180)
        Returns:
            middle: (1, 512, 180, 180)
        """
        fused = self.fuser(camera, lidar)
        return self.decoder(fused)


class DetectionHeadExport(nn.Module):
    """
    Wraps: TransFusion detection head.
    Outputs decoded predictions (sigmoid scores, absolute grid positions).
    """

    def __init__(self, model):
        super().__init__()
        self.head = model.det_head

    def forward(self, middle):
        """
        Args:
            middle: (1, 512, 180, 180)
        Returns:
            score:  (1, 10, 200) — sigmoid scores
            rot:    (1, 2, 200)
            dim:    (1, 3, 200)
            reg:    (1, 2, 200) — absolute grid positions
            height: (1, 1, 200)
            vel:    (1, 2, 200)
        """
        preds = self.head(middle)[0]

        score = preds["heatmap"].sigmoid()
        rot = preds["rot"]
        dim = preds["dim"]
        reg = preds["center"]    # already absolute (residual + query_pos)
        height = preds["height"]
        vel = preds["vel"]

        return score, rot, dim, reg, height, vel


# ==============================================================================
# Export functions
# ==============================================================================

import os
import torch
import onnx


def export_model(module, inputs, input_names, output_names, filename):
    """Export a module to ONNX with validation and auto-stitching."""
    path = os.path.join(OUT_DIR, filename)

    # 1. Standard PyTorch Export (no invalid kwargs)
    # If the model > 2GB, PyTorch will automatically create an external data file.
    torch.onnx.export(
        module,
        inputs,
        path,
        input_names=input_names,
        output_names=output_names,
        opset_version=OPSET,
        do_constant_folding=True,
    )

    # PyTorch usually names the external data file exactly the same but with '.data' appended
    # or sometimes just dynamically links it in the same directory.
    data_file_path = path + ".data"

    # 2. Try to merge it back into one file (Only works if the total size < 2GB)
    if os.path.exists(data_file_path):
        print(f"  ⚠️ External data detected. Attempting to merge {filename} into a single file...")

        try:
            # Load the split model
            onnx_model = onnx.load(path, load_external_data=True)

            # Save it back out, forcing it into a single file
            onnx.save_model(
                onnx_model,
                path,
                save_as_external_data=False
            )

            # If successful, delete the loose .data file
            os.remove(data_file_path)
            print("  ✓ Successfully merged into a single ONNX file.")

        except ValueError as e:
            if "exceeds maximum protobuf size of 2GB" in str(e):
                print(
                    f"  🛑 Cannot merge: Model exceeds the 2GB Protobuf limit. You MUST deploy this as two files (.onnx and .data).")
            else:
                raise e

    # Verify final footprint
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  ✓ {filename:<30s} {size_mb:>7.1f} MB")

    return path


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load model
    print("Loading model...")
    model = BEVFusion()
    model.load_pretrained(CKPT_PATH)
    model.eval()

    print(f"\nExporting to {OUT_DIR}/\n")

    # --- 1. Camera Backbone ---
    print("1. Camera Backbone (ResNet50 + FPN + DepthNet)")
    cam_export = CameraBackboneExport(model)
    cam_export.eval()

    img_dummy = torch.randn(1, 6, 3, 256, 704)
    depth_dummy = torch.randn(1, 6, 1, 256, 704)

    with torch.no_grad():
        cam_out = cam_export(img_dummy, depth_dummy)
        print(f"     camera_feature:       {cam_out[0].shape}")
        print(f"     camera_depth_weights: {cam_out[1].shape}")

    export_model(
        cam_export,
        (img_dummy, depth_dummy),
        ["img", "depth"],
        ["camera_feature", "camera_depth_weights"],
        "camera_backbone.onnx",
    )

    # --- 2. Camera VTransform (Downsample) ---
    print("2. Camera VTransform (BEV Downsample)")
    vt_export = CameraVTransformExport(model)
    vt_export.eval()

    bev_dummy = torch.randn(1, 80, 360, 360)

    with torch.no_grad():
        vt_out = vt_export(bev_dummy)
        print(f"     feat_out: {vt_out.shape}")

    export_model(
        vt_export,
        (bev_dummy,),
        ["feat_in"],
        ["feat_out"],
        "camera_vtransform.onnx",
    )

    # --- 3. Fuser + Decoder ---
    print("3. Fuser + Decoder")
    fuser_export = FuserExport(model)
    fuser_export.eval()

    cam_bev_dummy = torch.randn(1, 80, 180, 180)
    lid_bev_dummy = torch.randn(1, 256, 180, 180)

    with torch.no_grad():
        fused_out = fuser_export(cam_bev_dummy, lid_bev_dummy)
        print(f"     middle: {fused_out.shape}")

    export_model(
        fuser_export,
        (cam_bev_dummy, lid_bev_dummy),
        ["camera", "lidar"],
        ["middle"],
        "fuser.onnx",
    )

    # --- 4. Detection Head ---
    print("4. Detection Head (TransFusion)")
    head_export = DetectionHeadExport(model)
    head_export.eval()

    mid_dummy = torch.randn(1, 512, 180, 180)

    with torch.no_grad():
        head_out = head_export(mid_dummy)
        names = ["score", "rot", "dim", "reg", "height", "vel"]
        for n, t in zip(names, head_out):
            print(f"     {n}: {t.shape}")

    export_model(
        head_export,
        (mid_dummy,),
        ["middle"],
        ["score", "rot", "dim", "reg", "height", "vel"],
        "decoder_head.onnx",
    )

    # --- Summary ---
    print(f"\n{'='*50}")
    print(f"Export complete. Files in {OUT_DIR}/")
    print(f"{'='*50}")
    print(f"\n  camera_backbone.onnx    — img + depth → features + depth_weights")
    print(f"  camera_vtransform.onnx  — BEV 360×360 → 180×180")
    print(f"  fuser.onnx              — camera BEV + lidar BEV → decoded features")
    print(f"  decoder_head.onnx       — features → 3D detections")
    print(f"\n  NOT exported:")
    print(f"    LiDAR backbone   — spconv sparse 3D conv (no ONNX support)")
    print(f"    BEV pooling      — scatter-add (custom CUDA kernel)")
    print(f"    Voxelization     — dynamic point count (custom CUDA kernel)")


if __name__ == "__main__":
    main()