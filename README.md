# BEVFusion Simplified

Clean reimplementation of [BEVFusion](https://arxiv.org/abs/2205.13542) (Liang et al., NeurIPS 2022) for multi-sensor 3D perception — from pure PyTorch to deployed C++/TensorRT.

## Overview

This project reimplements BEVFusion from scratch without mmdetection dependencies, then deploys it as a C++/TensorRT pipeline with CUDA kernels. 

The goal: a readable, modular, deployment-ready 3D object detection system fusing 4+ cameras with LiDAR.

**Architecture:**
![Architecture](doc_images/arch.png)

## Quick Start

**Prerequisites:**
- NVIDIA GPU with CUDA 12.x+
- TensorRT 10.x (`trtexec` on PATH)
- Python 3.11+ with `uv` or `pip`
- CMake 3.18+, g++ with C++17

**Setup:**

```bash
# 1. Python environment (using uv)
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```
```bash
# 2. Download weights
#    Place in weights/resnet50/:
#      bevfusion-det.pth         — PyTorch checkpoint (from NVIDIA model.zip)
#      lidar.backbone.xyz.onnx   — spconv engine (from NVIDIA model.zip)
#    Place in data/example-data/:
#      example-data.pth          — sample scene (from NVIDIA)
```

```bash
# 3. Configure CUDA and TensorRT paths
#    Verify CUDA:
which nvcc                        # should print /usr/local/cuda/bin/nvcc
echo $CUDA_HOME                   # should be /usr/local/cuda

#    If not set:
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH

#    Verify TensorRT:
which trtexec                     # should be on PATH
#    If TensorRT is in a custom location:
export TENSORRT_DIR=/path/to/TensorRT
export PATH=$TENSORRT_DIR/bin:$PATH
export LD_LIBRARY_PATH=$TENSORRT_DIR/lib:$LD_LIBRARY_PATH

# 4. spconv library (for LiDAR C++ backbone)
#    The repo includes libspconv.so in cpp/3DSparseConvolution/
#    If running on different CUDA version, replace with matching lib from:
#    https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/libraries/3DSparseConvolution
```


**Run:**
```bash
# Always activate the environment first
source .venv/bin/activate

# Then run any make command
make torch_inference       # PyTorch inference
make export_onnx           # Export ONNX
make convert_trt           # Build TRT engines
make prepare_data          # Prepare data for C++
make build_cpp_bevfusion   # Build C++ (uses TENSORRT_DIR)
make run_cpp_bevfusion     # Run C++ inference
make eval_cpp_bevfusion    # Evaluate + visualize
```


**Run full pipeline:**
```bash
# 1. PyTorch inference + visualization
make torch_bevfusion

# 2. Export to ONNX (4 models)
make export_onnx

# 3. Convert ONNX → TensorRT engines
make convert_trt

# 4. Prepare binary data for C++
make prepare_data

# 5. Build C++ pipeline
make build_cpp_bevfusion

# 6. Run C++ inference (34.6 FPS)
make run_cpp_bevfusion

# 7. Evaluate + visualize C++ detections
make eval_cpp_bevfusion
```

## Results

### Detection Performance (NVIDIA example scene)

| Metric | Value |
|---|---|
| Precision | 0.838 |
| Recall | 0.886 |
| Avg Localization Error | 0.31 m |
| TP / FP / FN | 31 / 6 / 4 |

### Per-Class Recall

| Class | Recall |
|---|---|
| Car | 14/15 |
| Pedestrian | 8/8 |
| Barrier | 7/7 |
| Motorcycle | 2/3 |
| Truck | 0/1 |
| Construction Vehicle | 0/1 |

### C++ TensorRT Profiling (RTX 5070 Laptop, FP16)

| Stage | Time |
|---|---|
| Camera Backbone (TRT) | 9.3 ms |
| BEV Pool (CUDA) | 2.3 ms |
| VTransform (TRT) | 1.3 ms |
| LiDAR Backbone (spconv) | 7.9 ms |
| Fuser + Decoder (TRT) | 5.0 ms |
| Detection Head (TRT) | 3.1 ms |
| **Total** | **28.9 ms (34.6 FPS)** |

A 12× speedup was achieved by eliminating CPU↔GPU memory transfers between stages (349 ms → 29 ms).

### Visual Results

![bevfusion_output](output/cpp_bevfusion/mosaic.png)

Outputs are saved to `output/`:

```
output/
├── pure_torch/           # PyTorch inference results
│   ├── mosaic.png        # 6 cameras + BEV with 3D boxes
│   ├── bev.png           # Bird's eye view (GT white, predictions colored)
│   └── cam_*.png         # Per-camera 3D box projections
├── cpp_bevfusion/        # C++ TRT inference results
│   ├── mosaic.png
│   ├── bev.png
│   └── cam_*.png
└── detections.csv        # C++ detections for evaluation
```

## Project Structure

```
bevfusion_simplified/
├── models/                        # Pure PyTorch reimplementation
│   ├── bevfusion.py               # Full pipeline: forward pass
│   ├── backbone/resnet50.py       # ResNet-50 feature extractor
│   ├── neck/
│   │   ├── fpn.py                 # Top-down FPN (concat, not add)
│   │   └── lift_splat.py          # DepthLSS: camera → BEV
│   ├── lidar_encoder.py           # SECOND sparse 3D backbone
│   ├── fuse/conv_fuser.py         # Camera + LiDAR concat → conv
│   ├── decoder.py                 # BEV decoder (ResNet + FPN neck)
│   └── head/det_head.py           # TransFusion detection head
│
├── cpp/                           # C++ TensorRT deployment
│   ├── CMakeLists.txt
│   ├── main.cpp                   # Demo: load data → inference → CSV
│   ├── include/bevfusion/
│   │   ├── pipeline.hpp           # Pipeline API
│   │   ├── inference.hpp          # TRT engine wrapper
│   │   ├── types.h                # Detection struct, config
│   │   ├── camera/                # BEV pool + geometry kernels
│   │   └── lidar/                 # Voxelization + spconv
│   └── src/bevfusion/
│       ├── pipeline.cpp           # Full pipeline implementation
│       ├── inference.cpp          # TRT load/execute/output
│       ├── camera/                # CUDA kernels
│       └── lidar/                 # spconv integration
│
├── scripts/
│   ├── run_torch_bevfusion.py     # PyTorch inference + visualization
│   ├── export_onnx.py             # PyTorch → ONNX (4 models)
│   ├── convert_trt.sh             # ONNX → TensorRT engines
│   ├── export_sample_data.py      # example-data.pth → binary files
│   ├── evaluate_cpp.py            # Precision/recall + visualization
│   └── test_backbone.py           # Module-level verification
│
├── weights/
│   ├── resnet50/                  # Pretrained weights
│   ├── exported_onnx/             # Our ONNX exports
│   ├── trt_engines/               # TensorRT engines
│   └── sample_bin/                # Binary data for C++
│
├── Makefile                       # Build/run/evaluate commands
└── requirements.txt
```

## What Was Built From Scratch

Every PyTorch module was reimplemented without mmdetection/mmcv dependencies:

- **ResNet-50 backbone** — torchvision base, custom weight loading with key remapping from `encoders.camera.backbone.*`
- **FPN neck** — reverse-engineered from weight shapes: concat-based (not additive), with channel sizes `[768→256, 3072→256]` decoded from checkpoint
- **DepthLSS** — full Lift-Splat-Shoot with depth transform network, frustum creation, geometry projection, BEV scatter pooling (pure PyTorch fallback)
- **SECOND backbone** — spconv v2 integration with weight permutation fix (`v1: kX,kY,kZ,Cin,Cout → v2: Cout,kZ,kY,kX,Cin`)
- **ConvFuser** — concat + conv (336→256 channels: 80 camera + 256 LiDAR)
- **BEV Decoder** — stride pattern (`[1,2]` not `[2,2]`) corrected via NVIDIA ONNX comparison
- **TransFusion head** — custom decoder layer with position embeddings on Q/K only (not V), one-hot class encoding, heatmap NMS, global top-K
- **ONNX export** — 4 wrapper modules matching NVIDIA's split
- **C++ Pipeline** — TRT engine wrapper, zero-copy GPU pipeline, detection decode
- **Verification** — layer-by-layer cosine similarity against NVIDIA ONNX (>0.999 for all modules)

**Total: 713 pretrained parameters mapped across 7 modules, zero missing.**

## What Was Taken From NVIDIA

The following CUDA kernels and libraries were integrated from [NVIDIA's CUDA-BEVFusion](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion):

- **BEV Pool CUDA kernel** (`camera-bevpool.cu`) — scatter-add with sorted indices for coalesced memory access
- **Camera Geometry kernel** (`camera-geometry.cu`) — frustum → 3D point precomputation on GPU
- **Voxelization kernel** (`lidar-voxelization.cu`) — dynamic point → voxel assignment
- **spconv C++ library** (`libspconv.so`) — sparse 3D convolution engine for LiDAR backbone
- **LiDAR backbone weights** (`lidar.backbone.xyz.onnx`) — spconv's custom serialization format
- **Protobuf/ONNX parser** — for loading spconv engine weights

These components have no standard ONNX equivalent and require custom CUDA implementations. Integration required adapting data formats (FP32↔FP16 conversion), matching memory layouts, and verifying end-to-end correctness.

## Key Design Decisions

1. **Pure CNN backbone (ResNet-50)** — no transformers in the feature extraction path, directly deployable on constrained accelerators
2. **DepthLSS over simple LSS** — uses projected LiDAR depth as additional input to the depth prediction network, improving depth estimation accuracy
3. **TransFusion detection head** — transformer-based refinement of top-K heatmap proposals. Contains attention layers (not pure CNN), which would need replacement for Hailo-8 deployment
4. **Zero-copy GPU pipeline** — 12× speedup by keeping all intermediate tensors on GPU, only copying final detections to host
5. **Modular ONNX split** — 4 separate models matching NVIDIA's decomposition, with BEV pool and voxelization as standalone CUDA kernels

## Limitations & Future Work

**Not completed due to time constraints:**

- **nuScenes multi-scene inference** — preprocessing pipeline (image augmentation chain) needs further calibration alignment for arbitrary scenes. Works correctly on NVIDIA's preprocessed example data.
- **Semantic segmentation** — architecture defined (`seg_head.py`), no pretrained weights available in the detection checkpoint
- **ROS2 integration** — planned but not implemented. Would subscribe to camera + LiDAR topics, publish `Detection3DArray`
- **INT8 quantization** — NVIDIA provides INT8 weights (`resnet50int8/`). Integration requires calibration data pipeline.
- **Hailo-8 deployment analysis** — ResNet-50 + FPN + DepthLSS are pure CNN (compatible). TransFusion head has attention/LayerNorm (incompatible — would swap for CenterHead). Voxelization + sparse conv would run on host CPU.
- **Nsight Systems profiling** — basic per-stage timing implemented, detailed kernel-level analysis not done

**Achievable with additional time:**
- Fix nuScenes preprocessing to match training augmentation exactly
- Add NMS post-processing (distance-based, per-class)
- Orin AGX cross-compilation and benchmarking
- Segmentation head with separate checkpoint

## References

- [BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation](https://arxiv.org/abs/2205.13542) (MIT, NeurIPS 2022)
- [NVIDIA CUDA-BEVFusion](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion)
- [MIT BEVFusion](https://github.com/mit-han-lab/bevfusion)
- [nuScenes Dataset](https://www.nuscenes.org/)
```