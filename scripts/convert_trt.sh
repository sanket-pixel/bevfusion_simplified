#!/bin/bash
# ==============================================================================
# Convert ONNX models to TensorRT engines
#
# Requires: trtexec (comes with TensorRT installation)
#   apt-get install -y tensorrt
#   or: pip install tensorrt
#
# Usage:
#   chmod +x scripts/convert_trt.sh
#   ./scripts/convert_trt.sh
#   ./scripts/convert_trt.sh --fp16        # FP16 precision
#   ./scripts/convert_trt.sh --int8        # INT8 precision
# ==============================================================================

set -e

ONNX_DIR="weights/exported_onnx"
TRT_DIR="weights/trt_engines"
PRECISION="${1:--fp16}"

mkdir -p "$TRT_DIR"

echo "================================================"
echo "ONNX → TensorRT Conversion"
echo "Precision: $PRECISION"
echo "================================================"
echo ""

# Models to convert: name, onnx file
MODELS=(
    "camera_backbone:camera_backbone.onnx"
    "camera_vtransform:camera_vtransform.onnx"
    "fuser:fuser.onnx"
    "decoder_head:decoder_head.onnx"
)

for entry in "${MODELS[@]}"; do
    name="${entry%%:*}"
    onnx="${entry##*:}"
    onnx_path="$ONNX_DIR/$onnx"
    engine_path="$TRT_DIR/${name}.engine"

    echo "  Looking for: $onnx_path"
    if [ ! -f "$onnx_path" ]; then
        echo "⚠ SKIP  $onnx — not found"
        continue
    fi

    echo "▸ Converting $name"
    echo "  Input:  $onnx_path"
    echo "  Output: $engine_path"

    CMD="trtexec --onnx=$onnx_path --saveEngine=$engine_path --fp16"
    echo "  CMD: $CMD"
    eval $CMD 2>&1 | tail -5

    if [ -f "$engine_path" ]; then
        size=$(du -h "$engine_path" | cut -f1)
        echo "  ✓ Done — $size"
    else
        echo "  ✗ Failed"
    fi
    echo ""
done

echo "================================================"
echo "Engines saved to $TRT_DIR/"
ls -lh "$TRT_DIR/"
echo "================================================"