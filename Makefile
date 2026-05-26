# ==============================================================================
# BEVFusion Simplified — Top-level Makefile
# ==============================================================================

# Paths
WEIGHTS_DIR     := weights
ONNX_DIR        := $(WEIGHTS_DIR)/exported_onnx
TRT_DIR         := $(WEIGHTS_DIR)/trt_engines
SAMPLE_BIN_DIR  := $(WEIGHTS_DIR)/sample_bin
CPP_DIR         := cpp
CPP_BUILD       := $(CPP_DIR)/cmake-build-release
OUTPUT_DIR      := output

# Python
PYTHON          := python

.PHONY: all clean help

# ==============================================================================
# Full pipeline
# ==============================================================================

all: torch_inference export_onnx convert_trt build_cpp run_cpp evaluate
	@echo "\n=== Full pipeline complete ==="

# ==============================================================================
# 1. PyTorch inference on sample data
# ==============================================================================

torch_bevfusion:
	@echo "\n=== Running PyTorch BEVFusion ==="
	$(PYTHON) scripts/run_torch_bevfusion.py

# ==============================================================================
# 2. Export ONNX models
# ==============================================================================

export_onnx:
	@echo "\n=== Exporting ONNX models ==="
	@mkdir -p $(ONNX_DIR)
	$(PYTHON) scripts/export_onnx.py

# ==============================================================================
# 3. Convert ONNX → TensorRT engines
# ==============================================================================

convert_trt:
	@echo "\n=== Converting ONNX → TensorRT ==="
	@mkdir -p $(TRT_DIR)
	@bash scripts/convert_trt.sh

# ==============================================================================
# 4. Prepare sample data (export bins for C++)
# ==============================================================================

prepare_data:
	@echo "\n=== Preparing sample data ==="
	@mkdir -p $(SAMPLE_BIN_DIR)
	$(PYTHON) scripts/export_sample_data.py

# ==============================================================================
# 5. Build C++ pipeline
# ==============================================================================

build_cpp_bevfusion:
	@echo "\n=== Building C++ BEVFusion ==="
	@mkdir -p $(CPP_BUILD)
	@cd $(CPP_BUILD) && cmake .. \
		-DCMAKE_BUILD_TYPE=Release \
		-DTENSORRT_DIR=$${TENSORRT_DIR:-/usr} \
		&& make -j$$(nproc)

# ==============================================================================
# 6. Run C++ inference
# ==============================================================================

run_cpp_bevfusion: build_cpp_bevfusion
	@echo "\n=== Running C++ BEVFusion ==="
	@mkdir -p $(OUTPUT_DIR)
	@cd $(CPP_BUILD) && ./bevfusion_demo

# ==============================================================================
# 7. Evaluate + Visualize
# ==============================================================================

eval_cpp_bevfusion:
	@echo "\n=== Evaluating detections ==="
	@mkdir -p $(OUTPUT_DIR)
	$(PYTHON) scripts/evaluate_cpp.py