cmake_minimum_required(VERSION 3.18)
project(bevfusion LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# --- TensorRT ---
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
        HINTS /usr/include/x86_64-linux-gnu
        /usr/local/tensorrt/include
        $ENV{TENSORRT_DIR}/include
)

find_library(TENSORRT_LIB nvinfer
        HINTS /usr/lib/x86_64-linux-gnu
        /usr/local/tensorrt/lib
        $ENV{TENSORRT_DIR}/lib
)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIB)
    message(FATAL_ERROR "TensorRT not found. Set TENSORRT_DIR or install tensorrt.")
endif()
message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT lib:     ${TENSORRT_LIB}")

find_package(CUDA REQUIRED)
find_package(Protobuf REQUIRED)
set(SPCONV_DIR ${CMAKE_SOURCE_DIR}/3DSparseConvolution/libspconv)

add_library(bevfusion_lib
        # Core
        src/bevfusion/pipeline.cpp
        src/bevfusion/inference.cpp

        # Camera
        src/bevfusion/camera/geometry.cu
        src/bevfusion/camera/bevpool.cu

        # LiDAR
        src/bevfusion/lidar/lidar-scn.cpp
        src/bevfusion/lidar/voxelization.cu
        src/bevfusion/lidar/onnx-parser.cpp

        # Common
        src/common/fp16_convert.cu

        # Protobuf (NVIDIA spconv)
        src/onnx/onnx-ml.pb.cpp
        src/onnx/onnx-operators-ml.pb.cpp
)

target_include_directories(bevfusion_lib PUBLIC
        ${CMAKE_SOURCE_DIR}/include
        ${TENSORRT_INCLUDE_DIR}
        ${CUDA_INCLUDE_DIRS}
        ${SPCONV_DIR}/include
        ${Protobuf_INCLUDE_DIRS}
)

target_link_libraries(bevfusion_lib PUBLIC
        ${TENSORRT_LIB}
        ${CUDA_LIBRARIES}
        ${SPCONV_DIR}/lib/x86_64_cuda12.8/libspconv.so
        ${Protobuf_LIBRARIES}
)

add_executable(bevfusion_demo
        main.cpp
        include/common/check.h
        include/bevfusion/types.h
)

target_link_libraries(bevfusion_demo PRIVATE bevfusion_lib)