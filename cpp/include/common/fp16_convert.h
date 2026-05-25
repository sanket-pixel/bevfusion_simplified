#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

void launch_float2half(const float* in, __half* out, int n, cudaStream_t stream = nullptr);
void launch_half2float(const __half* in, float* out, int n, cudaStream_t stream = nullptr);