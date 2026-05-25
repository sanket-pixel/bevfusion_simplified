#include "common/fp16_convert.h"

__global__ void float2half_kernel(const float* in, __half* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2half(in[i]);
}

void launch_float2half(const float* in, __half* out, int n, cudaStream_t stream) {
  int t = 256;
  float2half_kernel<<<(n + t - 1) / t, t, 0, stream>>>(in, out, n);
}

__global__ void half2float_kernel(const __half* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __half2float(in[i]);
}

void launch_half2float(const __half* in, float* out, int n, cudaStream_t stream) {
  int t = 256;
  half2float_kernel<<<(n + t - 1) / t, t, 0, stream>>>(in, out, n);
}