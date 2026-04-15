#pragma once
#include "common.cuh"

// POOL_1D: 1D max or average pooling over the innermost dimension.
// One CUDA thread per output element. f32 or f16 source → f32 dst.

#define CUDA_POOL1D_BLOCK_SIZE 256

void ggml_cuda_op_pool1d(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
