#pragma once
#include "common.cuh"

// WIN_PART: split a 3D tensor into non-overlapping windows (used by SAM/ViT).
// WIN_UNPART: inverse — reassemble windows back into a 3D tensor.
// Both ops are pure data movement; f32 only (matches CPU reference).

void ggml_cuda_op_win_part  (ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_win_unpart(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
