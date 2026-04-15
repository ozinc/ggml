#include "pool1d.cuh"

#include <cfloat>

// Mirrors ggml_compute_forward_pool_1d_ksp in ggml-cpu/ops.cpp.
//
// src shape: [IW, ...], row stride = nb1 bytes
// dst shape: [OW, ...], row stride = nb1 bytes (dst row stride)
// For each (row, ow):
//   base = ow*s - p;  accumulate k source elements at positions base..base+k-1 (skip OOB)
//   avg  = sum / count
//   max  = max
//
// One thread per output element. Row stride (nb) is expressed in elements (float).

template <typename Ti>
static __global__ void pool1d_kernel(
        const Ti * __restrict__ src, float * __restrict__ dst,
        const int IW, const int OW,
        const int k, const int s, const int p,
        const int src_stride_row, const int dst_stride_row,
        const int parallel_elements,
        const enum ggml_op_pool op) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= parallel_elements) {
        return;
    }
    const int ir = idx / OW;
    const int ow = idx % OW;

    const Ti * srow = src + ir * src_stride_row;
    float    * drow = dst + ir * dst_stride_row;

    const int base = ow * s - p;
    float res;
    int   count = 0;
    switch (op) {
        case GGML_OP_POOL_AVG: res = 0.0f;     break;
        case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
        default:               res = 0.0f;     break;
    }

    for (int ki = 0; ki < k; ++ki) {
        const int j = base + ki;
        if (j < 0 || j >= IW) {
            continue;
        }
        float v;
        if constexpr (sizeof(Ti) == sizeof(float)) {
            v = (float) srow[j];
        } else {
            // half
            v = __half2float(srow[j]);
        }
        switch (op) {
            case GGML_OP_POOL_AVG: res += v; break;
            case GGML_OP_POOL_MAX: res = fmaxf(res, v); break;
            default: break;
        }
        ++count;
    }

    if (op == GGML_OP_POOL_AVG) {
        res = count > 0 ? (res / count) : 0.0f;
    }
    drow[ow] = res;
}

void ggml_cuda_op_pool1d(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);

    const int32_t * opts = (const int32_t *) dst->op_params;
    const enum ggml_op_pool op = static_cast<enum ggml_op_pool>(opts[0]);
    const int k = opts[1];
    const int s = opts[2];
    const int p = opts[3];

    const int IW = (int) src0->ne[0];
    const int OW = (int) dst->ne[0];

    // Number of independent rows = ggml_nrows(src) = product of ne[1..3].
    const int64_t nr = src0->ne[1] * src0->ne[2] * src0->ne[3];

    const int src_stride_row = (int)(src0->nb[1] / ggml_type_size(src0->type));
    const int dst_stride_row = (int)(dst->nb[1]  / ggml_type_size(dst->type));

    const int parallel_elements = (int)(nr * OW);
    const int num_blocks = (parallel_elements + CUDA_POOL1D_BLOCK_SIZE - 1) / CUDA_POOL1D_BLOCK_SIZE;

    if (src0->type == GGML_TYPE_F32) {
        pool1d_kernel<float><<<num_blocks, CUDA_POOL1D_BLOCK_SIZE, 0, ctx.stream()>>>(
            (const float *) src0->data, (float *) dst->data,
            IW, OW, k, s, p, src_stride_row, dst_stride_row, parallel_elements, op);
    } else {
        pool1d_kernel<half><<<num_blocks, CUDA_POOL1D_BLOCK_SIZE, 0, ctx.stream()>>>(
            (const half *) src0->data, (float *) dst->data,
            IW, OW, k, s, p, src_stride_row, dst_stride_row, parallel_elements, op);
    }
}
