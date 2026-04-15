#include "win-part.cuh"

// ─────────────────────────────────────────────────────────────────────────────
// WIN_PART
//
// Mirrors ggml_compute_forward_win_part_f32 in ggml-cpu/ops.cpp:
//
//   src shape : [ne00, ne01, ne02]   (C, H, W — or last three dims)
//   dst shape : [ne00, w,   w,   nep0*nep1]
//   params    : nep0, nep1, w
//
//   dst[i3 = py*nep0+px, i2, i1, i0]
//     = (py*w+i2 < ne02 && px*w+i1 < ne01) ? src[py*w+i2, px*w+i1, i0] : 0
//
// One CUDA thread per output element. f32 only.
// ─────────────────────────────────────────────────────────────────────────────

#define CUDA_WIN_PART_BLOCK_SIZE 256

static __global__ void win_part_f32(
        const float * __restrict__ src,
        float       * __restrict__ dst,
        const int nep0, const int nep1, const int w,
        const int ne00, const int ne01, const int ne02,
        const int ne0,  const int ne1,  const int ne2,  const int ne3) {
    const int i0 = threadIdx.x + blockIdx.x * blockDim.x;
    if (i0 >= ne0) {
        return;
    }
    const int i1 = blockIdx.y;            // 0 .. w-1
    const int i23 = blockIdx.z;           // encodes (i3, i2)
    const int i2 = i23 % ne2;
    const int i3 = i23 / ne2;
    if (i2 >= ne2 || i3 >= ne3) {
        return;
    }

    const int px = i3 % nep0;
    const int py = i3 / nep0;

    const int src_r = py * w + i2;   // row in original tensor (ne02 axis)
    const int src_c = px * w + i1;   // col in original tensor (ne01 axis)

    float val = 0.0f;
    if (src_r < ne02 && src_c < ne01) {
        const int64_t src_idx =
            (int64_t)src_r * ne01 * ne00 +
            (int64_t)src_c * ne00 +
            i0;
        val = src[src_idx];
    }

    const int64_t dst_idx =
        (int64_t)i3 * ne2 * ne1 * ne0 +
        (int64_t)i2 * ne1 * ne0 +
        (int64_t)i1 * ne0 +
        i0;
    dst[dst_idx] = val;
}

void ggml_cuda_op_win_part(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t nep0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t nep1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t w    = ((const int32_t *)(dst->op_params))[2];

    const int ne00 = (int)src0->ne[0];
    const int ne01 = (int)src0->ne[1];
    const int ne02 = (int)src0->ne[2];

    const int ne0 = (int)dst->ne[0];
    const int ne1 = (int)dst->ne[1];
    const int ne2 = (int)dst->ne[2];
    const int ne3 = (int)dst->ne[3];

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne3 == nep0 * nep1);

    const int num_blocks_x = (ne0 + CUDA_WIN_PART_BLOCK_SIZE - 1) / CUDA_WIN_PART_BLOCK_SIZE;
    dim3 grid_dim(num_blocks_x, ne1, ne2 * ne3);

    win_part_f32<<<grid_dim, CUDA_WIN_PART_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) src0->data, (float *) dst->data,
        nep0, nep1, w,
        ne00, ne01, ne02,
        ne0, ne1, ne2, ne3);
}

// ─────────────────────────────────────────────────────────────────────────────
// WIN_UNPART
//
// Mirrors ggml_compute_forward_win_unpart_f32:
//
//   src shape : [ne00, w, w, N]      (windows, N = npx*npy after padding)
//   dst shape : [ne00, ne1, ne2]     (padded composite)
//   params    : w
//
//   padding:   px = (w - ne1 % w) % w,  npx = (px + ne1) / w
//   for each dst element (i0, i1, i2):
//     ip1 = i1 / w,  ip2 = i2 / w
//     i01 = i1 % w,  i02 = i2 % w
//     dst[i2, i1, i0] = src[ip2*npx + ip1, i02, i01, i0]
//
// Note: the CPU reference only copies; the dst layout must be already sized
// to the *unpadded* region, so we just gather from the right window.
// ─────────────────────────────────────────────────────────────────────────────

static __global__ void win_unpart_f32(
        const float * __restrict__ src,
        float       * __restrict__ dst,
        const int w, const int npx,
        const int ne00, const int ne01, const int ne02,
        const int ne0,  const int ne1,  const int ne2) {
    const int i0 = threadIdx.x + blockIdx.x * blockDim.x;
    if (i0 >= ne0) {
        return;
    }
    const int i1 = blockIdx.y;
    const int i2 = blockIdx.z;
    if (i1 >= ne1 || i2 >= ne2) {
        return;
    }

    const int ip2 = i2 / w;
    const int ip1 = i1 / w;
    const int i02 = i2 % w;
    const int i01 = i1 % w;

    const int64_t src_idx =
        (int64_t)(ip2 * npx + ip1) * ne02 * ne01 * ne00 +
        (int64_t)i02 * ne01 * ne00 +
        (int64_t)i01 * ne00 +
        i0;
    const int64_t dst_idx =
        (int64_t)i2 * ne1 * ne0 +
        (int64_t)i1 * ne0 +
        i0;
    dst[dst_idx] = src[src_idx];
}

void ggml_cuda_op_win_unpart(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t w = ((const int32_t *)(dst->op_params))[0];

    const int ne00 = (int)src0->ne[0];
    const int ne01 = (int)src0->ne[1];
    const int ne02 = (int)src0->ne[2];

    const int ne0 = (int)dst->ne[0];
    const int ne1 = (int)dst->ne[1];
    const int ne2 = (int)dst->ne[2];

    GGML_ASSERT(ne0 == ne00);

    const int px  = (w - ne1 % w) % w;
    const int npx = (px + ne1) / w;

    const int num_blocks_x = (ne0 + CUDA_WIN_PART_BLOCK_SIZE - 1) / CUDA_WIN_PART_BLOCK_SIZE;
    dim3 grid_dim(num_blocks_x, ne1, ne2);

    win_unpart_f32<<<grid_dim, CUDA_WIN_PART_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) src0->data, (float *) dst->data,
        w, npx,
        ne00, ne01, ne02,
        ne0, ne1, ne2);
}
