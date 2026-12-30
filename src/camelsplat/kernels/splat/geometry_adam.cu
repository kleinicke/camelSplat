/*
 * SPDX-FileCopyrightText: Copyright 2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Adapted for camelSplat from fastforks/gsplat@cuda-kernels (gsplat/cuda/csrc/GeometryAdamCUDA.cu): host launchers removed, extern "C" entry points added.
// Added since: the extra gradient (g2) that the fork takes for the means also for rotation, scale and opacity.

#pragma once

#include "accutile.cuh"
#include "common.h"
#include "utils.cuh"

namespace gsplat
{

struct GeomAdamParam
{
    float *p;
    void *m, *v;      // float32, or bfloat16 bits (uint16_t) when bf16
    bool bf16;        // moments stored as bfloat16, stochastically rounded
    uint32_t sr_key;  // rounding stream for this parameter and step
    const float *g2; // optional second gradient w.r.t. the parameter, added to the fused one
    float beta1, beta2, eps, step_size, bc2_sqrt;
    bool skip; // no gradient this step: torch.optim.Adam skips the parameter
};

extern "C" __device__ float __nv_expf(float);

// torch.exp / torch.sigmoid on CUDA, bit for bit. The library expf is called
// directly because -use_fast_math would turn expf() into __expf(). Results in
// the denormal range (|x| > ~87) are flushed to zero under fast math, where
// torch keeps the denormal.
__device__ __forceinline__ float act_exp(const float x) { return __nv_expf(x); }
__device__ __forceinline__ float act_sigmoid(const float x)
{
    return __fdiv_rn(1.f, __fadd_rn(1.f, __nv_expf(-x)));
}

__device__ __forceinline__ uint32_t geom_sr_hash(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
__device__ __forceinline__ float geom_ld(const GeomAdamParam &q, const void *a, const int64_t i)
{
    return q.bf16 ? __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t *>(a)[i]) << 16)
                  : static_cast<const float *>(a)[i];
}
__device__ __forceinline__ void geom_st(const GeomAdamParam &q, void *a, const int64_t i, const float x, const uint32_t salt)
{
    if(q.bf16)
    {
        const uint32_t r = geom_sr_hash(static_cast<uint32_t>(i) * 0x9e3779b1u ^ geom_sr_hash(q.sr_key + salt));
        static_cast<uint16_t *>(a)[i] = static_cast<uint16_t>((__float_as_uint(x) + (r & 0xffffu)) >> 16);
    }
    else
    {
        static_cast<float *>(a)[i] = x;
    }
}

// The torch.optim.Adam update of element i given its (activated) gradient and
// current value p; writes p, m, v.
__device__ __forceinline__ void geom_adam_apply(const GeomAdamParam &q, const int64_t i, const float grad, float p)
{
    float m = geom_ld(q, q.m, i), v = geom_ld(q, q.v, i);
    m               = __fmaf_rn(q.beta1, m, __fmul_rn(__fsub_rn(1.f, q.beta1), grad));
    v               = __fmaf_rn(q.beta2, v, __fmul_rn(__fmul_rn(__fsub_rn(1.f, q.beta2), grad), grad));
    const float den = __fadd_rn(__fdiv_rn(__fsqrt_rn(v), q.bc2_sqrt), q.eps);
    p               = __fsub_rn(p, __fdiv_rn(__fmul_rn(q.step_size, m), den));
    q.p[i] = p;
    geom_st(q, q.m, i, m, 0x51u);
    geom_st(q, q.v, i, v, 0xa3u);
}

// ---------------------------------------------------------------------------
// Projection backward (EWA, pinhole, one camera, no compensation) fused with
// the geometry Adam step. One thread per gaussian computes the gradients of
// its mean / quaternion / scale exactly as projection_ewa_3dgs_fused_bwd_kernel
// does (same helpers; with one camera that kernel's warp groups have size 1
// and its atomics add onto zero) and applies the Adam updates right away, so
// the gradients never go through memory and need no zero-fill. Culled
// gaussians get zero gradients, as in the unfused path.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void projection_geometry_adam_kernel(
    const int64_t N,
    const float *__restrict__ viewmat, // [4, 4]
    const float *__restrict__ K,       // [3, 3]
    const uint32_t image_width,
    const uint32_t image_height,
    const int32_t *__restrict__ radii,     // [N, 2]
    const float *__restrict__ conics,      // [N, 3]
    const float *__restrict__ v_means2d,   // [N, 2], rows sm apart
    const float *__restrict__ v_depths,    // [N] or nullptr (zero)
    const float *__restrict__ v_conics,    // [N, 3], rows sc apart
    const int64_t sm,
    const int64_t sc,
    // For all four: g is not read; g2 is an optional extra gradient w.r.t. the stored
    // parameter (mean, quaternion, log-scale, logit), added after the chain rule.
    const GeomAdamParam means,
    const GeomAdamParam quats,
    const GeomAdamParam scales,            // log-scales; exp recomputed (projection input)
    const GeomAdamParam opac,              // sigmoid recomputed
    const float *__restrict__ g_opac,      // [N] opacity gradient, rows so apart (nullptr: zero)
    const int64_t so,
    const bool g_opac_visible_only,        // g_opac is zero for culled gaussians (not read there)
    float *__restrict__ stat_grad2d,       // [N] DefaultStrategy running stats (nullptr: not fused)
    float *__restrict__ stat_count,        // [N]
    const float stat_sx,
    const float stat_sy
)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(i >= N)
    {
        return;
    }
    const vec3 mean  = vec3(means.p[i * 3], means.p[i * 3 + 1], means.p[i * 3 + 2]);
    const vec4 quat  = vec4(quats.p[i * 4], quats.p[i * 4 + 1], quats.p[i * 4 + 2], quats.p[i * 4 + 3]);
    // scales holds log-scales; the activation is recomputed (as in the forward).
    const float ls[3] = {scales.p[i * 3], scales.p[i * 3 + 1], scales.p[i * 3 + 2]};
    const vec3 scale  = vec3(act_exp(ls[0]), act_exp(ls[1]), act_exp(ls[2]));

    vec3 v_mean(0.f);
    vec4 v_quat(0.f);
    vec3 v_scale(0.f);
    const bool visible = radii[i * 2] > 0 && radii[i * 2 + 1] > 0;
    if(visible)
    {
        const mat2 covar2d_inv   = mat2(conics[i * 3], conics[i * 3 + 1], conics[i * 3 + 1], conics[i * 3 + 2]);
        const float *vc          = v_conics + i * sc;
        const mat2 v_covar2d_inv = mat2(vc[0], vc[1] * .5f, vc[1] * .5f, vc[2]);
        mat2 v_covar2d(0.f);
        inverse_vjp(covar2d_inv, v_covar2d_inv, v_covar2d);

        const mat3 R = mat3(
            viewmat[0], viewmat[4], viewmat[8], // 1st column
            viewmat[1], viewmat[5], viewmat[9], // 2nd column
            viewmat[2], viewmat[6], viewmat[10] // 3rd column
        );
        const vec3 t = vec3(viewmat[3], viewmat[7], viewmat[11]);
        mat3 covar;
        quat_scale_to_covar_preci(quat, scale, &covar, nullptr);
        vec3 mean_c;
        posW2C(R, t, mean, mean_c);
        mat3 covar_c;
        covarW2C(R, covar, covar_c);

        mat3 v_covar_c(0.f);
        vec3 v_mean_c(0.f);
        persp_proj_vjp(
            mean_c, covar_c, K[0], K[4], K[2], K[5], image_width, image_height, v_covar2d,
            vec2(v_means2d[i * sm], v_means2d[i * sm + 1]), v_mean_c, v_covar_c
        );
        if(stat_grad2d != nullptr)
        {
            // DefaultStrategy._update_state for one camera, with
            // correctly rounded operations; culled gaussians add zero.
            const float gx = __fmul_rn(v_means2d[i * sm], stat_sx), gy = __fmul_rn(v_means2d[i * sm + 1], stat_sy);
            const float g  = __fadd_rn(0.f, __fsqrt_rn(__fadd_rn(__fmul_rn(gx, gx), __fmul_rn(gy, gy))));
            stat_grad2d[i] = __fadd_rn(stat_grad2d[i], g);
            stat_count[i]  = __fadd_rn(stat_count[i], __fadd_rn(0.f, 1.f));
        }
        v_mean_c.z += v_depths != nullptr ? v_depths[i] : 0.f;

        mat3 v_covar(0.f);
        mat3 v_R(0.f);
        vec3 v_t(0.f);
        posW2C_VJP(R, t, mean, v_mean_c, v_R, v_t, v_mean);
        covarW2C_VJP(R, covar, v_covar_c, v_R, v_covar);
        const mat3 rotmat = quat_to_rotmat(quat);
        quat_scale_to_covar_vjp(quat, scale, rotmat, v_covar, v_quat, v_scale);
    }

    // Gradient + optional extra, backward of the activation, Adam: from the values read above.
#pragma unroll
    for(int k = 0; k < 3; ++k)
    {
        const int64_t e = i * 3 + k;
        const float g   = means.g2 != nullptr ? __fadd_rn(v_mean[k], means.g2[e]) : v_mean[k];
        geom_adam_apply(means, e, g, mean[k]);
    }
#pragma unroll
    for(int k = 0; k < 4; ++k)
    {
        const int64_t e = i * 4 + k;
        const float g   = quats.g2 != nullptr ? __fadd_rn(v_quat[k], quats.g2[e]) : v_quat[k];
        geom_adam_apply(quats, e, g, quat[k]);
    }
#pragma unroll
    for(int k = 0; k < 3; ++k)
    {
        const int64_t e = i * 3 + k;
        float g         = __fmul_rn(v_scale[k], scale[k]);
        g               = scales.g2 != nullptr ? __fadd_rn(g, scales.g2[e]) : g; // w.r.t. the log-scale
        geom_adam_apply(scales, e, g, ls[k]);
    }
    // The opacity: its gradient g_opac is strided, its activation a sigmoid.
    if(!opac.skip)
    {
        const float p0 = opac.p[i];
        float grad     = 0.f;
        if(g_opac != nullptr)
        {
            grad          = (visible || !g_opac_visible_only) ? g_opac[i * so] : 0.f;
            const float y = act_sigmoid(p0);
            grad          = __fmul_rn(__fmul_rn(grad, __fsub_rn(1.f, y)), y);
        }
        if(opac.g2 != nullptr)
        {
            grad = __fadd_rn(grad, opac.g2[i]); // w.r.t. the logit
        }
        geom_adam_apply(opac, i, grad, p0);
    }
}


// Forward counterpart of projection_geometry_adam: projection_ewa_3dgs_fused
// forward (pinhole, one camera, no compensation, radius_clip 0) that reads the
// raw log-scales / opacity logits and applies exp / sigmoid on load, so no
// activated copies are materialized. Writes sigmoid(logit) for every gaussian
// (the rasterizer's opacities). Same arithmetic as the upstream kernel.
__device__ __forceinline__ void projection_act_fwd_kernel(
    const int64_t N,
    const float *__restrict__ means,      // [N, 3]
    const float *__restrict__ quats,      // [N, 4]
    const float *__restrict__ log_scales, // [N, 3]
    const float *__restrict__ logits,     // [N]
    const float *__restrict__ viewmat,    // [4, 4]
    const float *__restrict__ K,          // [3, 3]
    const uint32_t image_width,
    const uint32_t image_height,
    const float eps2d,
    const float near_plane,
    const float far_plane,
    int32_t *__restrict__ radii,  // [N, 2]
    float *__restrict__ means2d,  // [N, 2]
    float *__restrict__ depths,   // [N]
    float *__restrict__ conics,   // [N, 3]
    float *__restrict__ opac_out, // [N]
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    int32_t *__restrict__ tiles_per_gauss // [N] AccuTile count (intersect_tile's first pass)
)
{
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(gid >= N)
    {
        return;
    }
    const float opacity = act_sigmoid(logits[gid]);
    opac_out[gid]       = opacity;
    tiles_per_gauss[gid] = 0; // overwritten below for visible gaussians

    mat3 R = mat3(
        viewmat[0], viewmat[4], viewmat[8], // 1st column
        viewmat[1], viewmat[5], viewmat[9], // 2nd column
        viewmat[2], viewmat[6], viewmat[10] // 3rd column
    );
    vec3 t = vec3(viewmat[3], viewmat[7], viewmat[11]);
    vec3 mean_c;
    posW2C(R, t, glm::make_vec3(means + gid * 3), mean_c);
    if(mean_c.z < near_plane || mean_c.z > far_plane)
    {
        radii[gid * 2]     = 0;
        radii[gid * 2 + 1] = 0;
        return;
    }
    const float *ls  = log_scales + gid * 3;
    const vec3 scale = vec3(act_exp(ls[0]), act_exp(ls[1]), act_exp(ls[2]));
    mat3 covar;
    quat_scale_to_covar_preci(glm::make_vec4(quats + gid * 4), scale, &covar, nullptr);
    mat3 covar_c;
    covarW2C(R, covar, covar_c);
    mat2 covar2d;
    vec2 mean2d;
    persp_proj(mean_c, covar_c, K[0], K[4], K[2], K[5], image_width, image_height, covar2d, mean2d);

    float compensation;
    float det = add_blur(eps2d, covar2d, compensation);
    if(det <= 0.f)
    {
        radii[gid * 2]     = 0;
        radii[gid * 2 + 1] = 0;
        return;
    }
    mat2 covar2d_inv = glm::inverse(covar2d);

    if(opacity < ALPHA_THRESHOLD)
    {
        radii[gid * 2]     = 0;
        radii[gid * 2 + 1] = 0;
        return;
    }
    const float extend = min(GAUSSIAN_EXTEND, sqrt(2.0f * __logf(opacity / ALPHA_THRESHOLD)));
    float radius_x     = ceilf(extend * sqrtf(covar2d[0][0]));
    float radius_y     = ceilf(extend * sqrtf(covar2d[1][1]));
    if(radius_x <= 0.f && radius_y <= 0.f)
    {
        radii[gid * 2]     = 0;
        radii[gid * 2 + 1] = 0;
        return;
    }
    if(mean2d.x + radius_x <= 0 || mean2d.x - radius_x >= image_width || mean2d.y + radius_y <= 0
       || mean2d.y - radius_y >= image_height)
    {
        radii[gid * 2]     = 0;
        radii[gid * 2 + 1] = 0;
        return;
    }
    radii[gid * 2]       = (int32_t)radius_x;
    radii[gid * 2 + 1]   = (int32_t)radius_y;
    means2d[gid * 2]     = mean2d.x;
    means2d[gid * 2 + 1] = mean2d.y;
    depths[gid]          = mean_c.z;
    conics[gid * 3]      = covar2d_inv[0][0];
    conics[gid * 3 + 1]  = covar2d_inv[0][1];
    conics[gid * 3 + 2]  = covar2d_inv[1][1];

    // Tile count exactly as intersect_tile_kernel's first pass (dense, one
    // image, AccuTile path) computes it from the values just written.
    if((int32_t)radius_x <= 0 || (int32_t)radius_y <= 0)
    {
        return;
    }
    const float A = covar2d_inv[0][0], B = covar2d_inv[0][1], C = covar2d_inv[1][1];
    const float2 m2d       = {mean2d.x, mean2d.y};
    const AccuTileSetup su = accutile_setup(A, B, C, opacity, m2d, tile_size, tile_width, tile_height);
    if(su.empty)
    {
        return;
    }
    int64_t unused = 0;
    tiles_per_gauss[gid] = static_cast<int32_t>(accutile_process_tiles(
        A, B, C, su.disc, su.t, m2d, su.bbox_min, su.bbox_max, su.bbox_argmin, su.bbox_argmax, su.rect_min,
        su.rect_max, tile_size, tile_width, tile_width * tile_height, su.isY, 0, 0,
        static_cast<int64_t>(tile_width) * tile_height, 0, 0, 0, 0, nullptr, nullptr, &unused
    ));
}
} // namespace gsplat

// ---------------------------------------------------------------------------
// extern "C" entry points (camelSplat). GeomAdamParam is flattened, per
// parameter, in the order of the struct (12 values).
// bool -> int32, uint32 sr_key -> int32 (bit pattern).
// ---------------------------------------------------------------------------
extern "C" __global__ void cs_projection_geometry_adam(
    const long long N,
    const float *__restrict__ viewmat,   // [4, 4]
    const float *__restrict__ K,         // [3, 3]
    const int image_width,
    const int image_height,
    const int *__restrict__ radii,       // [N, 2] int32
    const float *__restrict__ conics,    // [N, 3]
    const float *__restrict__ v_means2d, // [N, 2], rows sm floats apart
    const float *__restrict__ v_depths,  // [N] or nullptr
    const float *__restrict__ v_conics,  // [N, 3], rows sc floats apart
    const long long sm,
    const long long sc,
    float *__restrict__ means_p, void *means_m, void *means_v, const int means_bf16, const int means_sr_key, const float *means_g2, const float means_beta1, const float means_beta2, const float means_eps, const float means_step_size, const float means_bc2_sqrt, const int means_skip,
    float *__restrict__ quats_p, void *quats_m, void *quats_v, const int quats_bf16, const int quats_sr_key, const float *quats_g2, const float quats_beta1, const float quats_beta2, const float quats_eps, const float quats_step_size, const float quats_bc2_sqrt, const int quats_skip,
    float *__restrict__ scales_p, void *scales_m, void *scales_v, const int scales_bf16, const int scales_sr_key, const float *scales_g2, const float scales_beta1, const float scales_beta2, const float scales_eps, const float scales_step_size, const float scales_bc2_sqrt, const int scales_skip,
    float *__restrict__ opac_p, void *opac_m, void *opac_v, const int opac_bf16, const int opac_sr_key, const float *opac_g2, const float opac_beta1, const float opac_beta2, const float opac_eps, const float opac_step_size, const float opac_bc2_sqrt, const int opac_skip,
    const float *__restrict__ g_opac, // [N] rows so floats apart, or nullptr
    const long long so,
    const int g_opac_visible_only,
    float *__restrict__ stat_grad2d, // [N] or nullptr
    float *__restrict__ stat_count,  // [N] or nullptr
    const float stat_sx,
    const float stat_sy
)
{
    gsplat::GeomAdamParam means{means_p, means_m, means_v, means_bf16 != 0, static_cast<uint32_t>(means_sr_key), means_g2, means_beta1, means_beta2, means_eps, means_step_size, means_bc2_sqrt, means_skip != 0};
    gsplat::GeomAdamParam quats{quats_p, quats_m, quats_v, quats_bf16 != 0, static_cast<uint32_t>(quats_sr_key), quats_g2, quats_beta1, quats_beta2, quats_eps, quats_step_size, quats_bc2_sqrt, quats_skip != 0};
    gsplat::GeomAdamParam scales{scales_p, scales_m, scales_v, scales_bf16 != 0, static_cast<uint32_t>(scales_sr_key), scales_g2, scales_beta1, scales_beta2, scales_eps, scales_step_size, scales_bc2_sqrt, scales_skip != 0};
    gsplat::GeomAdamParam opac{opac_p, opac_m, opac_v, opac_bf16 != 0, static_cast<uint32_t>(opac_sr_key), opac_g2, opac_beta1, opac_beta2, opac_eps, opac_step_size, opac_bc2_sqrt, opac_skip != 0};
    gsplat::projection_geometry_adam_kernel(
        N, viewmat, K, image_width, image_height, radii, conics, v_means2d, v_depths, v_conics, sm, sc, means, quats,
        scales, opac, g_opac, so, g_opac_visible_only != 0, stat_grad2d, stat_count, stat_sx, stat_sy
    );
}

extern "C" __global__ void cs_projection_act_fwd(
    const long long N,
    const float *__restrict__ means,      // [N, 3]
    const float *__restrict__ quats,      // [N, 4]
    const float *__restrict__ log_scales, // [N, 3]
    const float *__restrict__ logits,     // [N]
    const float *__restrict__ viewmat,    // [4, 4]
    const float *__restrict__ K,          // [3, 3]
    const int image_width,
    const int image_height,
    const float eps2d,
    const float near_plane,
    const float far_plane,
    int *__restrict__ radii,     // [N, 2] int32
    float *__restrict__ means2d, // [N, 2]
    float *__restrict__ depths,  // [N]
    float *__restrict__ conics,  // [N, 3]
    float *__restrict__ opac_out, // [N]
    const int tile_size,
    const int tile_width,
    const int tile_height,
    int *__restrict__ tiles_per_gauss // [N]
)
{
    gsplat::projection_act_fwd_kernel(
        N, means, quats, log_scales, logits, viewmat, K, image_width, image_height, eps2d, near_plane, far_plane,
        radii, means2d, depths, conics, opac_out, tile_size, tile_width, tile_height, tiles_per_gauss
    );
}
