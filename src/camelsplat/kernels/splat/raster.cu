/*
 * SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Adapted for camelSplat from fastforks/gsplat@cuda-kernels (gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchFwd.cu): see also RasterizeToPixels3DGSSerialBatchBwd.cu in the same folder; host launchers removed, extern "C" entry points added.
// Added since: the forward pass skips the 8 x 4 patches that a gaussian misses (footprint.cuh); fixed-point sums that
// do not depend on the order (DET); a backward with one value per pixel as state and any number of channels, whose
// gradients are the rows of one array.

#pragma once

#include <cooperative_groups.h>

#include "common.h"
#include "footprint.cuh"
#include "raster_device.cuh"
#include "utils.cuh"

#ifndef BWD_PPT
#    define BWD_PPT 2
#endif

namespace gsplat
{
namespace cg = cooperative_groups;

template<uint32_t CDIM, uint32_t TILE_SIZE, uint32_t CTA_SIZE>
__device__ __forceinline__ void rasterize_to_pixels_3dgs_fwd_kernel(
    const uint32_t N,
    const int64_t n_isects,
    const bool packed,
    const vec2 *__restrict__ means2d,      // [I, N, 2] or [nnz, 2]
    const vec3 *__restrict__ conics,       // [I, N, 3] or [nnz, 3]
    const float *__restrict__ colors,      // [I, N, CDIM] or [nnz, CDIM]
    const float *__restrict__ opacities,   // [I, N] or [nnz]
    const float *__restrict__ backgrounds, // [I, CDIM]
    const bool *__restrict__ masks,        // [I, tile_height, tile_width]
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t I,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const uint32_t block_offset,
    const int64_t *__restrict__ isect_offsets, // [I, tile_height, tile_width]
    const int32_t *__restrict__ flatten_ids,   // [n_isects]
    float *__restrict__ render_colors,         // [I, image_height, image_width, CDIM]
    float *__restrict__ render_alphas,         // [I, image_height, image_width, 1]
    int32_t *__restrict__ last_ids             // [I, image_height, image_width]
)
{
    constexpr uint32_t BATCH_SIZE = CTA_SIZE;
    constexpr uint32_t PIXELS_PER_THREAD
        = TILE_SIZE * TILE_SIZE / CTA_SIZE; // (TILE, CTA) = (16,64)->4, (8,32)->2, (4,16)->1
    constexpr uint32_t ROW_STRIDE = CTA_SIZE / TILE_SIZE;
    constexpr uint32_t TILE_MASK  = TILE_SIZE - 1;
    constexpr uint32_t TILE_SHIFT = __builtin_ctz(TILE_SIZE);
    constexpr uint32_t ALL_DONE   = (1u << PIXELS_PER_THREAD) - 1u;
    static_assert(
        (TILE_SIZE & (TILE_SIZE - 1)) == 0, "TILE_SIZE must be a power of 2 (TILE_MASK/TILE_SHIFT rely on this)"
    );
    static_assert(PIXELS_PER_THREAD > 0, "PIXELS_PER_THREAD == 0 - CTA_SIZE must not exceed TILE_SIZE * TILE_SIZE");

    const uint32_t linear_block_index = blockIdx.x + block_offset;
    const uint32_t tiles_per_image    = tile_width * tile_height;
    const int32_t image_id            = linear_block_index / tiles_per_image;
    const uint32_t tile_linear        = linear_block_index % tiles_per_image;
    const uint32_t grid_width         = tile_width;
    const uint32_t grid_height        = tile_height;

    const uint32_t tile_x = tile_linear % grid_width;
    const uint32_t tile_y = tile_linear / grid_width;
    const int32_t tile_id = tile_y * grid_width + tile_x;

    const uint32_t tid      = threadIdx.x;
    // camelSplat: for 16 x 16 tiles with 64 threads, pixel p of warp w lies in the 8 x 4 patch 2 * p + w, so that a
    // warp can skip the patches a gaussian misses (footprint.cuh); otherwise rows of the tile, as upstream.
    constexpr bool PATCHES  = TILE_SIZE == 16 && CTA_SIZE == 64;
    const uint32_t warp_id  = tid / 32, lane = tid % 32;
    const uint32_t thread_x = PATCHES ? warp_id * 8 + lane % 8 : tid & TILE_MASK; // X & 0xF(15) == X % 16
    const uint32_t thread_y = PATCHES ? lane / 8 : tid >> TILE_SHIFT;             // X >> 4 == X / 16

    isect_offsets += image_id * grid_height * grid_width;
    render_colors += image_id * image_height * image_width * CDIM;
    render_alphas += image_id * image_height * image_width;
    last_ids      += image_id * image_height * image_width;
    if(backgrounds != nullptr)
    {
        backgrounds += image_id * CDIM;
    }
    if(masks != nullptr)
    {
        masks += image_id * grid_height * grid_width;
    }

    // X can be computed easily. Y needs to process 4 different pixel positions.
    // Also adjust pixel coordinates from top left corner to center.
    const uint32_t out_x = tile_x * TILE_SIZE + thread_x;
    const float px       = (float)out_x + 0.5f;

    uint32_t out_y[PIXELS_PER_THREAD];
    float py[PIXELS_PER_THREAD];
    int32_t pix_id[PIXELS_PER_THREAD];
#    pragma unroll
    for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
    {
        out_y[p]  = tile_y * TILE_SIZE + thread_y + p * ROW_STRIDE;
        py[p]     = (float)out_y[p] + 0.5f;
        pix_id[p] = (int32_t)(out_y[p] * image_width + out_x);
    }

    // Evaluate other early exist criteria. We can't directly OOB return
    // because __syncthreads_count evaluates predicates for all threads
    // in the block and will block until all threads have evaluated the
    // predicate.
    uint32_t done_mask = (out_x >= image_width) ? ALL_DONE : 0;
#    pragma unroll
    for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
    {
        if(out_y[p] >= image_height)
        {
            done_mask |= (1u << p);
        }
    }

    // when this tile is masked off (masks[tile_id] == False), write the
    // background color and zero every other per-pixel output, then return —
    // so no output buffer is left uninitialized. Check each pixel
    // individually: a single thread can straddle the image boundary when the
    // tile is partially clipped, so some of its pixels may be in-bounds while
    // others are OOB.
    if(masks != nullptr && !masks[tile_id])
    {
#    pragma unroll
        for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
        {
            if(done_mask & (1u << p))
            {
                continue; // this pixel is OOB, skip
            }
#    pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                render_colors[pix_id[p] * CDIM + k] = backgrounds == nullptr ? 0.0f : backgrounds[k];
            }
            render_alphas[pix_id[p]] = 0.0f;
            last_ids[pix_id[p]]      = 0;
        }
        return;
    }

    // have all threads in tile process the same gaussians in batches
    // first collect gaussians between range.x and range.y in batches
    // which gaussians to look through in this tile
    const int64_t range_start = isect_offsets[tile_id];
    const int64_t range_end   = (image_id == (int32_t)I - 1) && (tile_id == (int32_t)(grid_width * grid_height) - 1)
                                  ? n_isects
                                  : isect_offsets[tile_id + 1];
    const int64_t num_batches = (range_end - range_start + BATCH_SIZE - 1) / BATCH_SIZE;

    extern __shared__ int s[];
    int32_t *id_batch      = (int32_t *)s;                                            // [BATCH_SIZE]
    vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[BATCH_SIZE]);         // [BATCH_SIZE]
    vec3 *conic_batch      = reinterpret_cast<vec3 *>(&xy_opacity_batch[BATCH_SIZE]); // [BATCH_SIZE]
    uint32_t *patch_batch  = reinterpret_cast<uint32_t *>(&conic_batch[BATCH_SIZE]);  // [BATCH_SIZE] if PATCHES

    // current visibility left to render
    // transmittance is gonna be used in the backward pass which requires a high
    // numerical precision so we use double for it. However double make bwd 1.5x
    // slower so we stick with float for now.
    float T[PIXELS_PER_THREAD];
#    pragma unroll
    for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
    {
        T[p] = 1.0f;
    }
    // Tile-relative offset of the most recent intersection to contribute.
    int32_t last_intersection_offset[PIXELS_PER_THREAD] = {0};
    // result of the rendering for each pixel
    float pix_out[PIXELS_PER_THREAD][CDIM]              = {0.f};

    // unroll 1: keep the outer batch loop rolled, unrolling it would inflate
    // register pressure (and icache pressure for long loops) without helping
    // throughput here. The inner per-pixel and per-CDIM loops below are also
    // unrolled.
#    pragma unroll 1
    for(int64_t b = 0; b < num_batches; ++b)
    {
        // each thread fetch 1 gaussian from front to back
        const int64_t batch_offset = BATCH_SIZE * b;
        const int64_t batch_start  = range_start + batch_offset;
        const int64_t idx          = batch_start + tid; // index of gaussian to load
        if(idx < range_end)
        {
            const int32_t g       = flatten_ids[idx]; // flatten index in [I * N] or [nnz]
            id_batch[tid]         = g;
            const vec2 xy         = means2d[g];
            const float opac      = opacities[g];
            xy_opacity_batch[tid] = {xy.x, xy.y, opac};
            const vec3 cn         = conics[g];
            conic_batch[tid]      = cn;
            if constexpr(PATCHES)
            {
                patch_batch[tid] = cs_gaussian_patches(
                    xy.x, xy.y, cn.x, cn.y, cn.z, opac, ALPHA_THRESHOLD, tile_x * TILE_SIZE, tile_y * TILE_SIZE
                );
            }
        }

        // wait for other threads to collect the gaussians in batch. A CTA
        // with <= 32 threads is a single warp, so a warp-level sync suffices.
        if constexpr(CTA_SIZE <= 32)
        {
            __syncwarp();
        }
        else
        {
            __syncthreads();
        }

        // process gaussians in the current batch
        const int64_t remaining   = range_end - batch_start;
        const uint32_t batch_size = static_cast<uint32_t>(remaining < BATCH_SIZE ? remaining : BATCH_SIZE);
        for(uint32_t t = 0; (t < batch_size) && (done_mask != ALL_DONE); ++t)
        {
            const uint32_t patches = PATCHES ? patch_batch[t] >> warp_id : 0u; // bit 2 * p: this warp's patch p
            if(PATCHES && !(patches & 0x55u))
            {
                continue;
            }
            const vec3 conic   = conic_batch[t];
            const vec3 xy_opac = xy_opacity_batch[t];
            const float opac   = xy_opac.z;
            const float dx     = xy_opac.x - px;

#    pragma unroll
            for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
            {
                if((PATCHES && !(patches >> (2 * p) & 1u)) || (done_mask & (1u << p)))
                {
                    continue;
                }

                const float dy          = xy_opac.y - py[p];
                const GaussianWeight gw = eval_gaussian_weight(conic, dx, dy, opac);
                if(!gw.valid)
                {
                    continue;
                }
                const float alpha = gw.alpha;

                const float next_T = T[p] * (1.0f - alpha);
                if(next_T <= TRANSMITTANCE_THRESHOLD)
                { // this pixel is done: exclusive
                    done_mask |= (1u << p);
                    continue;
                }

                const int32_t g    = id_batch[t];
                const float vis    = alpha * T[p];
                const float *c_ptr = colors + g * CDIM;
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    pix_out[p][k] += c_ptr[k] * vis;
                }
                last_intersection_offset[p] = static_cast<int32_t>(batch_offset + t);
                T[p]                        = next_T;
            }
        }

        // resync all threads before beginning next batch
        // end early if entire tile is done
        if(__syncthreads_count(done_mask == ALL_DONE) >= BATCH_SIZE)
        {
            break;
        }
    }

    if(out_x < image_width)
    {
#    pragma unroll
        for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
        {
            if(out_y[p] < image_height)
            {
                // Here T is the transmittance AFTER the last gaussian in this pixel.
                // We (should) store double precision as T would be used in backward
                // pass and it can be very small and causing large diff in gradients
                // with float32. However, double precision makes the backward pass 1.5x
                // slower so we stick with float for now.
                render_alphas[pix_id[p]] = 1.0f - T[p];
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    render_colors[pix_id[p] * CDIM + k]
                        = backgrounds == nullptr ? pix_out[p][k] : (pix_out[p][k] + T[p] * backgrounds[k]);
                }
                last_ids[pix_id[p]] = last_intersection_offset[p];
            }
        }
    }
}

// (camelSplat: skipping by 8 x 4 patches, as the forward pass does, made this kernel 13 to 30 % slower: its warps cover
// 8 x 8 pixels, of which a gaussian in the tile's list reaches too many.)
// Backward with PPT pixels per thread for 16x16 tiles (128 threads for PPT=2).
// Each warp covers an 8x8 pixel patch (lane -> 8x4 sub-patch, pixel p adds
// 4 * p rows). A thread first sums its pixels' contributions to a gaussian's
// gradient in registers, so the warp reduction, the global atomics and the
// per-gaussian loop overhead are amortized over 64 pixels instead of 32.
// 8 blocks/SM (<= 64 registers) was marginally faster than unconstrained; with 8 channels it is faster than 4 blocks.
// out: one row per gaussian, so that its values share one or two 32-byte sectors, of which the warp's atomics then
// touch about half as many as with an array each: channels CDIM, conic xx/xy/yy, mean2d x/y, [absgrad x/y], opacity.
// ABS: also accumulate |d means2d| (absgrad); without it the reduce-scatter
// covers CDIM + 6 values instead of CDIM + 8.
// DET: deterministic accumulation. The rows are then int64: every warp sum is rounded to a multiple of
// 1 / det_scale and added as an integer, so the result does not depend on the
// order in which the warps of different tiles arrive. The host divides by
// det_scale. Sums beyond 2^63 / det_scale wrap.
// (camelSplat: less work than the kernel this was adapted from, for the same gradients.) (1) It starts at the last
// gaussian that any pixel of the tile needs, not at the end of the tile's list: what lies behind opaque pixels is not
// loaded. (2) One value per pixel is handed from gaussian to gaussian next to T, not the CDIM colours behind it. With
// g = dL/dC and a = dL/dA of a pixel, r the colour behind gaussian i including the background b and T_n the final
// transmittance, dL/dalpha_i = T_i (c_i . g) - (r . g - T_n a) / (1 - alpha_i): r enters only through
// s = r . g - T_n a. Back to front, s starts at T_n (b . g - a) and grows by alpha_i T_i (c_i . g). (The scalar is an
// idea of SprintGS, arXiv 2611.33796, section 4.3, for a pass that hands pixels from thread to thread; derived here for
// ours.) (3) Without ABS the gradient of mean2d is conic * (sum of v_sigma d), taken once per thread.
template<uint32_t CDIM, uint32_t PPT, bool ABS, bool DET>
__device__ __forceinline__ void rasterize_to_pixels_3dgs_bwd_ppt_kernel(
    const uint32_t I,
    const int64_t n_isects,
    const vec2 *__restrict__ means2d,
    const vec3 *__restrict__ conics,
    const float *__restrict__ colors,
    const float *__restrict__ opacities,
    const float *__restrict__ backgrounds,
    const bool *__restrict__ masks,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const int64_t *__restrict__ tile_offsets,
    const int32_t *__restrict__ flatten_ids,
    const float *__restrict__ render_alphas,
    const int32_t *__restrict__ last_ids,
    const float *__restrict__ v_render_colors,
    const float *__restrict__ v_render_alphas,
    void *__restrict__ out, // [N, CDIM + 6], or + 8 with ABS: float, or int64 with DET
    const double det_scale
)
{
    static_assert(CDIM + 8 <= 16, "reduce-scatter path needs CDIM + 8 <= 16");
    constexpr uint32_t TILE = 16, BLOCK = TILE * TILE / PPT;
    static_assert(PPT == 2 || PPT == 4, "patch mapping supports PPT 2 (8x8 per warp) or 4 (8x16 per warp)");
    auto block                 = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    const uint32_t linear_block_index = blockIdx.x;
    const uint32_t image_id = linear_block_index / (tile_width * tile_height);
    const uint32_t tile_id  = linear_block_index % (tile_width * tile_height);
    const uint32_t tile_y   = tile_id / tile_width, tile_x = tile_id % tile_width;

    tile_offsets    += image_id * tile_height * tile_width;
    render_alphas   += image_id * image_height * image_width;
    last_ids        += image_id * image_height * image_width;
    v_render_colors += image_id * image_height * image_width * CDIM;
    v_render_alphas += image_id * image_height * image_width;
    if(backgrounds != nullptr)
    {
        backgrounds += image_id * CDIM;
    }
    if(masks != nullptr)
    {
        masks += image_id * tile_height * tile_width;
        if(!masks[tile_id])
        {
            return;
        }
    }

    const uint32_t tr   = block.thread_rank();
    const uint32_t lane = tr % 32, w = tr / 32; // warps tile the 16x16 tile in 8 x (4 * PPT) patches
    const uint32_t lx   = (w % 2) * 8 + lane % 8;
    const uint32_t ly0  = (w / 2) * (4 * PPT) + lane / 8; // pixel p at row ly0 + 4 * p

    float px[PPT], py[PPT], T_final[PPT], T[PPT], v_render_c[PPT][CDIM], v_render_a[PPT];
    float behind[PPT]; // s
    int32_t bin_final[PPT];
    bool inside[PPT];
    int32_t warp_bin_final = 0;
#    pragma unroll
    for(uint32_t p = 0; p < PPT; ++p)
    {
        const uint32_t i = tile_y * TILE + ly0 + 4 * p;
        const uint32_t j = tile_x * TILE + lx;
        px[p]            = (float)j + 0.5f;
        py[p]            = (float)i + 0.5f;
        inside[p]        = (i < image_height && j < image_width);
        const int32_t pix_id = min(i * image_width + j, image_width * image_height - 1);
        T_final[p]       = 1.0f - render_alphas[pix_id];
        T[p]             = T_final[p];
        bin_final[p]     = inside[p] ? last_ids[pix_id] : 0;
#    pragma unroll
        for(uint32_t k = 0; k < CDIM; ++k)
        {
            v_render_c[p][k] = v_render_colors[pix_id * CDIM + k];
        }
        v_render_a[p] = v_render_alphas[pix_id];
        warp_bin_final = max(warp_bin_final, bin_final[p]);
    }
    warp_bin_final = cg::reduce(warp, warp_bin_final, cg::greater<int>());

    const int64_t range_start = tile_offsets[tile_id];
    const int64_t range_end
        = (image_id == I - 1) && (tile_id == tile_width * tile_height - 1) ? n_isects : tile_offsets[tile_id + 1];
    __shared__ int32_t warp_final[BLOCK / 32];
    if(lane == 0)
    {
        warp_final[w] = warp_bin_final;
    }
    block.sync();
    int32_t tile_final = 0;
    for(uint32_t i = 0; i < BLOCK / 32; ++i)
    {
        tile_final = max(tile_final, warp_final[i]);
    }
    const int64_t num_intersections = min(range_end - range_start, static_cast<int64_t>(tile_final) + 1);
    const int64_t num_batches       = (num_intersections + BLOCK - 1) / BLOCK;

    __shared__ int32_t id_batch[BLOCK];
    // Per-gaussian data packed for wide shared-memory loads:
    // pk0 = (x, y, opacity, conic.x), pk1 = (conic.y, conic.z, rgb0, rgb1).
    __shared__ float4 pk0_batch[BLOCK];
    __shared__ float4 pk1_batch[BLOCK];
    __shared__ float rgbs_batch[BLOCK * CDIM];

    constexpr int NV = CDIM + (ABS ? 8 : 6);
    // value index this lane pair holds after the reduce-scatter (-1: none)
    const int rs_c = reduce_scatter_index<NV>(lane);

#    pragma unroll
    for(uint32_t p = 0; p < PPT; ++p)
    {
        float accum = 0.f;
        if(backgrounds != nullptr)
        {
#    pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                accum += backgrounds[k] * v_render_c[p][k];
            }
        }
        behind[p] = T_final[p] * (accum - v_render_a[p]);
    }

    for(int64_t b = 0; b < num_batches; ++b)
    {
        block.sync();
        const int64_t batch_end_offset = num_intersections - 1 - BLOCK * b;
        const int64_t remaining        = batch_end_offset + 1;
        const uint32_t batch_size      = static_cast<uint32_t>(remaining < BLOCK ? remaining : BLOCK);
        const int64_t idx              = range_start + batch_end_offset - tr;
        if(idx >= range_start)
        {
            const int32_t g = flatten_ids[idx];
            id_batch[tr]    = g;
            const vec2 xy   = means2d[g];
            const vec3 cn   = conics[g];
#    pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                rgbs_batch[tr * CDIM + k] = colors[g * CDIM + k];
            }
            pk0_batch[tr] = make_float4(xy.x, xy.y, opacities[g], cn.x);
            pk1_batch[tr] = make_float4(cn.y, cn.z, colors[g * CDIM], CDIM > 1 ? colors[g * CDIM + 1] : 0.f);
        }
        block.sync();
        const int64_t first_t64 = batch_end_offset > warp_bin_final ? batch_end_offset - warp_bin_final : 0;
        const uint32_t first_t  = first_t64 < batch_size ? static_cast<uint32_t>(first_t64) : batch_size;
        for(uint32_t t = first_t; t < batch_size; ++t)
        {
            const float4 a0    = pk0_batch[t];
            const float4 a1    = pk1_batch[t];
            const vec3 conic   = {a0.w, a1.x, a1.y};
            const vec3 xy_opac = {a0.x, a0.y, a0.z};
            const float opac   = xy_opac.z;
            float rgb_t[CDIM];
#    pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                rgb_t[k] = k == 0 ? a1.z : (k == 1 ? a1.w : rgbs_batch[t * CDIM + k]);
            }
            bool valid[PPT];
            float alpha[PPT], vis[PPT];
            vec2 delta[PPT];
            bool any_valid = false;
#    pragma unroll
            for(uint32_t p = 0; p < PPT; ++p)
            {
                valid[p] = inside[p] && !(batch_end_offset - t > bin_final[p]);
                if(valid[p])
                {
                    delta[p]                = {xy_opac.x - px[p], xy_opac.y - py[p]};
                    const GaussianWeight gw = eval_gaussian_weight(conic, delta[p].x, delta[p].y, opac);
                    vis[p]                  = gw.vis;
                    alpha[p]                = gw.alpha;
                    valid[p]                = gw.valid;
                }
                any_valid |= valid[p];
            }
            if(!warp.any(any_valid))
            {
                continue;
            }
            float vals[16];
#    pragma unroll
            for(uint32_t k = 0; k < 16; ++k)
            {
                vals[k] = 0.f;
            }
#    pragma unroll
            for(uint32_t p = 0; p < PPT; ++p)
            {
                if(!valid[p])
                {
                    continue;
                }
                const float ra  = 1.0f / fmaxf(MIN_ONE_MINUS_ALPHA, 1.0f - alpha[p]);
                T[p]           *= ra;
                const float fac = alpha[p] * T[p];
                float along     = 0.f; // c . g
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    vals[k] += fac * v_render_c[p][k];
                    along   += rgb_t[k] * v_render_c[p][k];
                }
                const float v_alpha = along * T[p] - behind[p] * ra;
                behind[p]          += fac * along;
                if(opac * vis[p] <= MAX_ALPHA)
                {
                    const float v_sigma = -opac * vis[p] * v_alpha;
                    const float dx = delta[p].x, dy = delta[p].y;
                    if constexpr(!ABS)
                    {
                        const float mx = v_sigma * dx, my = v_sigma * dy;
                        vals[CDIM + 0] += mx * dx; // halved below
                        vals[CDIM + 1] += mx * dy;
                        vals[CDIM + 2] += my * dy;
                        vals[CDIM + 3] += mx; // times the conic below
                        vals[CDIM + 4] += my;
                    }
                    else
                    {
                        vals[CDIM + 0] += 0.5f * v_sigma * dx * dx;
                        vals[CDIM + 1] += v_sigma * dx * dy;
                        vals[CDIM + 2] += 0.5f * v_sigma * dy * dy;
                        const float gx = v_sigma * (conic.x * dx + conic.y * dy);
                        const float gy = v_sigma * (conic.y * dx + conic.z * dy);
                        vals[CDIM + 3] += gx;
                        vals[CDIM + 4] += gy;
                        vals[CDIM + 5] += fabsf(gx);
                        vals[CDIM + 6] += fabsf(gy);
                    }
                    vals[NV - 1] += vis[p] * v_alpha;
                }
            }
            if constexpr(!ABS)
            {
                const float mx = vals[CDIM + 3], my = vals[CDIM + 4];
                vals[CDIM + 0] *= 0.5f;
                vals[CDIM + 2] *= 0.5f;
                vals[CDIM + 3]  = conic.x * mx + conic.y * my;
                vals[CDIM + 4]  = conic.y * mx + conic.z * my;
            }
            const float sum = warpReduceScatterN<NV>(vals, lane);
            if((lane & 1) == 0 && rs_c >= 0)
            {
                const int64_t at = static_cast<int64_t>(id_batch[t]) * NV + rs_c;
                if constexpr(DET)
                {
                    // two's complement: unsigned adds give the signed sum
                    atomicAdd(
                        static_cast<unsigned long long *>(out) + at,
                        static_cast<unsigned long long>(__double2ll_rn(static_cast<double>(sum) * det_scale))
                    );
                }
                else
                {
                    atomicAdd_system(static_cast<float *>(out) + at, sum);
                }
            }
        }
    }
}

// The types of the entry points to those of the template (camelSplat).
template<uint32_t C, bool ABS, bool DET>
__device__ __forceinline__ void raster_bwd(
    const int64_t n_isects,
    const float *__restrict__ means2d,
    const float *__restrict__ conics,
    const float *__restrict__ channels,
    const float *__restrict__ opacities,
    const float *__restrict__ backgrounds,
    const unsigned char *__restrict__ masks,
    const int image_width,
    const int image_height,
    const int tile_width,
    const int tile_height,
    const long long *__restrict__ tile_offsets,
    const int *__restrict__ flatten_ids,
    const float *__restrict__ render_alphas,
    const int *__restrict__ last_ids,
    const float *__restrict__ v_render,
    const float *__restrict__ v_render_alphas,
    void *__restrict__ out,
    const double det_scale = 0.
)
{
    rasterize_to_pixels_3dgs_bwd_ppt_kernel<C, BWD_PPT, ABS, DET>(
        1, n_isects, reinterpret_cast<const vec2 *>(means2d), reinterpret_cast<const vec3 *>(conics), channels,
        opacities, backgrounds, reinterpret_cast<const bool *>(masks), image_width, image_height, tile_width,
        tile_height, (const int64_t *)tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas,
        out, det_scale
    );
}

} // namespace gsplat

// ---------------------------------------------------------------------------
// extern "C" entry points (camelSplat). I = 1 image, dense, float32, CDIM = 3 (raster_wide.cu: 4 and 8), TILE = 16.
// Launch: forward 64 threads and 64 * 32 bytes of dynamic shared memory, backward 256 / BWD_PPT threads; one block
// per tile. `_det`: int64 fixed-point sums (value * det_scale).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(64) cs_raster_fwd_c3_t16(
    const int N,
    const long long n_isects,
    const float *__restrict__ means2d,    // [N, 2]
    const float *__restrict__ conics,     // [N, 3]
    const float *__restrict__ colors,     // [N, 3]
    const float *__restrict__ opacities,  // [N]
    const float *__restrict__ backgrounds, // [3] or nullptr
    const unsigned char *__restrict__ masks, // [tile_height, tile_width] or nullptr
    const int image_width,
    const int image_height,
    const int tile_width,
    const int tile_height,
    const long long *__restrict__ isect_offsets, // [tile_height * tile_width]
    const int *__restrict__ flatten_ids,         // [n_isects]
    float *__restrict__ render_colors, // [H, W, 3]
    float *__restrict__ render_alphas, // [H, W, 1]
    int *__restrict__ last_ids         // [H, W]
)
{
    gsplat::rasterize_to_pixels_3dgs_fwd_kernel<3, 16, 64>(
        N, n_isects, false, reinterpret_cast<const gsplat::vec2 *>(means2d),
        reinterpret_cast<const gsplat::vec3 *>(conics), colors, opacities, backgrounds,
        reinterpret_cast<const bool *>(masks), image_width, image_height, 1, tile_width, tile_height, 0, (const int64_t *)isect_offsets,
        flatten_ids, render_colors, render_alphas, last_ids
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c3_abs0(
    const long long n_isects,
    const float *__restrict__ means2d,
    const float *__restrict__ conics,
    const float *__restrict__ channels,
    const float *__restrict__ opacities,
    const float *__restrict__ backgrounds,
    const unsigned char *__restrict__ masks,
    const int image_width,
    const int image_height,
    const int tile_width,
    const int tile_height,
    const long long *__restrict__ tile_offsets,
    const int *__restrict__ flatten_ids,
    const float *__restrict__ render_alphas,
    const int *__restrict__ last_ids,
    const float *__restrict__ v_render,        // [H, W, 3]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    float *__restrict__ out // [N, 9]
)
{
    gsplat::raster_bwd<3, false, false>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c3_abs1(
    const long long n_isects,
    const float *__restrict__ means2d,
    const float *__restrict__ conics,
    const float *__restrict__ channels,
    const float *__restrict__ opacities,
    const float *__restrict__ backgrounds,
    const unsigned char *__restrict__ masks,
    const int image_width,
    const int image_height,
    const int tile_width,
    const int tile_height,
    const long long *__restrict__ tile_offsets,
    const int *__restrict__ flatten_ids,
    const float *__restrict__ render_alphas,
    const int *__restrict__ last_ids,
    const float *__restrict__ v_render,        // [H, W, 3]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    float *__restrict__ out // [N, 11]
)
{
    gsplat::raster_bwd<3, true, false>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c3_abs0_det(
    const long long n_isects,
    const float *__restrict__ means2d,
    const float *__restrict__ conics,
    const float *__restrict__ channels,
    const float *__restrict__ opacities,
    const float *__restrict__ backgrounds,
    const unsigned char *__restrict__ masks,
    const int image_width,
    const int image_height,
    const int tile_width,
    const int tile_height,
    const long long *__restrict__ tile_offsets,
    const int *__restrict__ flatten_ids,
    const float *__restrict__ render_alphas,
    const int *__restrict__ last_ids,
    const float *__restrict__ v_render,        // [H, W, 3]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    long long *__restrict__ out, // [N, 9]
    const float det_scale
)
{
    gsplat::raster_bwd<3, false, true>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out, det_scale
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c3_abs1_det(
    const long long n_isects,
    const float *__restrict__ means2d,
    const float *__restrict__ conics,
    const float *__restrict__ channels,
    const float *__restrict__ opacities,
    const float *__restrict__ backgrounds,
    const unsigned char *__restrict__ masks,
    const int image_width,
    const int image_height,
    const int tile_width,
    const int tile_height,
    const long long *__restrict__ tile_offsets,
    const int *__restrict__ flatten_ids,
    const float *__restrict__ render_alphas,
    const int *__restrict__ last_ids,
    const float *__restrict__ v_render,        // [H, W, 3]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    long long *__restrict__ out, // [N, 11]
    const float det_scale
)
{
    gsplat::raster_bwd<3, true, true>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out, det_scale
    );
}
