/*
 * SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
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
// Adapted for camelSplat from fastforks/gsplat@cuda-kernels (gsplat/cuda/csrc/IntersectTile.cu): host launchers removed, extern "C" entry points added.
// Added since: a kernel that writes tile ids alone, for Gaussians already sorted by depth (cs_intersect_emit_tiles_*).

#pragma once

#include <cassert>
#include <cooperative_groups.h>

#include "accutile.cuh"
#include "common.h"
#include "utils.cuh"

namespace gsplat
{
namespace cg = cooperative_groups;

struct TileColumnRange
{
    int32_t start;
    int32_t end;
    bool done;
};

inline __device__ TileColumnRange row_key_column_range(
    const int64_t image_id,
    const int32_t row,
    const uint32_t tile_width,
    const uint32_t n_tiles,
    const int2 rect_min,
    const int2 rect_max,
    const int64_t key_start,
    const int64_t key_end
)
{
    const int64_t row_key_offset = image_id * n_tiles + static_cast<int64_t>(row) * tile_width;
    const bool done              = row_key_offset + rect_min.x >= key_end;
    const int64_t col_start
        = min(static_cast<int64_t>(rect_max.x), max(static_cast<int64_t>(rect_min.x), key_start - row_key_offset));
    const int64_t col_end
        = max(static_cast<int64_t>(rect_min.x), min(static_cast<int64_t>(rect_max.x), key_end - row_key_offset));
    return {static_cast<int32_t>(col_start), static_cast<int32_t>(col_end), done};
}

template<typename scalar_t>
__device__ __forceinline__ void intersect_tile_kernel(
    const int64_t offset,
    const int64_t count,
    // if the data is [...,  N, ...] or [nnz, ...] (packed)
    const bool packed,
    // parallelize over I * N, only used if packed is False
    const uint32_t I,
    const uint32_t N,
    // parallelize over nnz, only used if packed is True
    const uint32_t nnz,
    const int64_t *__restrict__ image_ids,    // [nnz] optional
    const int64_t *__restrict__ gaussian_ids, // [nnz] optional
    // data
    const scalar_t *__restrict__ means2d,            // [..., N, 2] or [nnz, 2]
    const int32_t *__restrict__ radii,               // [..., N, 2] or [nnz, 2]
    const scalar_t *__restrict__ depths,             // [..., N] or [nnz]
    const float *__restrict__ conics,                // [..., N, 3] or [nnz, 3]  (Sigma^{-1} upper tri)
    const float *__restrict__ opacities,             // [..., N] or [nnz]
    const int64_t *__restrict__ cum_tiles_per_gauss, // [..., N] or [nnz]
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const uint32_t tile_n_bits,
    const uint32_t image_n_bits,
    const int64_t key_start,
    const int64_t key_end,
    const bool *__restrict__ tile_mask,    // [I, tile_height, tile_width] optional
    int32_t *__restrict__ tiles_per_gauss, // [..., N] or [nnz]
    int64_t *__restrict__ isect_ids,       // [n_isects]
    int32_t *__restrict__ flatten_ids      // [n_isects]
)
{
    // parallelize over I * N.
    uint32_t idx    = cg::this_grid().thread_rank();
    bool first_pass = cum_tiles_per_gauss == nullptr;
    if(idx >= count)
    {
        return;
    }
    idx += offset;

    const float radius_x = radii[idx * 2];
    const float radius_y = radii[idx * 2 + 1];
    if(radius_x <= 0 || radius_y <= 0)
    {
        if(first_pass)
        {
            tiles_per_gauss[idx] = 0;
        }
        return;
    }

    float2 mean2d = {(float)means2d[2 * idx], (float)means2d[2 * idx + 1]};

    int64_t iid          = packed ? image_ids[idx] : idx / N;
    int64_t iid_enc      = 0;
    int64_t depth_id_enc = 0;
    if(!first_pass)
    {
        iid_enc = iid << (32 + tile_n_bits);

        // Narrow to float so the 32-bit key is a monotonic depth ordering for
        // any scalar_t (a bare 32-bit reinterpret of a double would read only
        // half its bits). Monotonic for the non-negative depths that reach
        // here after near-plane culling; the sign bit would invert ordering.
        float depth_f = static_cast<float>(depths[idx]);
        // The float-bit key is monotonic only for non-negative depths: a set
        // sign bit would invert the unsigned ordering. isect_tiles is a
        // standalone op, so pin the invariant the comment relies on.
        assert(depth_f >= 0.f);
        // Bit-level reinterpret, zero-extended into the low 32 bits of the key.
        depth_id_enc = __float_as_uint(depth_f);
    }

    if(conics != nullptr && opacities != nullptr)
    {
        // AccuTile: conservative ellipse intersection using the full 2x2 inverse covariance.
        // conic = (a, b, c) = upper triangle of Sigma^{-1}
        const float A          = conics[idx * 3];
        const float B          = conics[idx * 3 + 1];
        const float C          = conics[idx * 3 + 2];
        const AccuTileSetup su = accutile_setup(A, B, C, opacities[idx], mean2d, tile_size, tile_width, tile_height);
        if(su.empty)
        {
            if(first_pass)
            {
                tiles_per_gauss[idx] = 0;
            }
            return;
        }
        int64_t cur_idx = first_pass ? 0 : ((idx == 0) ? 0 : cum_tiles_per_gauss[idx - 1]);

        uint32_t count = accutile_process_tiles(
            A,
            B,
            C,
            su.disc,
            su.t,
            mean2d,
            su.bbox_min,
            su.bbox_max,
            su.bbox_argmin,
            su.bbox_argmax,
            su.rect_min,
            su.rect_max,
            tile_size,
            tile_width,
            tile_width * tile_height,
            su.isY,
            iid,
            key_start,
            key_end,
            iid_enc,
            tile_n_bits,
            depth_id_enc,
            idx,
            first_pass ? nullptr : isect_ids,
            first_pass ? nullptr : flatten_ids,
            &cur_idx
        );

        if(first_pass)
        {
            tiles_per_gauss[idx] = static_cast<int32_t>(count);
        }
    }
    else
    {
        // AABB fallback: used when conics/opacities are not available.
        float tile_radius_x = radius_x / static_cast<float>(tile_size);
        float tile_radius_y = radius_y / static_cast<float>(tile_size);
        float tile_x        = mean2d.x / static_cast<float>(tile_size);
        float tile_y        = mean2d.y / static_cast<float>(tile_size);

        // tile_min is inclusive, tile_max is exclusive
        int2 tile_min, tile_max;
        tile_min.x = min(max(0, (int32_t)floor(tile_x - tile_radius_x)), tile_width);
        tile_min.y = min(max(0, (int32_t)floor(tile_y - tile_radius_y)), tile_height);
        tile_max.x = min(max(0, (int32_t)ceil(tile_x + tile_radius_x)), tile_width);
        tile_max.y = min(max(0, (int32_t)ceil(tile_y + tile_radius_y)), tile_height);

        // Sparse path: restrict to caller-active tiles. The same mask is applied
        // in both passes so cum_tiles_per_gauss stays consistent with the emit.
        // Dense callers pass tile_mask == nullptr and keep the original
        // closed-form count and unfiltered emit, byte-for-byte unchanged.
        const bool *mask_img = nullptr;
        if(tile_mask != nullptr)
        {
            const int64_t iid_for_mask = packed ? image_ids[idx] : static_cast<int64_t>(idx / N);
            mask_img                   = tile_mask + iid_for_mask * static_cast<int64_t>(tile_width) * tile_height;
        }

        if(first_pass)
        {
            int32_t count = 0;
            for(int32_t i = tile_min.y; i < tile_max.y; ++i)
            {
                TileColumnRange range = row_key_column_range(
                    iid, i, tile_width, tile_width * tile_height, tile_min, tile_max, key_start, key_end
                );
                if(range.done)
                {
                    break;
                }
                if(range.start < range.end)
                {
                    if(mask_img == nullptr)
                    {
                        count += range.end - range.start;
                    }
                    else
                    {
                        for(int32_t j = range.start; j < range.end; ++j)
                        {
                            if(mask_img[i * tile_width + j])
                            {
                                ++count;
                            }
                        }
                    }
                }
            }
            tiles_per_gauss[idx] = count;
            return;
        }

        int64_t cur_idx = (idx == 0) ? 0 : cum_tiles_per_gauss[idx - 1];
        for(int32_t i = tile_min.y; i < tile_max.y; ++i)
        {
            TileColumnRange range = row_key_column_range(
                iid, i, tile_width, tile_width * tile_height, tile_min, tile_max, key_start, key_end
            );
            if(range.done)
            {
                break;
            }
            if(range.start >= range.end)
            {
                continue;
            }
            for(int32_t j = range.start; j < range.end; ++j)
            {
                if(mask_img != nullptr && !mask_img[i * tile_width + j])
                {
                    continue;
                }
                int64_t tile_id      = i * tile_width + j;
                // e.g. tile_n_bits = 22:
                // image id (10 bits) | tile id (22 bits) | depth (32 bits)
                isect_ids[cur_idx]   = iid_enc | (tile_id << 32) | depth_id_enc;
                // the flatten index in [I * N] or [nnz]
                flatten_ids[cur_idx] = static_cast<int32_t>(idx);
                ++cur_idx;
            }
        }
    }
}

} // namespace gsplat

// ---------------------------------------------------------------------------
// extern "C" entry points (camelSplat). I = 1 image, dense, float32, AccuTile
// path only (conics + opacities given), no tile mask.
// Launch: 1D, 256 threads, ceil(N / 256) blocks.
// ---------------------------------------------------------------------------
extern "C" __global__ void cs_intersect_count(
    const int N,
    const float *__restrict__ means2d, // [N, 2]
    const int *__restrict__ radii,     // [N, 2] int32
    const float *__restrict__ depths,  // [N]
    const float *__restrict__ conics,  // [N, 3]
    const float *__restrict__ opacities, // [N]
    const int tile_size,
    const int tile_width,
    const int tile_height,
    const int tile_n_bits,
    const int image_n_bits,
    const long long key_start,
    const long long key_end,
    int *__restrict__ tiles_per_gauss // [N] output
)
{
    gsplat::intersect_tile_kernel<float>(
        0, N, false, 1, N, 0, nullptr, nullptr, means2d, radii, depths, conics, opacities, nullptr, tile_size,
        tile_width, tile_height, tile_n_bits, image_n_bits, key_start, key_end, nullptr, tiles_per_gauss, nullptr,
        nullptr
    );
}

// camelSplat: the emit of `ops.cuda.tile_lists`. Thread t lays out Gaussian order[t] from slot starts[t] and writes
// its tile ids alone. The host passes the Gaussians that touch a tile, front to back, so that a stable sort by tile id
// gives the order of the full (tile, depth) key. Only what AccuTile needs is read (radii only for the box of
// splats without conics), and all of it at once: the reads are scattered, so their latency, not their size, sets the time.
template<typename TileT>
__device__ __forceinline__ void emit_tiles(
    const int count,
    const float *__restrict__ means2d,
    const int *__restrict__ radii,
    const float *__restrict__ conics,
    const float *__restrict__ opacities,
    const long long *__restrict__ order,
    const long long *__restrict__ starts,
    const int tile_size,
    const int tile_width,
    const int tile_height,
    TileT *__restrict__ tile_ids,
    int *__restrict__ flatten_ids
)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if(t >= count)
    {
        return;
    }
    const long long g     = order[t];
    int64_t cur           = starts[t];
    const float2 mean2d   = reinterpret_cast<const float2 *>(means2d)[g];
    if(conics == nullptr)
    {
        // the box means2d +- radii, as the AABB branch of intersect_tile_kernel lists it
        const float tx = mean2d.x / tile_size, ty = mean2d.y / tile_size;
        const float rx = radii[2 * g] / static_cast<float>(tile_size), ry = radii[2 * g + 1] / static_cast<float>(tile_size);
        const int x0 = min(max(0, (int)floor(tx - rx)), tile_width), x1 = min(max(0, (int)ceil(tx + rx)), tile_width);
        const int y0 = min(max(0, (int)floor(ty - ry)), tile_height), y1 = min(max(0, (int)ceil(ty + ry)), tile_height);
        for(int i = y0; i < y1; ++i)
        {
            for(int j = x0; j < x1; ++j)
            {
                tile_ids[cur]    = static_cast<TileT>(i * tile_width + j);
                flatten_ids[cur] = static_cast<int>(g);
                ++cur;
            }
        }
        return;
    }
    const float A         = conics[3 * g];
    const float B         = conics[3 * g + 1];
    const float C         = conics[3 * g + 2];
    const float opacity   = opacities[g];
    const gsplat::AccuTileSetup su = gsplat::accutile_setup(A, B, C, opacity, mean2d, tile_size, tile_width, tile_height);
    if(su.empty)
    {
        return;
    }
    const uint32_t n_tiles = tile_width * tile_height;
    gsplat::accutile_process_tiles<TileT>(
        A, B, C, su.disc, su.t, mean2d, su.bbox_min, su.bbox_max, su.bbox_argmin, su.bbox_argmax, su.rect_min,
        su.rect_max, tile_size, tile_width, n_tiles, su.isY, 0, 0, n_tiles, 0, 0, 0, static_cast<uint32_t>(g), nullptr,
        flatten_ids, &cur, tile_ids
    );
}

extern "C" __global__ void cs_intersect_emit_tiles_i16(
    const int count,
    const float *__restrict__ means2d,
    const int *__restrict__ radii,
    const float *__restrict__ conics,
    const float *__restrict__ opacities,
    const long long *__restrict__ order,
    const long long *__restrict__ starts,
    const int tile_size,
    const int tile_width,
    const int tile_height,
    short *__restrict__ tile_ids,
    int *__restrict__ flatten_ids
)
{
    emit_tiles<short>(count, means2d, radii, conics, opacities, order, starts, tile_size, tile_width, tile_height, tile_ids, flatten_ids);
}

extern "C" __global__ void cs_intersect_emit_tiles_i32(
    const int count,
    const float *__restrict__ means2d,
    const int *__restrict__ radii,
    const float *__restrict__ conics,
    const float *__restrict__ opacities,
    const long long *__restrict__ order,
    const long long *__restrict__ starts,
    const int tile_size,
    const int tile_width,
    const int tile_height,
    int *__restrict__ tile_ids,
    int *__restrict__ flatten_ids
)
{
    emit_tiles<int>(count, means2d, radii, conics, opacities, order, starts, tile_size, tile_width, tile_height, tile_ids, flatten_ids);
}

