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
// Adapted for camelSplat from fastforks/gsplat@cuda-kernels (gsplat/cuda/csrc/SphericalHarmonicsL1PlusCUDA.cu): host launchers removed, extern "C" entry points added.

#pragma once

#include <cooperative_groups.h>

#include "common.h"
#include "sh.cuh"
#include "utils.cuh"

namespace gsplat
{
namespace cg = cooperative_groups;

// Evaluate spherical harmonics bases at unit direction for high orders using
// approach described by Efficient Spherical Harmonic Evaluation, Peter-Pike
// Sloan, JCGT 2013 See https://jcgt.org/published/0002/02/06/ for reference
// implementation

template<typename scalar_t>
__device__ void sh_l1_plus_coeffs_to_color_fast(
    const uint32_t degree,  // degree of SH to be evaluated
    const uint32_t D,       // channels (coeffs last dim)
    const uint32_t c,       // output channel
    const vec3 &dir,        // [3]
    const scalar_t *coeffs, // [K - 1, D]
    // output
    opmath_type<scalar_t> *colors // [D]
)
{
    using opmath_t  = opmath_type<scalar_t>;
    opmath_t result = 0;
    if(degree >= 1)
    {
        // Normally rsqrt is faster than sqrt, but --use_fast_math will optimize
        // sqrt on single precision, so we use sqrt here.
        float inorm = rsqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
        float x     = dir.x * inorm;
        float y     = dir.y * inorm;
        float z     = dir.z * inorm;

        result += 0.48860251190292f
                * (-y * static_cast<opmath_t>(coeffs[c])
                   + z * static_cast<opmath_t>(coeffs[1 * D + c])
                   - x * static_cast<opmath_t>(coeffs[2 * D + c]));
        if(degree >= 2)
        {
            float z2 = z * z;

            float fTmp0B = -1.092548430592079f * z;
            float fC1    = x * x - y * y;
            float fS1    = 2.f * x * y;
            float pSH6   = (0.9461746957575601f * z2 - 0.3153915652525201f);
            float pSH7   = fTmp0B * x;
            float pSH5   = fTmp0B * y;
            float pSH8   = 0.5462742152960395f * fC1;
            float pSH4   = 0.5462742152960395f * fS1;

            result += pSH4 * static_cast<opmath_t>(coeffs[3 * D + c])
                    + pSH5 * static_cast<opmath_t>(coeffs[4 * D + c])
                    + pSH6 * static_cast<opmath_t>(coeffs[5 * D + c])
                    + pSH7 * static_cast<opmath_t>(coeffs[6 * D + c])
                    + pSH8 * static_cast<opmath_t>(coeffs[7 * D + c]);
            if(degree >= 3)
            {
                float fTmp0C = -2.285228997322329f * z2 + 0.4570457994644658f;
                float fTmp1B = 1.445305721320277f * z;
                float fC2    = x * fC1 - y * fS1;
                float fS2    = x * fS1 + y * fC1;
                float pSH12  = z * (1.865881662950577f * z2 - 1.119528997770346f);
                float pSH13  = fTmp0C * x;
                float pSH11  = fTmp0C * y;
                float pSH14  = fTmp1B * fC1;
                float pSH10  = fTmp1B * fS1;
                float pSH15  = -0.5900435899266435f * fC2;
                float pSH9   = -0.5900435899266435f * fS2;

                result += pSH9 * static_cast<opmath_t>(coeffs[8 * D + c])
                        + pSH10 * static_cast<opmath_t>(coeffs[9 * D + c])
                        + pSH11 * static_cast<opmath_t>(coeffs[10 * D + c])
                        + pSH12 * static_cast<opmath_t>(coeffs[11 * D + c])
                        + pSH13 * static_cast<opmath_t>(coeffs[12 * D + c])
                        + pSH14 * static_cast<opmath_t>(coeffs[13 * D + c])
                        + pSH15 * static_cast<opmath_t>(coeffs[14 * D + c]);

                if(degree >= 4)
                {
                    float fTmp0D = z * (-4.683325804901025f * z2 + 2.007139630671868f);
                    float fTmp1C = 3.31161143515146f * z2 - 0.47308734787878f;
                    float fTmp2B = -1.770130769779931f * z;
                    float fC3    = x * fC2 - y * fS2;
                    float fS3    = x * fS2 + y * fC2;
                    float pSH20  = (1.984313483298443f * z * pSH12 - 1.006230589874905f * pSH6);
                    float pSH21  = fTmp0D * x;
                    float pSH19  = fTmp0D * y;
                    float pSH22  = fTmp1C * fC1;
                    float pSH18  = fTmp1C * fS1;
                    float pSH23  = fTmp2B * fC2;
                    float pSH17  = fTmp2B * fS2;
                    float pSH24  = 0.6258357354491763f * fC3;
                    float pSH16  = 0.6258357354491763f * fS3;

                    result += pSH16 * static_cast<opmath_t>(coeffs[15 * D + c])
                            + pSH17 * static_cast<opmath_t>(coeffs[16 * D + c])
                            + pSH18 * static_cast<opmath_t>(coeffs[17 * D + c])
                            + pSH19 * static_cast<opmath_t>(coeffs[18 * D + c])
                            + pSH20 * static_cast<opmath_t>(coeffs[19 * D + c])
                            + pSH21 * static_cast<opmath_t>(coeffs[20 * D + c])
                            + pSH22 * static_cast<opmath_t>(coeffs[21 * D + c])
                            + pSH23 * static_cast<opmath_t>(coeffs[22 * D + c])
                            + pSH24 * static_cast<opmath_t>(coeffs[23 * D + c]);
                }
            }
        }
    }

    colors[c] = result;
}

template<typename scalar_t>
__device__ void sh_l1_plus_coeffs_to_color_fast_vjp(
    const uint32_t degree,                     // degree of SH to be evaluated
    const uint32_t D,                          // channels (coeffs last dim)
    const uint32_t c,                          // output channel
    const vec3 &dir,                           // [3]
    const scalar_t *coeffs,                    // [K - 1, D]
    const opmath_type<scalar_t> *v_colors, // [D]
    // output
    // acc is a per-thread fp32 accumulator indexed by coefficient k (channel c is
    // fixed for this thread). The caller sums contributions from every batch here
    // in registers and writes the result to global memory once (casting to the
    // coeff dtype), so no global atomics or fp32 scratch buffer are needed.
    opmath_type<scalar_t> *acc, // [MAX_K]
    vec3 *v_dir                     // [3] optional
)
{
    using opmath_t          = opmath_type<scalar_t>;
    opmath_t v_colors_local = v_colors[c];

    if(degree < 1)
    {
        return;
    }
    float inorm = rsqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
    float x     = dir.x * inorm;
    float y     = dir.y * inorm;
    float z     = dir.z * inorm;
    float v_x = 0.f, v_y = 0.f, v_z = 0.f;

    acc[0] += -0.48860251190292f * y * v_colors_local;
    acc[1] += 0.48860251190292f * z * v_colors_local;
    acc[2] += -0.48860251190292f * x * v_colors_local;

    if(v_dir != nullptr)
    {
        v_x += -0.48860251190292f * static_cast<opmath_t>(coeffs[2 * D + c]) * v_colors_local;
        v_y += -0.48860251190292f * static_cast<opmath_t>(coeffs[c]) * v_colors_local;
        v_z += 0.48860251190292f * static_cast<opmath_t>(coeffs[1 * D + c]) * v_colors_local;
    }
    if(degree < 2)
    {
        if(v_dir != nullptr)
        {
            vec3 dir_n   = vec3(x, y, z);
            vec3 v_dir_n = vec3(v_x, v_y, v_z);
            vec3 v_d     = (v_dir_n - glm::dot(v_dir_n, dir_n) * dir_n) * inorm;

            v_dir->x = v_d.x;
            v_dir->y = v_d.y;
            v_dir->z = v_d.z;
        }
        return;
    }

    float z2      = z * z;
    float fTmp0B  = -1.092548430592079f * z;
    float fC1     = x * x - y * y;
    float fS1     = 2.f * x * y;
    float pSH6    = (0.9461746957575601f * z2 - 0.3153915652525201f);
    float pSH7    = fTmp0B * x;
    float pSH5    = fTmp0B * y;
    float pSH8    = 0.5462742152960395f * fC1;
    float pSH4    = 0.5462742152960395f * fS1;
    acc[3]       += pSH4 * v_colors_local;
    acc[4]       += pSH5 * v_colors_local;
    acc[5]       += pSH6 * v_colors_local;
    acc[6]       += pSH7 * v_colors_local;
    acc[7]       += pSH8 * v_colors_local;

    float fTmp0B_z, fC1_x, fC1_y, fS1_x, fS1_y, pSH6_z, pSH7_x, pSH7_z, pSH5_y, pSH5_z, pSH8_x, pSH8_y, pSH4_x, pSH4_y;
    if(v_dir != nullptr)
    {
        fTmp0B_z = -1.092548430592079f;
        fC1_x    = 2.f * x;
        fC1_y    = -2.f * y;
        fS1_x    = 2.f * y;
        fS1_y    = 2.f * x;
        pSH6_z   = 2.f * 0.9461746957575601f * z;
        pSH7_x   = fTmp0B;
        pSH7_z   = fTmp0B_z * x;
        pSH5_y   = fTmp0B;
        pSH5_z   = fTmp0B_z * y;
        pSH8_x   = 0.5462742152960395f * fC1_x;
        pSH8_y   = 0.5462742152960395f * fC1_y;
        pSH4_x   = 0.5462742152960395f * fS1_x;
        pSH4_y   = 0.5462742152960395f * fS1_y;

        v_x += v_colors_local
             * (pSH4_x * static_cast<opmath_t>(coeffs[3 * D + c])
                + pSH8_x * static_cast<opmath_t>(coeffs[7 * D + c])
                + pSH7_x * static_cast<opmath_t>(coeffs[6 * D + c]));
        v_y += v_colors_local
             * (pSH4_y * static_cast<opmath_t>(coeffs[3 * D + c])
                + pSH8_y * static_cast<opmath_t>(coeffs[7 * D + c])
                + pSH5_y * static_cast<opmath_t>(coeffs[4 * D + c]));
        v_z += v_colors_local
             * (pSH6_z * static_cast<opmath_t>(coeffs[5 * D + c])
                + pSH7_z * static_cast<opmath_t>(coeffs[6 * D + c])
                + pSH5_z * static_cast<opmath_t>(coeffs[4 * D + c]));
    }

    if(degree < 3)
    {
        if(v_dir != nullptr)
        {
            vec3 dir_n   = vec3(x, y, z);
            vec3 v_dir_n = vec3(v_x, v_y, v_z);
            vec3 v_d     = (v_dir_n - glm::dot(v_dir_n, dir_n) * dir_n) * inorm;

            v_dir->x = v_d.x;
            v_dir->y = v_d.y;
            v_dir->z = v_d.z;
        }
        return;
    }

    float fTmp0C  = -2.285228997322329f * z2 + 0.4570457994644658f;
    float fTmp1B  = 1.445305721320277f * z;
    float fC2     = x * fC1 - y * fS1;
    float fS2     = x * fS1 + y * fC1;
    float pSH12   = z * (1.865881662950577f * z2 - 1.119528997770346f);
    float pSH13   = fTmp0C * x;
    float pSH11   = fTmp0C * y;
    float pSH14   = fTmp1B * fC1;
    float pSH10   = fTmp1B * fS1;
    float pSH15   = -0.5900435899266435f * fC2;
    float pSH9    = -0.5900435899266435f * fS2;
    acc[8]       += pSH9 * v_colors_local;
    acc[9]       += pSH10 * v_colors_local;
    acc[10]      += pSH11 * v_colors_local;
    acc[11]      += pSH12 * v_colors_local;
    acc[12]      += pSH13 * v_colors_local;
    acc[13]      += pSH14 * v_colors_local;
    acc[14]      += pSH15 * v_colors_local;

    float fTmp0C_z, fTmp1B_z, fC2_x, fC2_y, fS2_x, fS2_y, pSH12_z, pSH13_x, pSH13_z, pSH11_y, pSH11_z, pSH14_x, pSH14_y,
        pSH14_z, pSH10_x, pSH10_y, pSH10_z, pSH15_x, pSH15_y, pSH9_x, pSH9_y;
    if(v_dir != nullptr)
    {
        fTmp0C_z = -2.285228997322329f * 2.f * z;
        fTmp1B_z = 1.445305721320277f;
        fC2_x    = fC1 + x * fC1_x - y * fS1_x;
        fC2_y    = x * fC1_y - fS1 - y * fS1_y;
        fS2_x    = fS1 + x * fS1_x + y * fC1_x;
        fS2_y    = x * fS1_y + fC1 + y * fC1_y;
        pSH12_z  = 3.f * 1.865881662950577f * z2 - 1.119528997770346f;
        pSH13_x  = fTmp0C;
        pSH13_z  = fTmp0C_z * x;
        pSH11_y  = fTmp0C;
        pSH11_z  = fTmp0C_z * y;
        pSH14_x  = fTmp1B * fC1_x;
        pSH14_y  = fTmp1B * fC1_y;
        pSH14_z  = fTmp1B_z * fC1;
        pSH10_x  = fTmp1B * fS1_x;
        pSH10_y  = fTmp1B * fS1_y;
        pSH10_z  = fTmp1B_z * fS1;
        pSH15_x  = -0.5900435899266435f * fC2_x;
        pSH15_y  = -0.5900435899266435f * fC2_y;
        pSH9_x   = -0.5900435899266435f * fS2_x;
        pSH9_y   = -0.5900435899266435f * fS2_y;

        v_x += v_colors_local
             * (pSH9_x * static_cast<opmath_t>(coeffs[8 * D + c])
                + pSH15_x * static_cast<opmath_t>(coeffs[14 * D + c])
                + pSH10_x * static_cast<opmath_t>(coeffs[9 * D + c])
                + pSH14_x * static_cast<opmath_t>(coeffs[13 * D + c])
                + pSH13_x * static_cast<opmath_t>(coeffs[12 * D + c]));

        v_y += v_colors_local
             * (pSH9_y * static_cast<opmath_t>(coeffs[8 * D + c])
                + pSH15_y * static_cast<opmath_t>(coeffs[14 * D + c])
                + pSH10_y * static_cast<opmath_t>(coeffs[9 * D + c])
                + pSH14_y * static_cast<opmath_t>(coeffs[13 * D + c])
                + pSH11_y * static_cast<opmath_t>(coeffs[10 * D + c]));

        v_z += v_colors_local
             * (pSH12_z * static_cast<opmath_t>(coeffs[11 * D + c])
                + pSH13_z * static_cast<opmath_t>(coeffs[12 * D + c])
                + pSH11_z * static_cast<opmath_t>(coeffs[10 * D + c])
                + pSH14_z * static_cast<opmath_t>(coeffs[13 * D + c])
                + pSH10_z * static_cast<opmath_t>(coeffs[9 * D + c]));
    }

    if(degree < 4)
    {
        if(v_dir != nullptr)
        {
            vec3 dir_n   = vec3(x, y, z);
            vec3 v_dir_n = vec3(v_x, v_y, v_z);
            vec3 v_d     = (v_dir_n - glm::dot(v_dir_n, dir_n) * dir_n) * inorm;

            v_dir->x = v_d.x;
            v_dir->y = v_d.y;
            v_dir->z = v_d.z;
        }
        return;
    }

    float fTmp0D  = z * (-4.683325804901025f * z2 + 2.007139630671868f);
    float fTmp1C  = 3.31161143515146f * z2 - 0.47308734787878f;
    float fTmp2B  = -1.770130769779931f * z;
    float fC3     = x * fC2 - y * fS2;
    float fS3     = x * fS2 + y * fC2;
    float pSH20   = (1.984313483298443f * z * pSH12 + -1.006230589874905f * pSH6);
    float pSH21   = fTmp0D * x;
    float pSH19   = fTmp0D * y;
    float pSH22   = fTmp1C * fC1;
    float pSH18   = fTmp1C * fS1;
    float pSH23   = fTmp2B * fC2;
    float pSH17   = fTmp2B * fS2;
    float pSH24   = 0.6258357354491763f * fC3;
    float pSH16   = 0.6258357354491763f * fS3;
    acc[15]      += pSH16 * v_colors_local;
    acc[16]      += pSH17 * v_colors_local;
    acc[17]      += pSH18 * v_colors_local;
    acc[18]      += pSH19 * v_colors_local;
    acc[19]      += pSH20 * v_colors_local;
    acc[20]      += pSH21 * v_colors_local;
    acc[21]      += pSH22 * v_colors_local;
    acc[22]      += pSH23 * v_colors_local;
    acc[23]      += pSH24 * v_colors_local;

    float fTmp0D_z, fTmp1C_z, fTmp2B_z, fC3_x, fC3_y, fS3_x, fS3_y, pSH20_z, pSH21_x, pSH21_z, pSH19_y, pSH19_z,
        pSH22_x, pSH22_y, pSH22_z, pSH18_x, pSH18_y, pSH18_z, pSH23_x, pSH23_y, pSH23_z, pSH17_x, pSH17_y, pSH17_z,
        pSH24_x, pSH24_y, pSH16_x, pSH16_y;
    if(v_dir != nullptr)
    {
        fTmp0D_z = 3.f * -4.683325804901025f * z2 + 2.007139630671868f;
        fTmp1C_z = 2.f * 3.31161143515146f * z;
        fTmp2B_z = -1.770130769779931f;
        fC3_x    = fC2 + x * fC2_x - y * fS2_x;
        fC3_y    = x * fC2_y - fS2 - y * fS2_y;
        fS3_x    = fS2 + y * fC2_x + x * fS2_x;
        fS3_y    = x * fS2_y + fC2 + y * fC2_y;
        pSH20_z  = 1.984313483298443f * (pSH12 + z * pSH12_z) + -1.006230589874905f * pSH6_z;
        pSH21_x  = fTmp0D;
        pSH21_z  = fTmp0D_z * x;
        pSH19_y  = fTmp0D;
        pSH19_z  = fTmp0D_z * y;
        pSH22_x  = fTmp1C * fC1_x;
        pSH22_y  = fTmp1C * fC1_y;
        pSH22_z  = fTmp1C_z * fC1;
        pSH18_x  = fTmp1C * fS1_x;
        pSH18_y  = fTmp1C * fS1_y;
        pSH18_z  = fTmp1C_z * fS1;
        pSH23_x  = fTmp2B * fC2_x;
        pSH23_y  = fTmp2B * fC2_y;
        pSH23_z  = fTmp2B_z * fC2;
        pSH17_x  = fTmp2B * fS2_x;
        pSH17_y  = fTmp2B * fS2_y;
        pSH17_z  = fTmp2B_z * fS2;
        pSH24_x  = 0.6258357354491763f * fC3_x;
        pSH24_y  = 0.6258357354491763f * fC3_y;
        pSH16_x  = 0.6258357354491763f * fS3_x;
        pSH16_y  = 0.6258357354491763f * fS3_y;

        v_x += v_colors_local
             * (pSH16_x * static_cast<opmath_t>(coeffs[15 * D + c])
                + pSH24_x * static_cast<opmath_t>(coeffs[23 * D + c])
                + pSH17_x * static_cast<opmath_t>(coeffs[16 * D + c])
                + pSH23_x * static_cast<opmath_t>(coeffs[22 * D + c])
                + pSH18_x * static_cast<opmath_t>(coeffs[17 * D + c])
                + pSH22_x * static_cast<opmath_t>(coeffs[21 * D + c])
                + pSH21_x * static_cast<opmath_t>(coeffs[20 * D + c]));
        v_y += v_colors_local
             * (pSH16_y * static_cast<opmath_t>(coeffs[15 * D + c])
                + pSH24_y * static_cast<opmath_t>(coeffs[23 * D + c])
                + pSH17_y * static_cast<opmath_t>(coeffs[16 * D + c])
                + pSH23_y * static_cast<opmath_t>(coeffs[22 * D + c])
                + pSH18_y * static_cast<opmath_t>(coeffs[17 * D + c])
                + pSH22_y * static_cast<opmath_t>(coeffs[21 * D + c])
                + pSH19_y * static_cast<opmath_t>(coeffs[18 * D + c]));
        v_z += v_colors_local
             * (pSH20_z * static_cast<opmath_t>(coeffs[19 * D + c])
                + pSH21_z * static_cast<opmath_t>(coeffs[20 * D + c])
                + pSH19_z * static_cast<opmath_t>(coeffs[18 * D + c])
                + pSH22_z * static_cast<opmath_t>(coeffs[21 * D + c])
                + pSH18_z * static_cast<opmath_t>(coeffs[17 * D + c])
                + pSH23_z * static_cast<opmath_t>(coeffs[22 * D + c])
                + pSH17_z * static_cast<opmath_t>(coeffs[16 * D + c]));

        vec3 dir_n   = vec3(x, y, z);
        vec3 v_dir_n = vec3(v_x, v_y, v_z);
        vec3 v_d     = (v_dir_n - glm::dot(v_dir_n, dir_n) * dir_n) * inorm;

        v_dir->x = v_d.x;
        v_dir->y = v_d.y;
        v_dir->z = v_d.z;
    }
}

// Generic forward kernel: any K, one thread per (Gaussian, channel).
// scalar_t is fp16 or fp32; reads are upcast to opmath_t (fp32) inside the helper.
template<typename scalar_t, typename opmath_t>
__device__ __forceinline__ void spherical_harmonics_l1_plus_fwd_kernel(
    const int64_t gaussian_offset,
    const int64_t gaussian_count,
    const uint32_t B,
    const uint32_t C,
    const uint32_t N,
    const uint32_t K,
    const uint32_t D,
    const uint32_t degrees_to_use,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ camera_offsets,
    const scalar_t *__restrict__ coeffs, // [N, K - 1, D]
    const bool *__restrict__ masks,      // [..., N]
    const int64_t *__restrict__ batch_ids,
    const int64_t *__restrict__ camera_ids,
    const int64_t *__restrict__ gaussian_ids,
    opmath_t *__restrict__ colors // [..., N, D]
)
{
    // parallelize over B * gaussian_count * D
    auto idx            = cg::this_grid().thread_rank();
    const bool packed   = batch_ids != nullptr;
    const int64_t count = (packed ? gaussian_count : static_cast<int64_t>(B) * C * gaussian_count) * D;
    if(idx >= count)
    {
        return;
    }
    const int64_t local_elem_id = idx / D;
    const int64_t image_id      = packed ? 0 : local_elem_id / gaussian_count;
    const int64_t output_id = packed ? local_elem_id : image_id * N + local_elem_id % gaussian_count + gaussian_offset;
    const int64_t batch_id  = packed ? batch_ids[output_id] : image_id / C;
    const int64_t camera_id = packed ? camera_ids[output_id] : image_id % C;
    const int64_t gaussian_id = packed ? gaussian_ids[output_id] : local_elem_id % gaussian_count + gaussian_offset;
    const int64_t coeff_id    = packed ? output_id : gaussian_id;
    const uint32_t c          = idx % D; // output channel
    if(masks != nullptr && !masks[output_id])
    {
        return;
    }
    if(degrees_to_use == 0)
    {
        colors[output_id * D + c] = 0;
        return;
    }
    const int64_t image_offset = batch_id * C + camera_id;
    const float *mean          = means + (batch_id * N + gaussian_id) * 3;
    const vec3 dir             = view_direction_from_camera_data(mean, viewmats, camera_offsets, image_offset);
    sh_l1_plus_coeffs_to_color_fast<scalar_t>(
        degrees_to_use, D, c, dir, coeffs + coeff_id * K * D, colors + output_id * D
    );
}

template<typename scalar_t, typename opmath_t, int DEGREE>
__device__ __forceinline__ void spherical_harmonics_l1_plus_bwd_kernel(
    const int64_t gaussian_offset,
    const int64_t gaussian_count,
    const uint32_t B,
    const uint32_t C,
    const uint32_t N,
    const uint32_t K,
    const uint32_t D,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ camera_offsets,
    const scalar_t *__restrict__ coeffs, // [N, K - 1, D]
    const bool *__restrict__ masks,      // [..., N]
    const int64_t *__restrict__ batch_ids,
    const int64_t *__restrict__ camera_ids,
    const int64_t *__restrict__ gaussian_ids,
    const opmath_t *__restrict__ v_colors, // [..., N, D]
    scalar_t *__restrict__ v_coeffs,       // [N, K - 1, D] (coeff dtype)
    float *__restrict__ v_means,
    float *__restrict__ v_viewdirs // [..., N, 3] optional
)
{
    // One thread per (coefficient row, channel). Dense mode reduces over all
    // batch-camera images in registers; packed mode has one coefficient row per
    // output element. Each thread writes its K results once in the coeff dtype.
    const int64_t idx   = cg::this_grid().thread_rank();
    const int64_t count = gaussian_count * static_cast<int64_t>(D);
    if(idx >= count)
    {
        return;
    }

    const bool packed      = batch_ids != nullptr;
    const int64_t coeff_id = idx / D + gaussian_offset;
    const uint32_t c       = static_cast<uint32_t>(idx % D);

    // The degree is a template parameter, so each kernel variant uses only the
    // register accumulator slots it needs (L1+ excludes the DC coefficient).
    constexpr int MAX_K = (DEGREE + 1) * (DEGREE + 1) - 1;

    if constexpr(DEGREE == 0)
    {
        // No l1+ coefficients contribute; write zeros so the output is defined.
        scalar_t *v_coeffs_ptr = v_coeffs + coeff_id * K * D;
#pragma unroll
        for(int k = 0; k < MAX_K; ++k)
        {
            if(static_cast<uint32_t>(k) < K)
            {
                v_coeffs_ptr[k * D + c] = static_cast<scalar_t>(0.f);
            }
        }
        for(uint32_t k = MAX_K; k < K; ++k)
        {
            v_coeffs_ptr[k * D + c] = static_cast<scalar_t>(0.f);
        }
        return;
    }

    std::array<opmath_t, MAX_K> acc{};

    const scalar_t *coeffs_ptr = coeffs + coeff_id * K * D;
    const uint32_t image_count = packed ? 1 : B * C;
    for(uint32_t dense_image_id = 0; dense_image_id < image_count; ++dense_image_id)
    {
        const int64_t output_id = packed ? coeff_id : static_cast<int64_t>(dense_image_id) * N + coeff_id;
        if(masks != nullptr && !masks[output_id])
        {
            continue;
        }

        const int64_t batch_id     = packed ? batch_ids[output_id] : dense_image_id / C;
        const int64_t camera_id    = packed ? camera_ids[output_id] : dense_image_id % C;
        const int64_t gaussian_id  = packed ? gaussian_ids[output_id] : coeff_id;
        const int64_t image_offset = batch_id * C + camera_id;
        vec3 v_dir                 = {0.f, 0.f, 0.f};
        // Every term of this channel's VJP is scaled by its color gradient. It is
        // exactly zero for gaussians not visible in this image, so skip reading
        // the mean and the SH coefficients for them.
        if(v_colors[output_id * D + c] != opmath_t(0))
        {
            const float *mean = means + (batch_id * N + gaussian_id) * 3;
            const vec3 dir    = view_direction_from_camera_data(mean, viewmats, camera_offsets, image_offset);
            sh_l1_plus_coeffs_to_color_fast_vjp<scalar_t>(
                DEGREE,
                D,
                c,
                dir,
                coeffs_ptr,
                v_colors + output_id * D,
                acc.data(),
                v_means == nullptr && v_viewdirs == nullptr ? nullptr : &v_dir
            );
        }

        // Adjacent threads handle channels of the same coefficient row. Combine
        // their direction gradients before touching the geometry outputs.
        if((v_means != nullptr || v_viewdirs != nullptr) && reduce_view_direction_channels(coeff_id, v_dir))
        {
            if(v_means != nullptr)
            {
                float *v_mean = v_means + (batch_id * N + gaussian_id) * 3;
                gpuAtomicAdd(v_mean, v_dir.x);
                gpuAtomicAdd(v_mean + 1, v_dir.y);
                gpuAtomicAdd(v_mean + 2, v_dir.z);
            }
            if(v_viewdirs != nullptr)
            {
                float *v_dir_out = v_viewdirs + output_id * 3;
                gpuAtomicAdd(v_dir_out, v_dir.x);
                gpuAtomicAdd(v_dir_out + 1, v_dir.y);
                gpuAtomicAdd(v_dir_out + 2, v_dir.z);
            }
        }
    }

    scalar_t *v_coeffs_ptr = v_coeffs + coeff_id * K * D;
#pragma unroll
    for(int k = 0; k < MAX_K; ++k)
    {
        if(static_cast<uint32_t>(k) < K)
        {
            v_coeffs_ptr[k * D + c] = static_cast<scalar_t>(acc[k]);
        }
    }
    // Padded bases may allocate K > MAX_K; zero the tail so at::empty outputs are defined.
    for(uint32_t k = MAX_K; k < K; ++k)
    {
        v_coeffs_ptr[k * D + c] = static_cast<scalar_t>(0.f);
    }
}

// SH_C0 * sh0, as in spherical_harmonics_l0.
constexpr float SH_L0_C0 = 0.2820947917738781f;
// Max channels for the fused color path (per-thread scratch indexed by channel).
constexpr uint32_t SH_FUSED_MAX_D = 4;

// sqrt.approx.f32 (what sqrtf compiles to under --use_fast_math), as an
// explicit instruction so its use does not depend on compiler flags.
__device__ __forceinline__ float __fsqrt_rn_approx(const float x)
{
    float y;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// One Adam element update (torch.optim.Adam, wd=0). Every fused / lazy path uses
// this single function so that replayed and eager updates are bitwise equal.
__device__ __forceinline__ void adam_elem(
    const float grad,
    float &p,
    float &m,
    float &v,
    const float beta1,
    const float beta2,
    const float eps,
    const float step_size,
    const float bias_correction2_sqrt
)
{
    // Explicit intrinsics: the compiler may not contract or reorder them (unlike
    // plain arithmetic under --use_fast_math), so every call site -- eager or
    // replayed -- computes bit-identical results. sqrt / division use the fast
    // hardware approximations (deterministic, ~1-2 ulp vs IEEE).
    m               = __fmaf_rn(beta1, m, __fmul_rn(__fsub_rn(1.f, beta1), grad));
    v               = __fmaf_rn(beta2, v, __fmul_rn(__fmul_rn(__fsub_rn(1.f, beta2), grad), grad));
    const float den = __fadd_rn(__fdividef(__fsqrt_rn_approx(v), bias_correction2_sqrt), eps);
    p               = __fsub_rn(p, __fdividef(__fmul_rn(step_size, m), den));
}

// ---------------------------------------------------------------------------
// Lazy (deferred) Adam for sh0 / shN.
//
// A zero-gradient Adam step is a deterministic function of (p, m, v) and that
// step's constants, and SH coefficients never influence which gaussians are
// visible. So a row whose color gradient is zero this step can skip its Adam
// update entirely; the missed steps are replayed later with exactly the same
// float operations (bitwise identical to having applied them eagerly):
//   - in the forward, in registers, for rows that are visible this step,
//   - in the backward, for rows that receive a gradient, before their update,
//   - for all rows in sh_lazy_catchup (before densification / eval / save).
// last[row] is the last optimizer step applied to the row (both sh0 and shN).
// Per-step constants live in tables indexed by step: tabs[0][t] = sh0
// step_size, tabs[1][t] = sh0 bias_correction2_sqrt, tabs[2]/[3] for shN.
// ---------------------------------------------------------------------------


// Adam moments may be stored as float (default) or as bfloat16 bits (uint16_t,
// opt-in): loads widen exactly; stores round stochastically with a
// deterministic hash of (element, step, stream), so the rounding is unbiased
// (bf16's 8-bit mantissa cannot represent beta2 = 0.999 decay steps with
// round-to-nearest) and a replay produces the same bits.
__device__ __forceinline__ float st_ld(const float *a, const int64_t i) { return a[i]; }
__device__ __forceinline__ float st_ld(const uint16_t *a, const int64_t i)
{
    return __uint_as_float(static_cast<uint32_t>(a[i]) << 16);
}
__device__ __forceinline__ uint32_t sr_hash(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
__device__ __forceinline__ void st_st(float *a, const int64_t i, const float x, const uint32_t, const uint32_t) { a[i] = x; }
__device__ __forceinline__ void st_st(uint16_t *a, const int64_t i, const float x, const uint32_t step, const uint32_t salt)
{
    const uint32_t r = sr_hash(static_cast<uint32_t>(i) * 0x9e3779b1u ^ sr_hash(step * 2u + salt));
    a[i]             = static_cast<uint16_t>((__float_as_uint(x) + (r & 0xffffu)) >> 16);
}

struct LazyAdamConsts
{
    const float *step_size; // [T] indexed by step
    const float *bc2_sqrt;  // [T]
    float beta1, beta2, eps;
};

__device__ __forceinline__ void
lazy_adam_update(const float grad, float &p, float &m, float &v, const LazyAdamConsts &c, const int step)
{
    adam_elem(grad, p, m, v, c.beta1, c.beta2, c.eps, c.step_size[step], c.bc2_sqrt[step]);
}

// Apply zero-gradient steps (from, to] in place. `zero` is a runtime 0.f so the
// arithmetic is identical to an eager step with a zero gradient.
__device__ __forceinline__ void lazy_adam_replay(
    float &p, float &m, float &v, const LazyAdamConsts &c, const int from, const int to, const float zero
)
{
    for(int s = from + 1; s <= to; ++s)
    {
        lazy_adam_update(zero, p, m, v, c, s);
    }
}

// Replay only the moments (they do not depend on p): bitwise equal to the m, v
// produced by lazy_adam_replay.
__device__ __forceinline__ void
lazy_adam_replay_mv(float &m, float &v, const LazyAdamConsts &c, const int from, const int to, const float zero)
{
    float p = 0.f;
    for(int s = from + 1; s <= to; ++s)
    {
        lazy_adam_update(zero, p, m, v, c, s);
    }
}

// Both lazy kernels: a block owns rows_per_block consecutive rows (D threads
// per row in the per-row phases). Rows' shN slabs are read with coalesced
// sweeps, caught up, and staged in shared memory for the per-row math.

template<int DEGREE, typename S>
__device__ __forceinline__ void sh_colors_lazy_fwd_kernel(
    const uint32_t BC,
    const uint32_t N,
    const uint32_t K,
    const uint32_t D,
    const uint32_t rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const bool *__restrict__ mask, // [BC, N] rows needed this step (superset of visible)
    const float *__restrict__ sh0,
    const S *__restrict__ sh0_m,
    const S *__restrict__ sh0_v,
    const float *__restrict__ shN,
    const S *__restrict__ shN_m,
    const S *__restrict__ shN_v,
    const int32_t *__restrict__ last,
    const int step, // the step being taken; parameters are current as of step - 1
    const LazyAdamConsts c0,
    const LazyAdamConsts cN,
    const float zero,
    float *__restrict__ colors // [BC, N, D]
)
{
    extern __shared__ float lazy_fwd_smem[];
    float *p_slab = lazy_fwd_smem;                                             // [rows_per_block * K * D]
    int *needed   = reinterpret_cast<int *>(p_slab + rows_per_block * K * D);  // [rows_per_block]
    int *row_from = needed + rows_per_block;                                   // [rows_per_block]

    const uint32_t tid      = threadIdx.x;
    const int64_t row_begin = static_cast<int64_t>(blockIdx.x) * rows_per_block;
    const uint32_t rows     = static_cast<uint32_t>(N - row_begin < rows_per_block ? N - row_begin : rows_per_block);
    const uint32_t local    = tid / D;
    const uint32_t c        = tid % D;
    const int64_t row       = row_begin + local;
    const int to            = step - 1;

    if(tid < rows)
    {
        bool any = false;
        for(uint32_t image_id = 0; image_id < BC; ++image_id)
        {
            any |= mask[static_cast<int64_t>(image_id) * N + row_begin + tid];
        }
        needed[tid]   = any;
        row_from[tid] = last[row_begin + tid];
    }
    __syncthreads();

    if constexpr(DEGREE > 0)
    {
        const uint32_t KD   = K * D;
        const uint32_t slab = rows * KD;
        const int64_t base  = row_begin * KD;
        for(uint32_t e = tid; e < slab; e += blockDim.x)
        {
            const uint32_t lr = e / KD;
            if(!needed[lr])
            {
                continue;
            }
            const int64_t i = base + e;
            float p         = shN[i];
            if(row_from[lr] < to)
            {
                float m = st_ld(shN_m, i), v = st_ld(shN_v, i);
                lazy_adam_replay(p, m, v, cN, row_from[lr], to, zero);
            }
            p_slab[e] = p;
        }
        __syncthreads();
    }

    if(local >= rows)
    {
        return;
    }
    float s0 = 0.f;
    if(needed[local])
    {
        s0 = sh0[row * D + c];
        if(row_from[local] < to)
        {
            float m = st_ld(sh0_m, row * D + c), v = st_ld(sh0_v, row * D + c);
            lazy_adam_replay(s0, m, v, c0, row_from[local], to, zero);
        }
    }
    for(uint32_t image_id = 0; image_id < BC; ++image_id)
    {
        const int64_t output_id = static_cast<int64_t>(image_id) * N + row;
        if(!mask[output_id])
        {
            colors[output_id * D + c] = 0.f; // never rasterized
            continue;
        }
        float l1[SH_FUSED_MAX_D];
        l1[c] = 0.f;
        if constexpr(DEGREE > 0)
        {
            const vec3 dir = view_direction_from_camera_data(means + row * 3, viewmats, nullptr, image_id);
            sh_l1_plus_coeffs_to_color_fast<float>(DEGREE, D, c, dir, p_slab + local * K * D, l1);
        }
        const float x             = (s0 * SH_L0_C0 + l1[c]) + 0.5f;
        colors[output_id * D + c] = x < 0.f ? 0.f : x;
    }
}

template<int DEGREE, typename S>
__device__ __forceinline__ void sh_colors_lazy_bwd_adam_kernel(
    const uint32_t BC,
    const uint32_t N,
    const uint32_t K,
    const uint32_t D,
    const uint32_t rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ v_colors, // [BC, N, D], rows vcs apart
    const int64_t vcs,
    float *__restrict__ sh0,
    S *__restrict__ sh0_m,
    S *__restrict__ sh0_v,
    float *__restrict__ shN,
    S *__restrict__ shN_m,
    S *__restrict__ shN_v,
    int32_t *__restrict__ last,
    const int step,
    const LazyAdamConsts c0,
    const LazyAdamConsts cN,
    const float zero,
    float *__restrict__ v_means // [N, 3] or nullptr
)
{
    extern __shared__ float lazy_smem[];
    const uint32_t KD = K * D;
    float *p_slab     = lazy_smem;                                                 // caught-up shN, by active slot
    float *grad_slab  = p_slab + rows_per_block * KD;                              // shN gradient, by active slot
    int *active       = reinterpret_cast<int *>(grad_slab + rows_per_block * KD); // [rows_per_block] flags
    int *active_list  = active + rows_per_block;                                   // [rows_per_block] local rows
    int *row_from     = active_list + rows_per_block;                              // [rows_per_block] by slot
    int *n_active_sm  = row_from + rows_per_block;                                 // [1 + warps] counters

    const uint32_t tid      = threadIdx.x;
    // Row sweeps use whole warps only (lanes stride along a row); blockDim.x
    // need not be a multiple of 32.
    const uint32_t lane = tid % 32, warp_id = tid / 32;
    const int64_t row_begin = static_cast<int64_t>(blockIdx.x) * rows_per_block;
    const uint32_t rows     = static_cast<uint32_t>(N - row_begin < rows_per_block ? N - row_begin : rows_per_block);
    const int to            = step - 1;

    if(tid < rows_per_block)
    {
        active[tid] = 0;
    }
    __syncthreads();
    // A row is updated this step iff any of its color gradients is nonzero;
    // otherwise its (zero-gradient) update is deferred. Coalesced over the
    // block's [rows, D] gradient slab.
    for(uint32_t e = tid; e < rows * D; e += blockDim.x)
    {
        bool any = false;
        for(uint32_t image_id = 0; image_id < BC; ++image_id)
        {
            any |= v_colors[(static_cast<int64_t>(image_id) * N + row_begin + e / D) * vcs + e % D] != 0.f;
        }
        if(any)
        {
            active[e / D] = 1;
        }
    }
    __syncthreads();
    // Compact the active rows of this block (order preserved).
    if(warp_id == 0)
    {
        int count = 0;
        for(uint32_t base_row = 0; base_row < rows; base_row += 32)
        {
            const uint32_t r   = base_row + lane;
            const bool f       = r < rows && active[r];
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if(f)
            {
                const int slot     = count + __popc(bal & ((1u << lane) - 1u));
                active_list[slot]  = static_cast<int>(r);
                row_from[slot]     = last[row_begin + r];
            }
            count += __popc(bal);
        }
        if(lane == 0)
        {
            n_active_sm[0] = count;
        }
    }
    __syncthreads();
    const int n_active = n_active_sm[0];
    if(n_active == 0)
    {
        return;
    }

    // Stage caught-up shN of the active rows. Flat sweep over the compacted
    // [n_active, KD] slab: element e = tid + u * blockDim.x, all loads of a
    // thread issued before any replay. The caught-up moments of the first
    // LAZY_REG_U elements per thread stay in registers for the final update
    // (same thread, same elements); the rest are re-read and replayed there.
    const uint32_t total = static_cast<uint32_t>(n_active) * KD;
    constexpr int LAZY_REG_U = 8;
    float m_reg[LAZY_REG_U], v_reg[LAZY_REG_U];
    {
        float p_reg[LAZY_REG_U];
        int from_reg[LAZY_REG_U];
#pragma unroll
        for(int u = 0; u < LAZY_REG_U; ++u)
        {
            const uint32_t e = tid + u * blockDim.x;
            if(e < total)
            {
                const uint32_t a = e / KD;
                const int64_t gi = (row_begin + active_list[a]) * KD + (e - a * KD);
                from_reg[u]      = row_from[a];
                p_reg[u]         = shN[gi];
                m_reg[u]         = st_ld(shN_m, gi);
                v_reg[u]         = st_ld(shN_v, gi);
            }
        }
#pragma unroll
        for(int u = 0; u < LAZY_REG_U; ++u)
        {
            const uint32_t e = tid + u * blockDim.x;
            if(e < total)
            {
                lazy_adam_replay(p_reg[u], m_reg[u], v_reg[u], cN, from_reg[u], to, zero);
                p_slab[e] = p_reg[u];
            }
        }
        for(uint32_t e = tid + LAZY_REG_U * blockDim.x; e < total; e += blockDim.x)
        {
            const uint32_t a = e / KD;
            const int64_t gi = (row_begin + active_list[a]) * KD + (e - a * KD);
            const int from   = row_from[a];
            float p          = shN[gi];
            if(from < to)
            {
                float m = st_ld(shN_m, gi), v = st_ld(shN_v, gi);
                lazy_adam_replay(p, m, v, cN, from, to, zero);
            }
            p_slab[e] = p;
        }
    }
    __syncthreads();

    // Per (active row, channel) gradient math on contiguous threads.
    if(tid < static_cast<uint32_t>(n_active) * D)
    {
        const int a          = tid / D;
        const uint32_t c     = tid % D;
        const int64_t row    = row_begin + active_list[a];
        const int from       = row_from[a];
        constexpr int MAX_K  = (DEGREE + 1) * (DEGREE + 1) - 1;
        float acc[MAX_K > 0 ? MAX_K : 1];
#pragma unroll
        for(int k = 0; k < (MAX_K > 0 ? MAX_K : 1); ++k)
        {
            acc[k] = 0.f;
        }
        float s0 = sh0[row * D + c], s0_m = st_ld(sh0_m, row * D + c), s0_v = st_ld(sh0_v, row * D + c);
        lazy_adam_replay(s0, s0_m, s0_v, c0, from, to, zero);
        const float *ce = p_slab + a * KD;
        float v_sh0     = 0.f;
        for(uint32_t image_id = 0; image_id < BC; ++image_id)
        {
            const int64_t output_id = static_cast<int64_t>(image_id) * N + row;
            vec3 v_dir              = {0.f, 0.f, 0.f};
            float vc                = v_colors[output_id * vcs + c];
            if(vc != 0.f)
            {
                const vec3 dir = view_direction_from_camera_data(means + row * 3, viewmats, nullptr, image_id);
                float l1[SH_FUSED_MAX_D];
                l1[c] = 0.f;
                if constexpr(DEGREE > 0)
                {
                    sh_l1_plus_coeffs_to_color_fast<float>(DEGREE, D, c, dir, ce, l1);
                }
                const float x = (s0 * SH_L0_C0 + l1[c]) + 0.5f;
                if(!(x > 0.f)) // torch clamp_min backward
                {
                    vc = 0.f;
                }
                v_sh0 += vc * SH_L0_C0;
                if constexpr(DEGREE > 0)
                {
                    if(vc != 0.f)
                    {
                        float vloc[SH_FUSED_MAX_D];
                        vloc[c] = vc;
                        sh_l1_plus_coeffs_to_color_fast_vjp<float>(
                            DEGREE, D, c, dir, ce, vloc, acc, v_means == nullptr ? nullptr : &v_dir
                        );
                    }
                }
            }
            if(v_means != nullptr && reduce_view_direction_channels(row, v_dir))
            {
                float *v_mean = v_means + row * 3;
                gpuAtomicAdd(v_mean, v_dir.x);
                gpuAtomicAdd(v_mean + 1, v_dir.y);
                gpuAtomicAdd(v_mean + 2, v_dir.z);
            }
        }
#pragma unroll
        for(int k = 0; k < MAX_K; ++k)
        {
            if(static_cast<uint32_t>(k) < K)
                grad_slab[a * KD + k * D + c] = acc[k];
        }
        for(uint32_t k = MAX_K; k < K; ++k)
        {
            grad_slab[a * KD + k * D + c] = 0.f;
        }
        lazy_adam_update(v_sh0, s0, s0_m, s0_v, c0, step);
        sh0[row * D + c]   = s0;
        st_st(sh0_m, row * D + c, s0_m, step, 0u);
        st_st(sh0_v, row * D + c, s0_v, step, 1u);
    }
    __syncthreads();

    // shN update of the active rows, same flat element mapping as the staging
    // sweep: p comes caught-up from shared memory, the moments from registers
    // (or re-read and replayed beyond the register-cached elements).
#pragma unroll
    for(int u = 0; u < LAZY_REG_U; ++u)
    {
        const uint32_t e = tid + u * blockDim.x;
        if(e < total)
        {
            const uint32_t a = e / KD;
            const int64_t gi = (row_begin + active_list[a]) * KD + (e - a * KD);
            float p = p_slab[e], m = m_reg[u], v = v_reg[u];
            lazy_adam_update(grad_slab[e], p, m, v, cN, step);
            shN[gi] = p;
            st_st(shN_m, gi, m, step, 2u);
            st_st(shN_v, gi, v, step, 3u);
        }
    }
    for(uint32_t e = tid + LAZY_REG_U * blockDim.x; e < total; e += blockDim.x)
    {
        const uint32_t a = e / KD;
        const int64_t gi = (row_begin + active_list[a]) * KD + (e - a * KD);
        float p = p_slab[e], m = st_ld(shN_m, gi), v = st_ld(shN_v, gi);
        lazy_adam_replay_mv(m, v, cN, row_from[a], to, zero);
        lazy_adam_update(grad_slab[e], p, m, v, cN, step);
        shN[gi] = p;
        st_st(shN_m, gi, m, step, 2u);
        st_st(shN_v, gi, v, step, 3u);
    }
    if(tid < static_cast<uint32_t>(n_active))
    {
        last[row_begin + active_list[tid]] = step;
    }
}

// Replay all deferred steps up to and including `step` for every row.
template<typename S>
__device__ __forceinline__ void sh_lazy_catchup_kernel(
    const int64_t n_elems, // N * KD
    const uint32_t KD,
    float *__restrict__ p,
    S *__restrict__ m,
    S *__restrict__ v,
    const uint32_t salt,
    const int32_t *__restrict__ last,
    const int step,
    const LazyAdamConsts consts,
    const float zero
)
{
    const int64_t i = cg::this_grid().thread_rank();
    if(i >= n_elems)
    {
        return;
    }
    const int from = last[i / KD];
    if(from >= step)
    {
        return;
    }
    float pp = p[i], mm = st_ld(m, i), vv = st_ld(v, i);
    lazy_adam_replay(pp, mm, vv, consts, from, step, zero);
    p[i] = pp;
    st_st(m, i, mm, step, salt);
    st_st(v, i, vv, step, salt + 1u);
}

} // namespace gsplat

// ---------------------------------------------------------------------------
// extern "C" entry points (camelSplat). Dense, B = C = 1 for the composable
// kernels, float32. Masks are uint8 (0 / 1) arrays. Moments of the lazy
// kernels are float32 (_f32) or bfloat16 bit patterns stored as uint16 (_bf16).
// ---------------------------------------------------------------------------
extern "C" __global__ void cs_sh_l1plus_fwd(
    const int N,
    const int K,
    const int D,
    const int degrees_to_use,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ coeffs,
    const unsigned char *__restrict__ masks,
    float *__restrict__ colors
)
{
    gsplat::spherical_harmonics_l1_plus_fwd_kernel<float, float>(
        0, N, 1, 1, N, K, D, degrees_to_use, means, viewmats, nullptr, coeffs,
        reinterpret_cast<const bool *>(masks), nullptr, nullptr, nullptr, colors
    );
}

extern "C" __global__ void cs_sh_l1plus_bwd_d0(
    const int N,
    const int K,
    const int D,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ coeffs,
    const unsigned char *__restrict__ masks,
    const float *__restrict__ v_colors,
    float *__restrict__ v_coeffs,
    float *__restrict__ v_means,
    float *__restrict__ v_viewdirs
)
{
    gsplat::spherical_harmonics_l1_plus_bwd_kernel<float, float, 0>(
        0, N, 1, 1, N, K, D, means, viewmats, nullptr, coeffs, reinterpret_cast<const bool *>(masks), nullptr,
        nullptr, nullptr, v_colors, v_coeffs, v_means, v_viewdirs
    );
}

extern "C" __global__ void cs_sh_l1plus_bwd_d1(
    const int N,
    const int K,
    const int D,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ coeffs,
    const unsigned char *__restrict__ masks,
    const float *__restrict__ v_colors,
    float *__restrict__ v_coeffs,
    float *__restrict__ v_means,
    float *__restrict__ v_viewdirs
)
{
    gsplat::spherical_harmonics_l1_plus_bwd_kernel<float, float, 1>(
        0, N, 1, 1, N, K, D, means, viewmats, nullptr, coeffs, reinterpret_cast<const bool *>(masks), nullptr,
        nullptr, nullptr, v_colors, v_coeffs, v_means, v_viewdirs
    );
}

extern "C" __global__ void cs_sh_l1plus_bwd_d2(
    const int N,
    const int K,
    const int D,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ coeffs,
    const unsigned char *__restrict__ masks,
    const float *__restrict__ v_colors,
    float *__restrict__ v_coeffs,
    float *__restrict__ v_means,
    float *__restrict__ v_viewdirs
)
{
    gsplat::spherical_harmonics_l1_plus_bwd_kernel<float, float, 2>(
        0, N, 1, 1, N, K, D, means, viewmats, nullptr, coeffs, reinterpret_cast<const bool *>(masks), nullptr,
        nullptr, nullptr, v_colors, v_coeffs, v_means, v_viewdirs
    );
}

extern "C" __global__ void cs_sh_l1plus_bwd_d3(
    const int N,
    const int K,
    const int D,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ coeffs,
    const unsigned char *__restrict__ masks,
    const float *__restrict__ v_colors,
    float *__restrict__ v_coeffs,
    float *__restrict__ v_means,
    float *__restrict__ v_viewdirs
)
{
    gsplat::spherical_harmonics_l1_plus_bwd_kernel<float, float, 3>(
        0, N, 1, 1, N, K, D, means, viewmats, nullptr, coeffs, reinterpret_cast<const bool *>(masks), nullptr,
        nullptr, nullptr, v_colors, v_coeffs, v_means, v_viewdirs
    );
}

extern "C" __global__ void cs_sh_l1plus_bwd_d4(
    const int N,
    const int K,
    const int D,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ coeffs,
    const unsigned char *__restrict__ masks,
    const float *__restrict__ v_colors,
    float *__restrict__ v_coeffs,
    float *__restrict__ v_means,
    float *__restrict__ v_viewdirs
)
{
    gsplat::spherical_harmonics_l1_plus_bwd_kernel<float, float, 4>(
        0, N, 1, 1, N, K, D, means, viewmats, nullptr, coeffs, reinterpret_cast<const bool *>(masks), nullptr,
        nullptr, nullptr, v_colors, v_coeffs, v_means, v_viewdirs
    );
}

extern "C" __global__ void cs_sh_colors_lazy_fwd_d0_f32(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const unsigned char *__restrict__ mask,
    const float *__restrict__ sh0,
    const float *__restrict__ sh0_m,
    const float *__restrict__ sh0_v,
    const float *__restrict__ shN,
    const float *__restrict__ shN_m,
    const float *__restrict__ shN_v,
    const int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ colors
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_fwd_kernel<0, float>(
        BC, N, K, D, rows_per_block, means, viewmats, reinterpret_cast<const bool *>(mask), sh0,
        reinterpret_cast<const float *>(sh0_m), reinterpret_cast<const float *>(sh0_v), shN,
        reinterpret_cast<const float *>(shN_m), reinterpret_cast<const float *>(shN_v), last, step, c0, cN, zero, colors
    );
}

extern "C" __global__ void cs_sh_colors_lazy_fwd_d1_f32(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const unsigned char *__restrict__ mask,
    const float *__restrict__ sh0,
    const float *__restrict__ sh0_m,
    const float *__restrict__ sh0_v,
    const float *__restrict__ shN,
    const float *__restrict__ shN_m,
    const float *__restrict__ shN_v,
    const int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ colors
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_fwd_kernel<1, float>(
        BC, N, K, D, rows_per_block, means, viewmats, reinterpret_cast<const bool *>(mask), sh0,
        reinterpret_cast<const float *>(sh0_m), reinterpret_cast<const float *>(sh0_v), shN,
        reinterpret_cast<const float *>(shN_m), reinterpret_cast<const float *>(shN_v), last, step, c0, cN, zero, colors
    );
}

extern "C" __global__ void cs_sh_colors_lazy_fwd_d2_f32(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const unsigned char *__restrict__ mask,
    const float *__restrict__ sh0,
    const float *__restrict__ sh0_m,
    const float *__restrict__ sh0_v,
    const float *__restrict__ shN,
    const float *__restrict__ shN_m,
    const float *__restrict__ shN_v,
    const int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ colors
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_fwd_kernel<2, float>(
        BC, N, K, D, rows_per_block, means, viewmats, reinterpret_cast<const bool *>(mask), sh0,
        reinterpret_cast<const float *>(sh0_m), reinterpret_cast<const float *>(sh0_v), shN,
        reinterpret_cast<const float *>(shN_m), reinterpret_cast<const float *>(shN_v), last, step, c0, cN, zero, colors
    );
}

extern "C" __global__ void cs_sh_colors_lazy_fwd_d3_f32(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const unsigned char *__restrict__ mask,
    const float *__restrict__ sh0,
    const float *__restrict__ sh0_m,
    const float *__restrict__ sh0_v,
    const float *__restrict__ shN,
    const float *__restrict__ shN_m,
    const float *__restrict__ shN_v,
    const int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ colors
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_fwd_kernel<3, float>(
        BC, N, K, D, rows_per_block, means, viewmats, reinterpret_cast<const bool *>(mask), sh0,
        reinterpret_cast<const float *>(sh0_m), reinterpret_cast<const float *>(sh0_v), shN,
        reinterpret_cast<const float *>(shN_m), reinterpret_cast<const float *>(shN_v), last, step, c0, cN, zero, colors
    );
}

extern "C" __global__ void cs_sh_colors_lazy_bwd_adam_d0_f32(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ v_colors,
    const long long vcs,
    float *__restrict__ sh0,
    float *__restrict__ sh0_m,
    float *__restrict__ sh0_v,
    float *__restrict__ shN,
    float *__restrict__ shN_m,
    float *__restrict__ shN_v,
    int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ v_means
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_bwd_adam_kernel<0, float>(
        BC, N, K, D, rows_per_block, means, viewmats, v_colors, vcs, sh0, reinterpret_cast<float *>(sh0_m),
        reinterpret_cast<float *>(sh0_v), shN, reinterpret_cast<float *>(shN_m), reinterpret_cast<float *>(shN_v), last,
        step, c0, cN, zero, v_means
    );
}

extern "C" __global__ void cs_sh_colors_lazy_bwd_adam_d1_f32(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ v_colors,
    const long long vcs,
    float *__restrict__ sh0,
    float *__restrict__ sh0_m,
    float *__restrict__ sh0_v,
    float *__restrict__ shN,
    float *__restrict__ shN_m,
    float *__restrict__ shN_v,
    int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ v_means
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_bwd_adam_kernel<1, float>(
        BC, N, K, D, rows_per_block, means, viewmats, v_colors, vcs, sh0, reinterpret_cast<float *>(sh0_m),
        reinterpret_cast<float *>(sh0_v), shN, reinterpret_cast<float *>(shN_m), reinterpret_cast<float *>(shN_v), last,
        step, c0, cN, zero, v_means
    );
}

extern "C" __global__ void cs_sh_colors_lazy_bwd_adam_d2_f32(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ v_colors,
    const long long vcs,
    float *__restrict__ sh0,
    float *__restrict__ sh0_m,
    float *__restrict__ sh0_v,
    float *__restrict__ shN,
    float *__restrict__ shN_m,
    float *__restrict__ shN_v,
    int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ v_means
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_bwd_adam_kernel<2, float>(
        BC, N, K, D, rows_per_block, means, viewmats, v_colors, vcs, sh0, reinterpret_cast<float *>(sh0_m),
        reinterpret_cast<float *>(sh0_v), shN, reinterpret_cast<float *>(shN_m), reinterpret_cast<float *>(shN_v), last,
        step, c0, cN, zero, v_means
    );
}

extern "C" __global__ void cs_sh_colors_lazy_bwd_adam_d3_f32(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ v_colors,
    const long long vcs,
    float *__restrict__ sh0,
    float *__restrict__ sh0_m,
    float *__restrict__ sh0_v,
    float *__restrict__ shN,
    float *__restrict__ shN_m,
    float *__restrict__ shN_v,
    int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ v_means
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_bwd_adam_kernel<3, float>(
        BC, N, K, D, rows_per_block, means, viewmats, v_colors, vcs, sh0, reinterpret_cast<float *>(sh0_m),
        reinterpret_cast<float *>(sh0_v), shN, reinterpret_cast<float *>(shN_m), reinterpret_cast<float *>(shN_v), last,
        step, c0, cN, zero, v_means
    );
}

extern "C" __global__ void cs_sh_lazy_catchup_f32(
    const long long n_elems,
    const int KD,
    float *__restrict__ p,
    float *__restrict__ m,
    float *__restrict__ v,
    const int salt,
    const int *__restrict__ last,
    const int step,
    const float *__restrict__ c_step_size, const float *__restrict__ c_bc2_sqrt, const float c_beta1, const float c_beta2, const float c_eps,
    const float zero
)
{
    const gsplat::LazyAdamConsts consts{c_step_size, c_bc2_sqrt, c_beta1, c_beta2, c_eps};
    gsplat::sh_lazy_catchup_kernel<float>(
        n_elems, KD, p, reinterpret_cast<float *>(m), reinterpret_cast<float *>(v), static_cast<uint32_t>(salt), last,
        step, consts, zero
    );
}

extern "C" __global__ void cs_sh_colors_lazy_fwd_d0_bf16(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const unsigned char *__restrict__ mask,
    const float *__restrict__ sh0,
    const unsigned short *__restrict__ sh0_m,
    const unsigned short *__restrict__ sh0_v,
    const float *__restrict__ shN,
    const unsigned short *__restrict__ shN_m,
    const unsigned short *__restrict__ shN_v,
    const int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ colors
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_fwd_kernel<0, uint16_t>(
        BC, N, K, D, rows_per_block, means, viewmats, reinterpret_cast<const bool *>(mask), sh0,
        reinterpret_cast<const uint16_t *>(sh0_m), reinterpret_cast<const uint16_t *>(sh0_v), shN,
        reinterpret_cast<const uint16_t *>(shN_m), reinterpret_cast<const uint16_t *>(shN_v), last, step, c0, cN, zero, colors
    );
}

extern "C" __global__ void cs_sh_colors_lazy_fwd_d1_bf16(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const unsigned char *__restrict__ mask,
    const float *__restrict__ sh0,
    const unsigned short *__restrict__ sh0_m,
    const unsigned short *__restrict__ sh0_v,
    const float *__restrict__ shN,
    const unsigned short *__restrict__ shN_m,
    const unsigned short *__restrict__ shN_v,
    const int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ colors
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_fwd_kernel<1, uint16_t>(
        BC, N, K, D, rows_per_block, means, viewmats, reinterpret_cast<const bool *>(mask), sh0,
        reinterpret_cast<const uint16_t *>(sh0_m), reinterpret_cast<const uint16_t *>(sh0_v), shN,
        reinterpret_cast<const uint16_t *>(shN_m), reinterpret_cast<const uint16_t *>(shN_v), last, step, c0, cN, zero, colors
    );
}

extern "C" __global__ void cs_sh_colors_lazy_fwd_d2_bf16(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const unsigned char *__restrict__ mask,
    const float *__restrict__ sh0,
    const unsigned short *__restrict__ sh0_m,
    const unsigned short *__restrict__ sh0_v,
    const float *__restrict__ shN,
    const unsigned short *__restrict__ shN_m,
    const unsigned short *__restrict__ shN_v,
    const int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ colors
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_fwd_kernel<2, uint16_t>(
        BC, N, K, D, rows_per_block, means, viewmats, reinterpret_cast<const bool *>(mask), sh0,
        reinterpret_cast<const uint16_t *>(sh0_m), reinterpret_cast<const uint16_t *>(sh0_v), shN,
        reinterpret_cast<const uint16_t *>(shN_m), reinterpret_cast<const uint16_t *>(shN_v), last, step, c0, cN, zero, colors
    );
}

extern "C" __global__ void cs_sh_colors_lazy_fwd_d3_bf16(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const unsigned char *__restrict__ mask,
    const float *__restrict__ sh0,
    const unsigned short *__restrict__ sh0_m,
    const unsigned short *__restrict__ sh0_v,
    const float *__restrict__ shN,
    const unsigned short *__restrict__ shN_m,
    const unsigned short *__restrict__ shN_v,
    const int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ colors
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_fwd_kernel<3, uint16_t>(
        BC, N, K, D, rows_per_block, means, viewmats, reinterpret_cast<const bool *>(mask), sh0,
        reinterpret_cast<const uint16_t *>(sh0_m), reinterpret_cast<const uint16_t *>(sh0_v), shN,
        reinterpret_cast<const uint16_t *>(shN_m), reinterpret_cast<const uint16_t *>(shN_v), last, step, c0, cN, zero, colors
    );
}

extern "C" __global__ void cs_sh_colors_lazy_bwd_adam_d0_bf16(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ v_colors,
    const long long vcs,
    float *__restrict__ sh0,
    unsigned short *__restrict__ sh0_m,
    unsigned short *__restrict__ sh0_v,
    float *__restrict__ shN,
    unsigned short *__restrict__ shN_m,
    unsigned short *__restrict__ shN_v,
    int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ v_means
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_bwd_adam_kernel<0, uint16_t>(
        BC, N, K, D, rows_per_block, means, viewmats, v_colors, vcs, sh0, reinterpret_cast<uint16_t *>(sh0_m),
        reinterpret_cast<uint16_t *>(sh0_v), shN, reinterpret_cast<uint16_t *>(shN_m), reinterpret_cast<uint16_t *>(shN_v), last,
        step, c0, cN, zero, v_means
    );
}

extern "C" __global__ void cs_sh_colors_lazy_bwd_adam_d1_bf16(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ v_colors,
    const long long vcs,
    float *__restrict__ sh0,
    unsigned short *__restrict__ sh0_m,
    unsigned short *__restrict__ sh0_v,
    float *__restrict__ shN,
    unsigned short *__restrict__ shN_m,
    unsigned short *__restrict__ shN_v,
    int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ v_means
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_bwd_adam_kernel<1, uint16_t>(
        BC, N, K, D, rows_per_block, means, viewmats, v_colors, vcs, sh0, reinterpret_cast<uint16_t *>(sh0_m),
        reinterpret_cast<uint16_t *>(sh0_v), shN, reinterpret_cast<uint16_t *>(shN_m), reinterpret_cast<uint16_t *>(shN_v), last,
        step, c0, cN, zero, v_means
    );
}

extern "C" __global__ void cs_sh_colors_lazy_bwd_adam_d2_bf16(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ v_colors,
    const long long vcs,
    float *__restrict__ sh0,
    unsigned short *__restrict__ sh0_m,
    unsigned short *__restrict__ sh0_v,
    float *__restrict__ shN,
    unsigned short *__restrict__ shN_m,
    unsigned short *__restrict__ shN_v,
    int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ v_means
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_bwd_adam_kernel<2, uint16_t>(
        BC, N, K, D, rows_per_block, means, viewmats, v_colors, vcs, sh0, reinterpret_cast<uint16_t *>(sh0_m),
        reinterpret_cast<uint16_t *>(sh0_v), shN, reinterpret_cast<uint16_t *>(shN_m), reinterpret_cast<uint16_t *>(shN_v), last,
        step, c0, cN, zero, v_means
    );
}

extern "C" __global__ void cs_sh_colors_lazy_bwd_adam_d3_bf16(
    const int BC,
    const int N,
    const int K,
    const int D,
    const int rows_per_block,
    const float *__restrict__ means,
    const float *__restrict__ viewmats,
    const float *__restrict__ v_colors,
    const long long vcs,
    float *__restrict__ sh0,
    unsigned short *__restrict__ sh0_m,
    unsigned short *__restrict__ sh0_v,
    float *__restrict__ shN,
    unsigned short *__restrict__ shN_m,
    unsigned short *__restrict__ shN_v,
    int *__restrict__ last,
    const int step,
    const float *__restrict__ c0_step_size, const float *__restrict__ c0_bc2_sqrt, const float c0_beta1, const float c0_beta2, const float c0_eps,
    const float *__restrict__ cN_step_size, const float *__restrict__ cN_bc2_sqrt, const float cN_beta1, const float cN_beta2, const float cN_eps,
    const float zero,
    float *__restrict__ v_means
)
{
    const gsplat::LazyAdamConsts c0{c0_step_size, c0_bc2_sqrt, c0_beta1, c0_beta2, c0_eps};
    const gsplat::LazyAdamConsts cN{cN_step_size, cN_bc2_sqrt, cN_beta1, cN_beta2, cN_eps};
    gsplat::sh_colors_lazy_bwd_adam_kernel<3, uint16_t>(
        BC, N, K, D, rows_per_block, means, viewmats, v_colors, vcs, sh0, reinterpret_cast<uint16_t *>(sh0_m),
        reinterpret_cast<uint16_t *>(sh0_v), shN, reinterpret_cast<uint16_t *>(shN_m), reinterpret_cast<uint16_t *>(shN_v), last,
        step, c0, cN, zero, v_means
    );
}

extern "C" __global__ void cs_sh_lazy_catchup_bf16(
    const long long n_elems,
    const int KD,
    float *__restrict__ p,
    unsigned short *__restrict__ m,
    unsigned short *__restrict__ v,
    const int salt,
    const int *__restrict__ last,
    const int step,
    const float *__restrict__ c_step_size, const float *__restrict__ c_bc2_sqrt, const float c_beta1, const float c_beta2, const float c_eps,
    const float zero
)
{
    const gsplat::LazyAdamConsts consts{c_step_size, c_bc2_sqrt, c_beta1, c_beta2, c_eps};
    gsplat::sh_lazy_catchup_kernel<uint16_t>(
        n_elems, KD, p, reinterpret_cast<uint16_t *>(m), reinterpret_cast<uint16_t *>(v), static_cast<uint32_t>(salt), last,
        step, consts, zero
    );
}
