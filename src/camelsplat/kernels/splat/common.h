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
// Adapted for camelSplat from fastforks/gsplat@cuda-kernels (gsplat/cuda/include/Common.h): torch/ATen includes, CHECK_*/DEVICE_GUARD/CUB_WRAPPER macros removed.

#pragma once

// Slim replacement for gsplat's Common.h: no torch / ATen / c10. Only the
// device-side typedefs, enums and constants are kept. glm comes from the include
// directory supplied at build time (build.toml: include = ["third_party/glm"]).
// The fork defines no GLM_FORCE_* macros, so none are carried over.

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <glm/gtc/type_ptr.hpp>
#include <glm/glm.hpp>

namespace gsplat
{
#ifdef __CUDACC__
#    define GSPLAT_HOST_DEVICE __host__ __device__
#else
#    define GSPLAT_HOST_DEVICE
#endif

using vec2   = glm::vec<2, float>;
using vec3   = glm::vec<3, float>;
using vec4   = glm::vec<4, float>;
using mat2   = glm::mat<2, 2, float>;
using mat3   = glm::mat<3, 3, float>;
using mat4   = glm::mat<4, 4, float>;
using mat3x2 = glm::mat<3, 2, float>;

enum CameraModelType
{
    PINHOLE = 0,
    ORTHO   = 1,
    FISHEYE = 2,
    FTHETA  = 3,
    LIDAR   = 4,
};

enum RendererConfig
{
    MIXED_BATCH    = 0,
    PARALLEL_BATCH = 1,
};

#define N_THREADS_PACKED 256

constexpr uint32_t kMaxCudaGridDimY = 65535;

#define ALPHA_THRESHOLD         (1.f / 255.f)
// GAUSSIAN_EXTEND determines where the gaussian is truncated in standard deviations."
#define GAUSSIAN_EXTEND         3.33f
// MAX_ALPHA and TRANSMITTANCE_THRESHOLD are chosen so that the equivalent of
// a maximal opacity Gaussian has to be rasterized twice to reach the threshold,
// i.e. TRANSMITTANCE_THRESHOLD = (1 - MAX_ALPHA)^2
#define MAX_ALPHA               0.99f
#define TRANSMITTANCE_THRESHOLD 1e-4f
#define MIN_COMPENSATION        0.005f
#define MIN_ONE_MINUS_ALPHA     1e-6f

// ---- camelSplat additions (replace ATen helpers used by the original device code) ----

// at::opmath_type<T> -> float (only float / uint16 bf16 storage is used here).
template <typename T> using opmath_type = float;

// at::gpuAtomicAdd (ATen/cuda/Atomic.cuh) -> plain atomicAdd on float.
__device__ __forceinline__ float gpuAtomicAdd(float *address, float val) { return atomicAdd(address, val); }
} // namespace gsplat
