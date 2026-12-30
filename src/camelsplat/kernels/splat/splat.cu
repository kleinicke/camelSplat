// SPDX-License-Identifier: Apache-2.0
// Single translation unit for the camelSplat splat kernels (see build.toml).
// All device code is adapted from fastforks/gsplat@cuda-kernels (Apache-2.0),
// except ssim.cu: adapted from fastforks/fused-ssim@278f03a (MIT), and raster_wide.cu, mcmc.cu, quat.cuh and
// footprint.cuh: original camelSplat code.

#include "common.h"
#include "utils.cuh"
#include "projection.cu"
#include "sh_l1plus.cu"
#include "intersect.cu"
#include "raster.cu"
#include "raster_wide.cu"
#include "geometry_adam.cu"
#include "ssim.cu"
#include "mcmc.cu"
