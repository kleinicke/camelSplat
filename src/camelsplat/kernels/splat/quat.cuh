// Copyright 2026 The camelSplat authors. SPDX-License-Identifier: Apache-2.0
//
// Quaternions as the kernels read them: original camelSplat code.

#pragma once

// The unit quaternion (w, x, y, z) of Gaussian g; returns 1 / |q|.
__device__ __forceinline__ float cs_unit_quat(const float *__restrict__ quats, const int g, float *q) {
    const float *raw = quats + 4 * (long long)g;
    const float norm = sqrtf(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3]);
    const float inv = 1.0f / fmaxf(norm, 1e-12f);
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = raw[i] * inv;
    return inv;
}

// Columns of the rotation matrix of a unit quaternion.
__device__ __forceinline__ void cs_quat_axes(const float *q, float *x_axis, float *y_axis, float *z_axis) {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    x_axis[0] = 1.0f - 2.0f * (y * y + z * z);
    x_axis[1] = 2.0f * (x * y + w * z);
    x_axis[2] = 2.0f * (x * z - w * y);
    y_axis[0] = 2.0f * (x * y - w * z);
    y_axis[1] = 1.0f - 2.0f * (x * x + z * z);
    y_axis[2] = 2.0f * (y * z + w * x);
    z_axis[0] = 2.0f * (x * z + w * y);
    z_axis[1] = 2.0f * (y * z - w * x);
    z_axis[2] = 1.0f - 2.0f * (x * x + y * y);
}
