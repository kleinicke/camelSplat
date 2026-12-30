// Copyright 2026 The camelSplat authors. SPDX-License-Identifier: Apache-2.0
//
// The noise of 3DGS-MCMC (Kheradmand et al. 2024, eq. 7-8) on the centres: original camelSplat code, written from the
// paper. `MCMCStrategy.perturb` is the same in plain PyTorch. The random numbers are a function of (seed, step,
// Gaussian) alone, from the counter-based generator Philox 4x32-10 (Salmon et al. 2011), so a run that resumes or
// repeats gets the same ones whatever the order of execution.

#pragma once

#include "quat.cuh"

__device__ __forceinline__ void cs_philox(unsigned int *c, unsigned int k0, unsigned int k1) {
#pragma unroll
    for (int round = 0; round < 10; ++round) {
        const unsigned int hi0 = __umulhi(0xD2511F53u, c[0]), lo0 = 0xD2511F53u * c[0];
        const unsigned int hi1 = __umulhi(0xCD9E8D57u, c[2]), lo1 = 0xCD9E8D57u * c[2];
        c[0] = hi1 ^ c[1] ^ k0;
        c[1] = lo1;
        c[2] = hi0 ^ c[3] ^ k1;
        c[3] = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
}

// Two normal samples from two random words (Box-Muller); 1 - u keeps the logarithm finite.
__device__ __forceinline__ void cs_normals(const unsigned int a, const unsigned int b, float *out) {
    const float u = (float)((a >> 8) + 1u) * 5.9604644775390625e-8f;  // (0, 1], 24 bits
    const float angle = (float)(b >> 8) * 5.9604644775390625e-8f * 6.283185307179586f;
    const float r = sqrtf(-2.0f * logf(u));
    out[0] = r * cosf(angle);
    out[1] = r * sinf(angle);
}

extern "C" __global__ void __launch_bounds__(256) cs_mcmc_noise(
    const int N,
    const long long seed,
    const int step,
    const float min_opacity,  // the noise fades above this opacity
    const float amount,       // noise_lr times the learning rate of the means
    const float *__restrict__ opacities,  // [N] logits
    const float *__restrict__ scales,     // [N, 3] logarithms
    const float *__restrict__ quats,      // [N, 4] w, x, y, z, any length
    float *__restrict__ means             // [N, 3] in place
) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= N) return;
    const float above = 100.0f * (1.0f / (1.0f + expf(-opacities[g])) - min_opacity);
    if (above > 30.0f) return;  // a gate below 1e-13 does not move a float: most Gaussians end here
    const float gate = amount / (1.0f + expf(above));

    unsigned int c[4] = {(unsigned int)g, (unsigned int)step, 0u, 0u};
    cs_philox(c, (unsigned int)seed, (unsigned int)((unsigned long long)seed >> 32));
    float z[4];
    cs_normals(c[0], c[1], z);
    cs_normals(c[2], c[3], z + 2);

    float q[4], axis[3][3];
    cs_unit_quat(quats, g, q);
    cs_quat_axes(q, axis[0], axis[1], axis[2]);
#pragma unroll
    for (int i = 0; i < 3; ++i) {  // R S S^T R^T z, axis by axis
        const float s = expf(scales[3 * (long long)g + i]);
        const float along = gate * s * s * (axis[i][0] * z[0] + axis[i][1] * z[1] + axis[i][2] * z[2]);
#pragma unroll
        for (int j = 0; j < 3; ++j) means[3 * (long long)g + j] += along * axis[i][j];
    }
}
