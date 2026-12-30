// Copyright 2026 The camelSplat authors. SPDX-License-Identifier: Apache-2.0
//
// Which parts of a tile a splat reaches: original camelSplat code, for every rasteriser that works on tile lists.
// A tile's list holds every splat that touches the tile, most of which are small and touch a few pixels of it. Testing a splat against the tile's 8 x 4 pixel patches when it is staged lets a warp skip the patches it misses
// without looking at their pixels.

#pragma once

#define CS_PATCH_W 8
#define CS_PATCH_H 4
#define CS_PATCHES 8  // of a 16 x 16 tile, row by row

// Bit i: the ellipse `d S^-1 d <= 1` around (mx, my) may contain pixel centres of patch i of the tile at pixel
// (x0, y0). Two convex sets are apart if their projections on some axis are; tested are x, y and the ellipse's minor
// axis, along which a thin splat misses most patches. The ellipse's half-width along a unit vector n is sqrt(n S n).
__device__ __forceinline__ unsigned cs_ellipse_patches(
    const float mx, const float my, const float xx, const float xy, const float yy, const float x0, const float y0
) {
    const float half = 0.5f * (xx - yy), root = sqrtf(half * half + xy * xy);
    // the eigenvector of the smaller eigenvalue, from the better conditioned of the two expressions for it
    float nx = half > 0.0f ? -xy : half - root, ny = half > 0.0f ? half + root : xy;
    const float norm = nx * nx + ny * ny, scale = norm > 0.0f ? 1.0f / sqrtf(norm) : 0.0f;
    nx *= scale;
    ny *= scale;
    // The pixel centres of a patch span 7 x 3 around its middle; a hundredth of a pixel and of S for rounding.
    const float rx = 0.5f * (CS_PATCH_W - 1), ry = 0.5f * (CS_PATCH_H - 1), slack = 1.005f;
    const float ex = slack * sqrtf(xx) + rx + 0.01f, ey = slack * sqrtf(yy) + ry + 0.01f;
    const float width = sqrtf(fmaxf(nx * nx * xx + 2.0f * nx * ny * xy + ny * ny * yy, 1e-6f * (xx + yy)));
    const float en = slack * width + rx * fabsf(nx) + ry * fabsf(ny) + 0.01f;
    unsigned patches = 0;
#pragma unroll
    for (int i = 0; i < CS_PATCHES; ++i) {
        const float dx = x0 + (i % 2) * CS_PATCH_W + 0.5f * CS_PATCH_W - mx;
        const float dy = y0 + (i / 2) * CS_PATCH_H + 0.5f * CS_PATCH_H - my;
        if (fabsf(dx) <= ex && fabsf(dy) <= ey && fabsf(dx * nx + dy * ny) <= en) patches |= 1u << i;
    }
    return patches;
}

// The same for a projected Gaussian `o exp(-q / 2)`, q = a dx^2 + 2 b dx dy + c dy^2, seen where it is at least
// `alpha_min`: q <= 2 ln(o / alpha_min). Every patch if the conic is too thin to invert in float32.
__device__ __forceinline__ unsigned cs_gaussian_patches(
    const float mx, const float my, const float a, const float b, const float c, const float opacity,
    const float alpha_min, const float x0, const float y0
) {
    const float det = a * c - b * b;
    if (!(det > 1e-4f * a * c)) return (1u << CS_PATCHES) - 1u;
    const float t = 2.0f * __logf(opacity / alpha_min);
    if (!(t > 0.0f)) return 0u;
    const float s = t / det;
    return cs_ellipse_patches(mx, my, s * c, -s * b, s * a, x0, y0);
}
