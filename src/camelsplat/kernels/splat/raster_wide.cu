// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The camelSplat authors.
//
// Rasterisation of 3D gaussians with more channels than a colour: colour, depth and what else a loss needs, blended
// with the same weights in one forward and one backward pass. The templates of raster.cu for 4 and 8 channels.
//
// Channels are plain values per gaussian ([N, C]); the host puts the colour into the first three and pads the rest
// with zeros.
//
// Launch: as the colour kernels.

extern "C" __global__ void __launch_bounds__(64) cs_raster_fwd_c4_t16(
    const int N,
    const long long n_isects,
    const float *__restrict__ means2d,     // [N, 2]
    const float *__restrict__ conics,      // [N, 3]
    const float *__restrict__ channels,    // [N, 4]
    const float *__restrict__ opacities,   // [N]
    const float *__restrict__ backgrounds, // [4] or nullptr
    const unsigned char *__restrict__ masks, // [tile_height, tile_width] or nullptr
    const int image_width,
    const int image_height,
    const int tile_width,
    const int tile_height,
    const long long *__restrict__ isect_offsets, // [tile_height * tile_width]
    const int *__restrict__ flatten_ids,         // [n_isects]
    float *__restrict__ render,        // [H, W, 4]
    float *__restrict__ render_alphas, // [H, W, 1]
    int *__restrict__ last_ids         // [H, W]
)
{
    gsplat::rasterize_to_pixels_3dgs_fwd_kernel<4, 16, 64>(
        N, n_isects, false, reinterpret_cast<const gsplat::vec2 *>(means2d),
        reinterpret_cast<const gsplat::vec3 *>(conics), channels, opacities, backgrounds,
        reinterpret_cast<const bool *>(masks), image_width, image_height, 1, tile_width, tile_height, 0,
        (const int64_t *)isect_offsets, flatten_ids, render, render_alphas, last_ids
    );
}

extern "C" __global__ void __launch_bounds__(64) cs_raster_fwd_c8_t16(
    const int N,
    const long long n_isects,
    const float *__restrict__ means2d,     // [N, 2]
    const float *__restrict__ conics,      // [N, 3]
    const float *__restrict__ channels,    // [N, 8]
    const float *__restrict__ opacities,   // [N]
    const float *__restrict__ backgrounds, // [8] or nullptr
    const unsigned char *__restrict__ masks, // [tile_height, tile_width] or nullptr
    const int image_width,
    const int image_height,
    const int tile_width,
    const int tile_height,
    const long long *__restrict__ isect_offsets, // [tile_height * tile_width]
    const int *__restrict__ flatten_ids,         // [n_isects]
    float *__restrict__ render,        // [H, W, 8]
    float *__restrict__ render_alphas, // [H, W, 1]
    int *__restrict__ last_ids         // [H, W]
)
{
    gsplat::rasterize_to_pixels_3dgs_fwd_kernel<8, 16, 64>(
        N, n_isects, false, reinterpret_cast<const gsplat::vec2 *>(means2d),
        reinterpret_cast<const gsplat::vec3 *>(conics), channels, opacities, backgrounds,
        reinterpret_cast<const bool *>(masks), image_width, image_height, 1, tile_width, tile_height, 0,
        (const int64_t *)isect_offsets, flatten_ids, render, render_alphas, last_ids
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c4_abs0(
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
    const float *__restrict__ v_render,        // [H, W, 4]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    float *__restrict__ out // [N, 10]
)
{
    gsplat::raster_bwd<4, false, false>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c4_abs1(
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
    const float *__restrict__ v_render,        // [H, W, 4]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    float *__restrict__ out // [N, 12]
)
{
    gsplat::raster_bwd<4, true, false>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c4_abs0_det(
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
    const float *__restrict__ v_render,        // [H, W, 4]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    long long *__restrict__ out, // [N, 10]
    const float det_scale
)
{
    gsplat::raster_bwd<4, false, true>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out, det_scale
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c4_abs1_det(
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
    const float *__restrict__ v_render,        // [H, W, 4]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    long long *__restrict__ out, // [N, 12]
    const float det_scale
)
{
    gsplat::raster_bwd<4, true, true>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out, det_scale
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c8_abs0(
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
    const float *__restrict__ v_render,        // [H, W, 8]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    float *__restrict__ out // [N, 14]
)
{
    gsplat::raster_bwd<8, false, false>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c8_abs1(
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
    const float *__restrict__ v_render,        // [H, W, 8]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    float *__restrict__ out // [N, 16]
)
{
    gsplat::raster_bwd<8, true, false>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c8_abs0_det(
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
    const float *__restrict__ v_render,        // [H, W, 8]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    long long *__restrict__ out, // [N, 14]
    const float det_scale
)
{
    gsplat::raster_bwd<8, false, true>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out, det_scale
    );
}

extern "C" __global__ void __launch_bounds__(256 / BWD_PPT, 8) cs_raster_bwd_c8_abs1_det(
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
    const float *__restrict__ v_render,        // [H, W, 8]
    const float *__restrict__ v_render_alphas, // [H, W, 1]
    long long *__restrict__ out, // [N, 16]
    const float det_scale
)
{
    gsplat::raster_bwd<8, true, true>(
        n_isects, means2d, conics, channels, opacities, backgrounds, masks, image_width, image_height, tile_width,
        tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, v_render, v_render_alphas, out, det_scale
    );
}
