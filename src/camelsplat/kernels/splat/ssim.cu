/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 Rahul Goel
 * SPDX-License-Identifier: MIT
 *
 * MIT License
 *
 * Copyright (c) 2024 Rahul Goel
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
// Adapted from fastforks/fused-ssim@278f03a (a fork of rahul-goel/fused-ssim, MIT): the kernels
// fusedssimCUDA and fusedssim_backwardCUDA of ssim.cu, reduced to the mean-SSIM + L1 path
// (the fork's fusedssim_sum / fusedssim_backward_mean with L1). Torch host code removed, extern "C"
// entry points added, the loss gradients are passed by value instead of as device scalars.

#pragma once

#include <cooperative_groups.h>

namespace ssim_cg = cooperative_groups;

// Separable 11-tap Gaussian, sigma 1.5, normalised.
__constant__ float c_ssim_gauss[11] = {
    0.001028380123898387f,
    0.0075987582094967365f,
    0.036000773310661316f,
    0.10936068743467331f,
    0.21300552785396576f,
    0.26601171493530273f,
    0.21300552785396576f,
    0.10936068743467331f,
    0.036000773310661316f,
    0.0075987582094967365f,
    0.001028380123898387f};

// Block (16 x 16 threads) and shared-memory tile dimensions.
#define SSIM_BLOCK_X 16
#define SSIM_BLOCK_Y 16
#define SSIM_HALO 5
#define SSIM_SHARED_X (SSIM_BLOCK_X + 2 * SSIM_HALO)
#define SSIM_SHARED_Y (SSIM_BLOCK_Y + 2 * SSIM_HALO)
// Partial results after the horizontal pass.
#define SSIM_CONV_X SSIM_BLOCK_X
#define SSIM_CONV_Y SSIM_SHARED_Y

// Element offset for NCHW, or for channels-last (NHWC memory, [B, H, W, CH]) when nhwc.
__device__ __forceinline__ int ssim_pix_index(int b, int c, int y, int x, int CH, int H, int W, bool nhwc)
{
    return nhwc ? ((b * H + y) * W + x) * CH + c : b * CH * H * W + c * H * W + y * W + x;
}

// Safe pixel fetch with zero padding.
__device__ __forceinline__ float ssim_get_pix(
    const float *img, int b, int c, int y, int x, int CH, int H, int W, bool nhwc)
{
    if(x < 0 || x >= W || y < 0 || y >= H)
    {
        return 0.0f;
    }
    return img[ssim_pix_index(b, c, y, x, CH, H, W, nhwc)];
}

// Forward: two-pass separable convolution of x, x^2, y, y^2, xy in shared memory, then the SSIM
// value per pixel. Accumulates sums[0] += sum of the SSIM map over the valid region (margin pad)
// and sums[1] += sum |img1 - img2| over the whole image (one atomicAdd per block and sum), and
// writes the three partial derivatives of the SSIM value (zero where the value is clamped to [-1, 1]).
extern "C" __global__ void cs_ssim_l1_fwd(
    const int H,
    const int W,
    const int CH,
    const float C1,
    const float C2,
    const float *__restrict__ img1,       // [B, H, W, CH] if nhwc else [B, CH, H, W]
    const float *__restrict__ img2,       // same layout
    float *__restrict__ dm_dmu1,          // [same layout as img1], nullable (no gradient wanted)
    float *__restrict__ dm_dsigma1_sq,    // same
    float *__restrict__ dm_dsigma12,      // same
    const int nhwc,                       // 1: channels-last memory, 0: channels-first
    float *__restrict__ sums,             // [2] float32, zeroed by the caller: (ssim_sum, l1_sum)
    const int pad)                        // valid-region margin: 5 for "valid", 0 for "same"
{
    auto block      = ssim_cg::this_thread_block();
    const int bIdx  = block.group_index().z; // batch index
    float local_sum = 0.f;
    float local_l1  = 0.f;
    const int pix_y = block.group_index().y * SSIM_BLOCK_Y + block.thread_index().y;
    const int pix_x = block.group_index().x * SSIM_BLOCK_X + block.thread_index().x;
    const bool is_nhwc = nhwc != 0;

    // Shared memory for the tile (img1, img2)
    __shared__ float sTile[SSIM_SHARED_Y][SSIM_SHARED_X][2];
    // After the horizontal pass: xconv[y][x] -> (sumX, sumX^2, sumY, sumY^2, sumXY)
    __shared__ float xconv[SSIM_CONV_Y][SSIM_CONV_X][5];

    // Each block processes one batch element; loop over channels.
    for(int c = 0; c < CH; ++c)
    {
        // 1) Load (img1, img2) tile + halo into shared memory
        {
            const int tileSize = SSIM_SHARED_Y * SSIM_SHARED_X;
            const int threads  = SSIM_BLOCK_X * SSIM_BLOCK_Y;
            const int steps    = (tileSize + threads - 1) / threads;

            const int tileStartY = block.group_index().y * SSIM_BLOCK_Y;
            const int tileStartX = block.group_index().x * SSIM_BLOCK_X;

            for(int s = 0; s < steps; ++s)
            {
                int tid = s * threads + block.thread_rank();
                if(tid < tileSize)
                {
                    int local_y = tid / SSIM_SHARED_X;
                    int local_x = tid % SSIM_SHARED_X;
                    int gy      = tileStartY + local_y - SSIM_HALO;
                    int gx      = tileStartX + local_x - SSIM_HALO;

                    float X = ssim_get_pix(img1, bIdx, c, gy, gx, CH, H, W, is_nhwc);
                    float Y = ssim_get_pix(img2, bIdx, c, gy, gx, CH, H, W, is_nhwc);

                    sTile[local_y][local_x][0] = X;
                    sTile[local_y][local_x][1] = Y;
                }
            }
        }
        block.sync();

        // 2) Horizontal convolution (11x1) in shared memory, symmetric pairs around the centre.
        {
            int ly = threadIdx.y;
            int lx = threadIdx.x + SSIM_HALO; // skip left halo

            float sumX = 0.f, sumX2 = 0.f, sumY = 0.f, sumY2 = 0.f, sumXY = 0.f;

#pragma unroll
            for(int d = 1; d <= SSIM_HALO; ++d)
            {
                float w      = c_ssim_gauss[SSIM_HALO - d];
                float Xleft  = sTile[ly][lx - d][0];
                float Yleft  = sTile[ly][lx - d][1];
                float Xright = sTile[ly][lx + d][0];
                float Yright = sTile[ly][lx + d][1];

                sumX += (Xleft + Xright) * w;
                sumX2 += ((Xleft * Xleft) + (Xright * Xright)) * w;
                sumY += (Yleft + Yright) * w;
                sumY2 += ((Yleft * Yleft) + (Yright * Yright)) * w;
                sumXY += ((Xleft * Yleft) + (Xright * Yright)) * w;
            }
            // center
            {
                float centerX = sTile[ly][lx][0];
                float centerY = sTile[ly][lx][1];
                float wc      = c_ssim_gauss[SSIM_HALO];
                sumX += centerX * wc;
                sumX2 += (centerX * centerX) * wc;
                sumY += centerY * wc;
                sumY2 += (centerY * centerY) * wc;
                sumXY += (centerX * centerY) * wc;
            }

            // Write out partial sums
            xconv[ly][threadIdx.x][0] = sumX;
            xconv[ly][threadIdx.x][1] = sumX2;
            xconv[ly][threadIdx.x][2] = sumY;
            xconv[ly][threadIdx.x][3] = sumY2;
            xconv[ly][threadIdx.x][4] = sumXY;

            // Second row of the (16 + 10)-row tile
            int ly2 = ly + SSIM_BLOCK_Y;
            if(ly2 < SSIM_CONV_Y)
            {
                sumX = 0.f;
                sumX2 = 0.f;
                sumY = 0.f;
                sumY2 = 0.f;
                sumXY = 0.f;

#pragma unroll
                for(int d = 1; d <= SSIM_HALO; ++d)
                {
                    float w      = c_ssim_gauss[SSIM_HALO - d];
                    float Xleft  = sTile[ly2][lx - d][0];
                    float Yleft  = sTile[ly2][lx - d][1];
                    float Xright = sTile[ly2][lx + d][0];
                    float Yright = sTile[ly2][lx + d][1];

                    sumX += (Xleft + Xright) * w;
                    sumX2 += ((Xleft * Xleft) + (Xright * Xright)) * w;
                    sumY += (Yleft + Yright) * w;
                    sumY2 += ((Yleft * Yleft) + (Yright * Yright)) * w;
                    sumXY += ((Xleft * Yleft) + (Xright * Yright)) * w;
                }
                // center
                {
                    float cx = sTile[ly2][lx][0];
                    float cy = sTile[ly2][lx][1];
                    float wc = c_ssim_gauss[SSIM_HALO];
                    sumX += cx * wc;
                    sumX2 += (cx * cx) * wc;
                    sumY += cy * wc;
                    sumY2 += (cy * cy) * wc;
                    sumXY += (cx * cy) * wc;
                }
                xconv[ly2][threadIdx.x][0] = sumX;
                xconv[ly2][threadIdx.x][1] = sumX2;
                xconv[ly2][threadIdx.x][2] = sumY;
                xconv[ly2][threadIdx.x][3] = sumY2;
                xconv[ly2][threadIdx.x][4] = sumXY;
            }
        }
        block.sync();

        // 3) Vertical convolution (1x11) + final SSIM
        {
            int ly = threadIdx.y + SSIM_HALO;
            int lx = threadIdx.x;

            float out0 = 0.f, out1 = 0.f, out2 = 0.f, out3 = 0.f, out4 = 0.f;

#pragma unroll
            for(int d = 1; d <= SSIM_HALO; ++d)
            {
                float w    = c_ssim_gauss[SSIM_HALO - d];
                float *top = xconv[ly - d][lx];
                float *bot = xconv[ly + d][lx];

                out0 += (top[0] + bot[0]) * w;
                out1 += (top[1] + bot[1]) * w;
                out2 += (top[2] + bot[2]) * w;
                out3 += (top[3] + bot[3]) * w;
                out4 += (top[4] + bot[4]) * w;
            }
            // center
            {
                float wC   = c_ssim_gauss[SSIM_HALO];
                float *ctr = xconv[ly][lx];
                out0 += ctr[0] * wC;
                out1 += ctr[1] * wC;
                out2 += ctr[2] * wC;
                out3 += ctr[3] * wC;
                out4 += ctr[4] * wC;
            }

            if(pix_x < W && pix_y < H)
            {
                float mu1    = out0;
                float mu2    = out2;
                float mu1_sq = mu1 * mu1;
                float mu2_sq = mu2 * mu2;

                float sigma1_sq = fmaxf(0.0f, out1 - mu1_sq);
                float sigma2_sq = fmaxf(0.0f, out3 - mu2_sq);
                float sigma12   = out4 - mu1 * mu2;

                float A  = mu1_sq + mu2_sq + C1;
                float B  = sigma1_sq + sigma2_sq + C2;
                float C_ = 2.f * mu1 * mu2 + C1;
                float D_ = 2.f * sigma12 + C2;

                float val    = (C_ * D_) / (A * B);
                bool clamped = (val < -1.0f || val > 1.0f);
                val          = fmaxf(-1.0f, fminf(1.0f, val));

                if(pix_y >= pad && pix_y < H - pad && pix_x >= pad && pix_x < W - pad)
                {
                    local_sum += val;
                }
                {
                    const float d = ssim_get_pix(img1, bIdx, c, pix_y, pix_x, CH, H, W, is_nhwc) -
                                    ssim_get_pix(img2, bIdx, c, pix_y, pix_x, CH, H, W, is_nhwc);
                    local_l1 += fabsf(d);
                }

                if(dm_dmu1)
                {
                    int global_idx = ssim_pix_index(bIdx, c, pix_y, pix_x, CH, H, W, is_nhwc);
                    // partial derivatives (zero if clamped)
                    float d_m_dmu1 = clamped ? 0.0f
                                             : ((mu2 * 2.f * D_) / (A * B) - (mu2 * 2.f * C_) / (A * B) -
                                                (mu1 * 2.f * C_ * D_) / (A * A * B) +
                                                (mu1 * 2.f * C_ * D_) / (A * B * B));
                    float d_m_dsigma1_sq = clamped ? 0.0f : (-C_ * D_) / (A * B * B);
                    float d_m_dsigma12   = clamped ? 0.0f : (2.f * C_) / (A * B);

                    dm_dmu1[global_idx]       = d_m_dmu1;
                    dm_dsigma1_sq[global_idx] = d_m_dsigma1_sq;
                    dm_dsigma12[global_idx]   = d_m_dsigma12;
                }
            }
        }
        // The next channel overwrites sTile / xconv.
        block.sync();
    }

    // Block reduction of the sums, one atomic per block and sum.
    {
        __shared__ float warp_sums[(SSIM_BLOCK_X * SSIM_BLOCK_Y + 31) / 32];
        __shared__ float warp_l1[(SSIM_BLOCK_X * SSIM_BLOCK_Y + 31) / 32];
        const int tid = block.thread_rank();
        for(int off = 16; off > 0; off >>= 1)
        {
            local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
            local_l1 += __shfl_down_sync(0xffffffffu, local_l1, off);
        }
        if((tid & 31) == 0)
        {
            warp_sums[tid >> 5] = local_sum;
            warp_l1[tid >> 5]   = local_l1;
        }
        block.sync();
        if(tid == 0)
        {
            float total = 0.f, total_l1 = 0.f;
            for(int w = 0; w < (SSIM_BLOCK_X * SSIM_BLOCK_Y + 31) / 32; ++w)
            {
                total += warp_sums[w];
                total_l1 += warp_l1[w];
            }
            atomicAdd(&sums[0], total);
            atomicAdd(&sums[1], total_l1);
        }
    }
}

// Backward: chain rule of the loss  g_l1 * mean|img1 - img2| + g_ssim * mean(SSIM)  w.r.t. img1.
// dL/dmap = g_ssim / ssim_count inside the valid region (margin pad), 0 outside; the three partial
// derivatives of the forward are multiplied by it, convolved (separable 11 taps, same two passes)
// and combined: dL_dimg1 = c0 + 2 * img1 * c1 + img2 * c2; then sign(img1 - img2) * (g_l1 / l1_count)
// is added.
extern "C" __global__ void cs_ssim_l1_bwd(
    const int H,
    const int W,
    const int CH,
    const float C1, // unused (kept for the fork's argument order)
    const float C2, // unused
    const float *__restrict__ img1,          // [B, H, W, CH] if nhwc else [B, CH, H, W]
    const float *__restrict__ img2,          // same layout
    const float *__restrict__ dm_dmu1,       // from cs_ssim_l1_fwd
    const float *__restrict__ dm_dsigma1_sq, // from cs_ssim_l1_fwd
    const float *__restrict__ dm_dsigma12,   // from cs_ssim_l1_fwd
    float *__restrict__ dL_dimg1,            // output, same layout as img1, fully written
    const int nhwc,
    const float g_ssim,      // dLoss / d(mean SSIM)
    const float ssim_count,  // B * CH * (H - 2 pad) * (W - 2 pad)
    const int pad,
    const float g_l1,        // dLoss / d(mean L1)
    const float l1_count)    // B * CH * H * W
{
    (void)C1;
    (void)C2;
    auto block         = ssim_cg::this_thread_block();
    const int pix_y    = block.group_index().y * SSIM_BLOCK_Y + block.thread_index().y;
    const int pix_x    = block.group_index().x * SSIM_BLOCK_X + block.thread_index().x;
    const int bIdx     = block.group_index().z;
    const bool is_nhwc = nhwc != 0;

    // Shared memory for the fused data:
    // [0]: dm_dmu1*dL, [1]: dm_dsigma1_sq*dL, [2]: dm_dsigma12*dL
    __shared__ float sData[3][SSIM_SHARED_Y][SSIM_SHARED_X];
    __shared__ float sScratch[SSIM_CONV_Y][SSIM_CONV_X][3];

    for(int c = 0; c < CH; ++c)
    {
        float p1 = 0.f, p2 = 0.f;
        if(pix_x < W && pix_y < H)
        {
            p1 = ssim_get_pix(img1, bIdx, c, pix_y, pix_x, CH, H, W, is_nhwc);
            p2 = ssim_get_pix(img2, bIdx, c, pix_y, pix_x, CH, H, W, is_nhwc);
        }

        // (1) Load + fuse multiplication
        {
            const int start_y = block.group_index().y * SSIM_BLOCK_Y;
            const int start_x = block.group_index().x * SSIM_BLOCK_X;

            int tid          = threadIdx.y * blockDim.x + threadIdx.x;
            int warp_id      = tid / 32;
            int lane_id      = tid % 32;
            int totalThreads = SSIM_BLOCK_X * SSIM_BLOCK_Y;
            int num_warps    = (totalThreads + 31) / 32;

            for(int row = warp_id; row < SSIM_SHARED_Y; row += num_warps)
            {
                int gy = start_y + row - SSIM_HALO;
                for(int col = lane_id; col < SSIM_SHARED_X; col += 32)
                {
                    int gx = start_x + col - SSIM_HALO;

                    // mean backward: grad / numel over the valid region (zero padding outside)
                    const float chain = (gy >= pad && gy < H - pad && gx >= pad && gx < W - pad)
                                            ? __fdiv_rn(g_ssim, ssim_count)
                                            : 0.0f;
                    float vmu  = ssim_get_pix(dm_dmu1, bIdx, c, gy, gx, CH, H, W, is_nhwc);
                    float vs1  = ssim_get_pix(dm_dsigma1_sq, bIdx, c, gy, gx, CH, H, W, is_nhwc);
                    float vs12 = ssim_get_pix(dm_dsigma12, bIdx, c, gy, gx, CH, H, W, is_nhwc);

                    sData[0][row][col] = vmu * chain;
                    sData[1][row][col] = vs1 * chain;
                    sData[2][row][col] = vs12 * chain;
                }
            }
        }
        block.sync();

        // (2) Horizontal pass
        {
            int ly = threadIdx.y;
            int lx = threadIdx.x + SSIM_HALO;

            for(int pass = 0; pass < 2; ++pass)
            {
                int yy = ly + pass * SSIM_BLOCK_Y;
                if(yy < SSIM_CONV_Y)
                {
                    float accum0 = 0.f, accum1 = 0.f, accum2 = 0.f;

#pragma unroll
                    for(int d = 1; d <= SSIM_HALO; ++d)
                    {
                        float w      = c_ssim_gauss[SSIM_HALO - d];
                        float left0  = sData[0][yy][lx - d];
                        float left1  = sData[1][yy][lx - d];
                        float left2  = sData[2][yy][lx - d];

                        float right0 = sData[0][yy][lx + d];
                        float right1 = sData[1][yy][lx + d];
                        float right2 = sData[2][yy][lx + d];

                        accum0 += (left0 + right0) * w;
                        accum1 += (left1 + right1) * w;
                        accum2 += (left2 + right2) * w;
                    }
                    // center
                    {
                        float wc = c_ssim_gauss[SSIM_HALO];
                        float c0 = sData[0][yy][lx];
                        float c1 = sData[1][yy][lx];
                        float c2 = sData[2][yy][lx];
                        accum0 += c0 * wc;
                        accum1 += c1 * wc;
                        accum2 += c2 * wc;
                    }

                    sScratch[yy][threadIdx.x][0] = accum0;
                    sScratch[yy][threadIdx.x][1] = accum1;
                    sScratch[yy][threadIdx.x][2] = accum2;
                }
            }
        }
        block.sync();

        // (3) Vertical pass -> finalize dL/d(img1)
        if(pix_x < W && pix_y < H)
        {
            int ly = threadIdx.y + SSIM_HALO;
            int lx = threadIdx.x;

            float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f;

#pragma unroll
            for(int d = 1; d <= SSIM_HALO; ++d)
            {
                float w    = c_ssim_gauss[SSIM_HALO - d];
                float *top = sScratch[ly - d][lx];
                float *bot = sScratch[ly + d][lx];

                sum0 += (top[0] + bot[0]) * w;
                sum1 += (top[1] + bot[1]) * w;
                sum2 += (top[2] + bot[2]) * w;
            }
            // center
            {
                float wc   = c_ssim_gauss[SSIM_HALO];
                float *ctr = sScratch[ly][lx];
                sum0 += ctr[0] * wc;
                sum1 += ctr[1] * wc;
                sum2 += ctr[2] * wc;
            }

            // final accumulation
            float dL_dpix = sum0 + (2.f * p1) * sum1 + (p2)*sum2;
            {
                // F.l1_loss(...).mean() backward: sgn(x - y) * (g / numel), then
                // the autograd accumulation with the SSIM gradient (one add).
                const float d   = p1 - p2;
                const float sgn = (d > 0.f) ? 1.f : ((d < 0.f) ? -1.f : 0.f);
                dL_dpix         = __fadd_rn(dL_dpix, __fmul_rn(sgn, __fdiv_rn(g_l1, l1_count)));
            }

            dL_dimg1[ssim_pix_index(bIdx, c, pix_y, pix_x, CH, H, W, is_nhwc)] = dL_dpix;
        }
        block.sync();
    }
}
