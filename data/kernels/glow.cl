/*
    This file is part of darktable,
    copyright (c) 2026 darktable developers.

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "common.h"

// same as _glow_weight() in src/iop/glow.c
static inline float _glow_weight(const float lum, const float threshold, const float knee)
{
  const float soft = clamp(lum - threshold + knee, 0.0f, 2.0f * knee);
  const float above = fmax(soft * soft / (4.0f * knee), lum - threshold);
  return lum > 1e-6f ? fmax(above, 0.0f) / lum : 0.0f;
}

// threshold at full resolution, then box-downscale by factor into a
// row-major buffer
kernel void glow_extract(read_only image2d_t in,
                         global float4 *work,
                         const int width,
                         const int height,
                         const int ww,
                         const int wh,
                         const int factor,
                         const float threshold,
                         const float knee,
                         const float lum_r,
                         const float lum_g,
                         const float lum_b)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= ww || j >= wh) return;

  float4 acc = 0.0f;
  int count = 0;
  for(int y = j * factor; y < min((j + 1) * factor, height); y++)
    for(int x = i * factor; x < min((i + 1) * factor, width); x++)
    {
      const float4 px = fmax(read_imagef(in, samplerA, (int2)(x, y)), 0.0f);
      const float w = _glow_weight(lum_r * px.x + lum_g * px.y + lum_b * px.z, threshold, knee);
      acc += w * px;
      count++;
    }
  acc = count ? acc / (float)count : 0.0f;
  acc.w = 0.0f;
  work[(size_t)j * ww + i] = acc;
}

// same as _bilinear_zero() in src/iop/glow.c, for a buffer of w x h whose
// pixel (x, y) is at x * sx + y * sy
static inline float4 _bilinear_zero(global const float4 *buf,
                                    const int w,
                                    const int h,
                                    const int sx,
                                    const int sy,
                                    const float x,
                                    const float y)
{
  const int x0 = (int)floor(x);
  const int y0 = (int)floor(y);
  const float fx = x - x0;
  const float fy = y - y0;
  float4 out = 0.0f;
  for(int dy = 0; dy < 2; dy++)
    for(int dx = 0; dx < 2; dx++)
    {
      const int xx = x0 + dx;
      const int yy = y0 + dy;
      if(xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
      const float wgt = (dx ? fx : 1.0f - fx) * (dy ? fy : 1.0f - fy);
      out += wgt * buf[(size_t)xx * sx + (size_t)yy * sy];
    }
  out.w = 0.0f;
  return out;
}

// sample work into a buffer rotated so the streak direction runs along u
kernel void glow_rotate(global const float4 *work,
                        global float4 *rot,
                        const int ww,
                        const int wh,
                        const int rw,
                        const int rh,
                        const float c,
                        const float s)
{
  const int u = get_global_id(0);
  const int v = get_global_id(1);
  if(u >= rw || v >= rh) return;

  const float du = u - 0.5f * (rw - 1);
  const float dv = v - 0.5f * (rh - 1);
  rot[(size_t)v * rw + u] = _bilinear_zero(work, ww, wh, 1, ww, 0.5f * (ww - 1) + du * c + dv * s,
                                           0.5f * (wh - 1) - du * s + dv * c);
}

// one box blur of a line, as a pass of _blur_axis() in src/iop/glow.c
static inline void _box_line(global const float4 *src,
                             const size_t src_step,
                             global float4 *dst,
                             const size_t dst_step,
                             const int n,
                             const int radius,
                             const float norm)
{
  float4 sum = 0.0f;
  for(int t = 0; t <= min(radius, n - 1); t++) sum += src[t * src_step];
  for(int t = 0; t < n; t++)
  {
    dst[t * dst_step] = sum * norm;
    const int t_out = t - radius;
    const int t_in = t + radius + 1;
    if(t_out >= 0) sum -= src[t_out * src_step];
    if(t_in < n) sum += src[t_in * src_step];
  }
}

// three box blurs down each column of the w x h row-major buffer in, the
// result written transposed: out is h x w, row-major. One work item per
// column keeps the reads coalesced, and calling it twice blurs both axes
// and restores the layout.
kernel void glow_blur_columns_t(global const float4 *in,
                                global float4 *tmp1,
                                global float4 *tmp2,
                                global float4 *out,
                                const int w,
                                const int h,
                                const int radius,
                                const float norm)
{
  const int x = get_global_id(0);
  if(x >= w) return;

  _box_line(in + x, w, tmp1 + x, w, h, radius, norm);
  _box_line(tmp1 + x, w, tmp2 + x, w, h, radius, norm);
  _box_line(tmp2 + x, w, out + (size_t)x * h, 1, h, radius, norm);
}

// the exponential trail along u of _glow_line() in src/iop/glow.c, on the
// rotated buffer stored u-major (u * rh + v), one work item per v
kernel void glow_trail(global float4 *rot,
                       global float4 *back,
                       const int rw,
                       const int rh,
                       const float a,
                       const int two_sided)
{
  const int v = get_global_id(0);
  if(v >= rh) return;

  const float b = 1.0f - a;
  global float4 *row = rot + v;
  if(two_sided)
  {
    global float4 *bk = back + v;
    float4 acc = 0.0f;
    for(int u = rw - 1; u >= 0; u--)
    {
      acc = b * row[(size_t)u * rh] + a * acc;
      bk[(size_t)u * rh] = acc;
    }
    acc = 0.0f;
    const float norm = 1.0f / (1.0f + a);
    for(int u = 0; u < rw; u++)
    {
      const float4 x = row[(size_t)u * rh];
      acc = b * x + a * acc;
      row[(size_t)u * rh] = (acc + bk[(size_t)u * rh] - b * x) * norm;
    }
  }
  else
  {
    float4 acc = 0.0f;
    for(int u = 0; u < rw; u++)
    {
      acc = b * row[(size_t)u * rh] + a * acc;
      row[(size_t)u * rh] = acc;
    }
  }
}

// rotate the u-major streak buffer back onto the work grid
kernel void glow_unrotate(global const float4 *rot,
                          global float4 *work,
                          const int ww,
                          const int wh,
                          const int rw,
                          const int rh,
                          const float c,
                          const float s)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= ww || y >= wh) return;

  const float dx = x - 0.5f * (ww - 1);
  const float dy = y - 0.5f * (wh - 1);
  work[(size_t)y * ww + x] = _bilinear_zero(rot, rw, rh, rh, 1, 0.5f * (rw - 1) + dx * c - dy * s,
                                            0.5f * (rh - 1) + dx * s + dy * c);
}

// work = weight * blurred, or work += weight * blurred after the first
// gaussian of halation or bloom
kernel void glow_accumulate(global float4 *work,
                            global const float4 *blurred,
                            const int npix,
                            const float4 weight,
                            const int first)
{
  const int k = get_global_id(0);
  if(k >= npix) return;

  const float4 g = weight * blurred[k];
  work[k] = first ? g : work[k] + g;
}

// bilinear upscale of the spread glow, clamped to the edge as in process(),
// added to the input
kernel void glow_add(read_only image2d_t in,
                     global const float4 *work,
                     write_only image2d_t out,
                     const int width,
                     const int height,
                     const int ox,
                     const int oy,
                     const int ww,
                     const int wh,
                     const int factor,
                     const float tint_r,
                     const float tint_g,
                     const float tint_b)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= width || y >= height) return;

  const float inv = 1.0f / (float)factor;
  const float wx = clamp((x + ox + 0.5f) * inv - 0.5f, 0.0f, ww - 1.0f);
  const float wy = clamp((y + oy + 0.5f) * inv - 0.5f, 0.0f, wh - 1.0f);
  const float4 glow = _bilinear_zero(work, ww, wh, 1, ww, wx, wy);
  float4 px = read_imagef(in, samplerA, (int2)(x + ox, y + oy));
  px.x += tint_r * glow.x;
  px.y += tint_g * glow.y;
  px.z += tint_b * glow.z;
  write_imagef(out, (int2)(x, y), px);
}
