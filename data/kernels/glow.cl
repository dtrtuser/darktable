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

// threshold at full resolution, then box-downscale by factor
kernel void glow_extract(read_only image2d_t in,
                         write_only image2d_t work,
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
  write_imagef(work, (int2)(i, j), acc);
}

// bilinear upscale of the spread glow, added to the input
kernel void glow_add(read_only image2d_t in,
                     read_only image2d_t work,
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
  const float4 glow = read_imagef(work, samplerf, (float2)(wx + 0.5f, wy + 0.5f));
  float4 px = read_imagef(in, samplerA, (int2)(x + ox, y + oy));
  px.x += tint_r * glow.x;
  px.y += tint_g * glow.y;
  px.z += tint_b * glow.z;
  write_imagef(out, (int2)(x, y), px);
}
