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

/* DNG ProfileGainTableMap, see src/iop/gaintablemap.c, whose _gain() and
   process() this mirrors.

   params: spacing_v, spacing_h, origin_v, origin_h, five input weights,
   gamma, key_scale. The gains are global memory: Apple's map is 3 MB, far
   over what __constant guarantees. */
__kernel void
gaintablemap(read_only image2d_t in,
             write_only image2d_t out,
             const int width,
             const int height,
             global const float *gains,
             global const float *key,
             global const float *params,
             const int pv,
             const int ph,
             const int pn,
             const float x0,
             const float y0,
             const float step,
             const float raw_w,
             const float raw_h)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= width || y >= height) return;

  float4 pixel = Areadpixel(in, x, y);

  const float rel_y = fp32_div(y0 + ((float)y + 0.5f) * step, raw_h);
  const float y_map = clamp((rel_y - params[2]) / params[0], 0.0f, (float)(pv - 1));
  const float rel_x = fp32_div(x0 + ((float)x + 0.5f) * step, raw_w);
  const float x_map = clamp((rel_x - params[3]) / params[1], 0.0f, (float)(ph - 1));

  const float key_scale = params[10];
  const float r = clamp(key[0] * pixel.x + key[1] * pixel.y + key[2] * pixel.z, 0.0f, 1.0f) * key_scale;
  const float g = clamp(key[3] * pixel.x + key[4] * pixel.y + key[5] * pixel.z, 0.0f, 1.0f) * key_scale;
  const float b = clamp(key[6] * pixel.x + key[7] * pixel.y + key[8] * pixel.z, 0.0f, 1.0f) * key_scale;

  float weight = params[4] * r + params[5] * g + params[6] * b
               + params[7] * fmin(r, fmin(g, b)) + params[8] * fmax(r, fmax(g, b));
  weight = clamp(weight, 0.0f, 1.0f);
  const float gamma = params[9];
  if(gamma != 1.0f) weight = dtcl_pow(weight, gamma);

  const float scaled = weight * pn;
  const int n0 = min((int)scaled, pn - 1);
  const int n1 = min(n0 + 1, pn - 1);
  const float nf = scaled - n0;

  const int xi0 = min((int)x_map, ph - 1);
  const int xi1 = min(xi0 + 1, ph - 1);
  const int yi0 = min((int)y_map, pv - 1);
  const int yi1 = min(yi0 + 1, pv - 1);
  const float xf = x_map - xi0;
  const float yf = y_map - yi0;

  const size_t i00 = ((size_t)yi0 * ph + xi0) * pn;
  const size_t i01 = ((size_t)yi0 * ph + xi1) * pn;
  const size_t i10 = ((size_t)yi1 * ph + xi0) * pn;
  const size_t i11 = ((size_t)yi1 * ph + xi1) * pn;
  const float e00 = gains[i00 + n0] * (1.0f - nf) + gains[i00 + n1] * nf;
  const float e01 = gains[i01 + n0] * (1.0f - nf) + gains[i01 + n1] * nf;
  const float e10 = gains[i10 + n0] * (1.0f - nf) + gains[i10 + n1] * nf;
  const float e11 = gains[i11 + n0] * (1.0f - nf) + gains[i11 + n1] * nf;
  const float top = e00 * (1.0f - xf) + e01 * xf;
  const float bottom = e10 * (1.0f - xf) + e11 * xf;
  const float gain = top * (1.0f - yf) + bottom * yf;

  const float alpha = pixel.w;
  pixel *= gain;
  pixel.w = alpha;
  write_imagef(out, (int2)(x, y), pixel);
}
