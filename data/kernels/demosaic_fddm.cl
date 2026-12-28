/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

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


/*
    Frequency-domain demosaicing by niklasiivari, ported from the shaders of the fddm module in
    vkdt (https://github.com/hanatos/vkdt). See src/iop/demosaicing/fddm.c for its license and for
    what the steps do, these kernels have to give the same results.

    The image is processed in horizontal bands. All planes of a band have the same size and are
    padded by FDDM_PX columns and FDDM_PY rows. Both are multiples of 6, so the pattern has the same
    phase in the plane as in the image. An area is x0, y0, x1, y1 in plane coordinates.
*/

#include "common.h"

#define FDDM_PX 12
#define FDDM_PY 30
#define FDDM_RZ 5
#define FDDM_RG 3
#define FDDM_RW 3
#define FDDM_LR 5
#define FDDM_LD 12
#define FDDM_LTAPS 121
#define FDDM_EXT 16
#define FDDM_LEAK_GRADIENT 2.0f
#define FDDM_SLOPE_FLOOR 0.0001f
#define FDDM_LMIN 0.2f
#define FDDM_LMAX 0.5f
#define FDDM_DN_SCALES 10
#define FDDM_DN_LAMBDA 3.0f
#define FDDM_DN_LAMBDA2 5.0f
#define FDDM_DN_PROTECT 32.0f
#define FDDM_DN_PROTECT_MAX 0.5f
#define FDDM_DN_EDGE_L 6.0f
#define FDDM_DN_EDGE_L_MIN 0.2f
#define FDDM_DN_EDGE_C 5.0f

// has to match _fddm_cl_tables_t in fddm.c. the pattern repeats up to FDDM_EXT along x
typedef struct fddm_tables_t
{
  int color[6][FDDM_EXT];
  float osc[6][FDDM_EXT];
  float column[6][6][2 * FDDM_RZ + 1][2]; // oscillator and low pass, per row phase and carrier
  float re[6][6][3][6];
  float im[6][6][3][6];
  float dc[6][3][6];
  float guide[6][3][6];
  float slope[6][6][3];
  float gz[FDDM_RZ + 1];
  float glp[FDDM_RG + 1];                 // low pass of the guide
  float gguide[FDDM_RG + 1];
  float gslope[FDDM_RW + 1];
  float gleak[5];
  float kgain[6];
  float lum[3];
} fddm_tables_t;

// has to match _fddm_cl_lines_t in fddm.c
typedef struct fddm_lines_t
{
  int n[FDDM_LD];
  float taps[FDDM_LD][FDDM_LTAPS][4];     // dx, dy, weight
  float norm[FDDM_LD][6][6][4];
} fddm_lines_t;

// has to match _fddm_cl_noise_t in fddm.c
typedef struct fddm_noise_t
{
  float gauss[3];
  float poisson[3];
  float wb;
  float a;
  float b;
  float floor;
} fddm_noise_t;

// has to match _fddm_scale_noise_t in fddm.c
typedef struct fddm_scale_noise_t
{
  float L[3];
  float Llp[3];
  float C[2][3];
  float CLlp[2][3];
} fddm_scale_noise_t;

// has to match _fddm_cl_denoise_t in fddm.c
typedef struct fddm_denoise_t
{
  fddm_noise_t noise;
  float lum[3];
  fddm_scale_noise_t scales[FDDM_DN_SCALES];
} fddm_denoise_t;

// layout of the carriers, as in _fddm_bayer and _fddm_xtrans
constant int fddm_bplane[3] = { 1, 0, 1 };
constant int fddm_bgroup[3] = { 1, 1, 0 };
constant int fddm_xplane[6] = { 3, 5, 0, 3, 3, 1 };
constant int fddm_xsign[6] = { 1, 0, 0, 1, -1, 1 };
constant int fddm_xgroup[6] = { 0, 1, 0, 0, 0, 1 };

// these depend on the pattern only and are resolved at compile time
#define NF(xt) ((xt) ? 6 : 2)             // planes of the row pass
#define NK(xt) ((xt) ? 6 : 3)             // carriers
#define NLEAK(xt) ((xt) ? 6 : 2)
#define ROWS(xt) (NF(xt) + 3)             // floats per pixel in the row pass
#define CARRIERS(xt) (NK(xt) + NLEAK(xt)) // and in the carriers and their leak
#define RS(xt) ((xt) ? 4 : 2)             // leak smoothing
#define KPLANE(xt, k) ((xt) ? fddm_xplane[k] : fddm_bplane[k])
#define KSIGN(xt, k) ((xt) ? fddm_xsign[k] : 0)
#define KGROUP(xt, k) ((xt) ? fddm_xgroup[k] : fddm_bgroup[k])

#define AREA_OR_RETURN \
  const int x = get_global_id(0) + area.x; \
  const int y = get_global_id(1) + area.y; \
  if(x >= area.z || y >= area.w) return;

// repeat whole pattern periods past the image edge so that colors stay in place
static inline int _wrap(int i, const int size)
{
  while(i < 0) i += 6;
  while(i >= size) i -= 6;
  return i;
}

static inline int _mirror(const int i, const int size)
{
  const int q = abs(i);
  return clamp(min(q, 2 * (size - 1) - q), 0, size - 1);
}

// offsets (r, g, b) - L from the color differences
static inline void _offsets(constant fddm_tables_t *t, const float S, const float T, float *D)
{
  D[0] = 0.5f * (S + T);
  D[2] = 0.5f * (S - T);
  D[1] = -(t->lum[0] * D[0] + t->lum[2] * D[2]) / t->lum[1];
}

kernel void fddm_mosaic(read_only image2d_t in, global float *mosaic, const int4 area,
                        const int pw, const int width, const int height, const int row0)
{
  AREA_OR_RETURN
  mosaic[mad24(y, pw, x)] = Areadsingle(in, _wrap(x - FDDM_PX, width), _wrap(y + row0, height));
}

// demodulate and low pass along the rows, and the first half of the guide blur
static inline void _rows(global const float *mosaic, global float *rows, constant fddm_tables_t *t,
                         const int x, const int y, const int pw, const int phx, const int phy, const int xt)
{
  const int px = (x + phx + 6 - FDDM_RZ) % 6;
  const int py = (y + phy) % 6;
  float v[6] = { 0.0f };
  float c[3] = { 0.0f };
  global const float *m = mosaic + mad24(y, pw, x) - FDDM_RZ;
  for(int d = 0; d <= 2 * FDDM_RZ; d++)
  {
    const int a = abs(d - FDDM_RZ);
    const float g = m[d] * t->gz[a];
    for(int f = 0; f < NF(xt); f++) v[f] += g * t->osc[f][px + d];
    if(a <= FDDM_RG)
    {
      const int color = t->color[py][px + d];
      const float w = m[d] * t->gguide[a];
      for(int i = 0; i < 3; i++) c[i] += color == i ? w : 0.0f;
    }
  }
  global float *o = rows + mad24(y, pw, x) * ROWS(xt);
  for(int f = 0; f < NF(xt); f++) o[f] = v[f];
  for(int i = 0; i < 3; i++) o[NF(xt) + i] = c[i];
}

kernel void fddm_rows_bayer(global const float *mosaic, global float *rows, constant fddm_tables_t *t,
                            const int4 area, const int pw, const int phx, const int phy)
{
  AREA_OR_RETURN
  _rows(mosaic, rows, t, x, y, pw, phx, phy, 0);
}

kernel void fddm_rows_xtrans(global const float *mosaic, global float *rows, constant fddm_tables_t *t,
                             const int4 area, const int pw, const int phx, const int phy)
{
  AREA_OR_RETURN
  _rows(mosaic, rows, t, x, y, pw, phx, phy, 1);
}

// low pass along the columns, take out the mosaic of a flat field and estimate the leaks
static inline void _columns(global const float *mosaic, global const float *rows, global float *carriers,
                            global float *lowpass, global float *guide, constant fddm_tables_t *t,
                            const int x, const int y, const int pw, const int phx, const int phy, const int xt)
{
  const int px = (x + phx) % 6;
  const int py = (y + phy) % 6;
  const int i = mad24(y, pw, x);
  float zr[6] = { 0.0f };
  float zi[6] = { 0.0f };
  float lp = 0.0f;
  float gd[3] = { 0.0f };
  for(int d = 0; d <= 2 * FDDM_RZ; d++)
  {
    const int a = abs(d - FDDM_RZ);
    global const float *r = rows + mad24(y + d - FDDM_RZ, pw, x) * ROWS(xt);
    float q[6];
    for(int f = 0; f < NF(xt); f++) q[f] = r[f];
    lp += t->gz[a] * q[0];
    for(int k = 0; k < NK(xt); k++)
    {
      const float wr = t->column[py][k][d][0];
      const float wi = t->column[py][k][d][1];
      const float re = q[KPLANE(xt, k)];
      zr[k] += wr * re;
      zi[k] += wi * re;
      if(KSIGN(xt, k))
      {
        const float im = KSIGN(xt, k) * q[min(KPLANE(xt, k) + 1, 5)];
        zr[k] -= wi * im;
        zi[k] += wr * im;
      }
    }
    if(a <= FDDM_RG)
      for(int c = 0; c < 3; c++) gd[c] += t->gguide[a] * r[NF(xt) + c];
  }
  lowpass[i] = lp;
  guide[i] = (gd[0] * t->guide[py][0][px] + gd[1] * t->guide[py][1][px] + gd[2] * t->guide[py][2][px]) / 3.0f;

  float num[2] = { 0.0f, 0.0f };
  float den[2] = { 0.0f, 0.0f };
  for(int k = 0; k < NK(xt); k++)
  {
    num[KGROUP(xt, k)] += t->kgain[k] * zr[k];
    den[KGROUP(xt, k)] += t->kgain[k];
  }
  float D[3];
  _offsets(t, num[0] / den[0], num[1] / den[1], D);
  const float L = mosaic[i] - D[t->color[py][px]];

  global float *o = carriers + i * CARRIERS(xt);
  for(int k = 0; k < NK(xt); k++)
  {
    for(int c = 0; c < 3; c++)
    {
      zr[k] -= (L + D[c]) * t->re[py][k][c][px];
      zi[k] -= (L + D[c]) * t->im[py][k][c][px];
    }
    o[k] = zr[k];
  }
  for(int k = 0; k < NLEAK(xt); k++)
  {
    if(xt)
      o[NK(xt) + k] = zi[k] * zi[k];
    else
    {
      const int s = k ? pw : 1;
      global const float *m = mosaic + i;
      const float d = fabs(m[-s] - m[s]) + fabs(2.0f * m[0] - m[-2 * s] - m[2 * s]);
      o[NK(xt) + k] = zr[k] * zr[k] + FDDM_LEAK_GRADIENT * d * d;
    }
  }
}

kernel void fddm_columns_bayer(global const float *mosaic, global const float *rows, global float *carriers,
                               global float *lowpass, global float *guide, constant fddm_tables_t *t,
                               const int4 area, const int pw, const int phx, const int phy)
{
  AREA_OR_RETURN
  _columns(mosaic, rows, carriers, lowpass, guide, t, x, y, pw, phx, phy, 0);
}

kernel void fddm_columns_xtrans(global const float *mosaic, global const float *rows, global float *carriers,
                                global float *lowpass, global float *guide, constant fddm_tables_t *t,
                                const int4 area, const int pw, const int phx, const int phy)
{
  AREA_OR_RETURN
  _columns(mosaic, rows, carriers, lowpass, guide, t, x, y, pw, phx, phy, 1);
}

// least squares slope of each color against the guide, on every other pixel. the area is in those
kernel void fddm_slopes(global const float *mosaic, global const float *guide, global float4 *slopes,
                        constant fddm_tables_t *t, const int4 area,
                        const int pw, const int phx, const int phy)
{
  AREA_OR_RETURN
  float4 s[3] = { 0.0f, 0.0f, 0.0f };
  const int px = (2 * x + phx + 6 - FDDM_RW) % 6;
  for(int dy = -FDDM_RW; dy <= FDDM_RW; dy++)
  {
    const int py = (2 * y + dy + phy + 6) % 6;
    const int i = mad24(2 * y + dy, pw, 2 * x) - FDDM_RW;
    for(int d = 0; d <= 2 * FDDM_RW; d++)
    {
      const float g = guide[i + d];
      const float m = mosaic[i + d];
      const float w = t->gslope[abs(dy)] * t->gslope[abs(d - FDDM_RW)];
      s[t->color[py][px + d]] += w * (float4)(g, m, g * g, g * m);
    }
  }
  const int cy = (2 * y + phy) % 6;
  const int cx = (2 * x + phx) % 6;
  float a[3];
  for(int c = 0; c < 3; c++)
  {
    const float4 v = s[c] * t->slope[cy][cx][c];
    const float mg = v.x;
    const float mm = v.y;
    a[c] = (v.w - mg * mm + FDDM_SLOPE_FLOOR * mg * mm) / (v.z - mg * mg + FDDM_SLOPE_FLOOR * mg * mg + 1e-12f);
  }
  slopes[mad24(y, pw / 2, x)] = (float4)(a[0], a[1], a[2], 0.0f);
}

// blur the leaks and the guide along the rows, into the buffer of the row pass
static inline void _leak(global const float *carriers, global const float *guide, global float *rows,
                         constant fddm_tables_t *t, const int x, const int y, const int pw, const int xt)
{
  const int i = mad24(y, pw, x);
  float e[6] = { 0.0f };
  float g = 0.0f;
  for(int d = -RS(xt); d <= RS(xt); d++)
  {
    global const float *l = carriers + (i + d) * CARRIERS(xt) + NK(xt);
    for(int k = 0; k < NLEAK(xt); k++) e[k] += t->gleak[abs(d)] * l[k];
  }
  for(int d = -FDDM_RG; d <= FDDM_RG; d++) g += t->glp[abs(d)] * guide[i + d];
  global float *o = rows + i * ROWS(xt);
  for(int k = 0; k < NLEAK(xt); k++) o[k] = e[k];
  o[NLEAK(xt)] = g;
}

kernel void fddm_leak_bayer(global const float *carriers, global const float *guide, global float *rows,
                            constant fddm_tables_t *t, const int4 area, const int pw)
{
  AREA_OR_RETURN
  _leak(carriers, guide, rows, t, x, y, pw, 0);
}

kernel void fddm_leak_xtrans(global const float *carriers, global const float *guide, global float *rows,
                             constant fddm_tables_t *t, const int4 area, const int pw)
{
  AREA_OR_RETURN
  _leak(carriers, guide, rows, t, x, y, pw, 1);
}

static inline float4 _combine(global const float *mosaic, global const float *carriers, global const float *rows,
                              global const float *lowpass, global const float *guide,
                              global const float4 *slopes, constant fddm_tables_t *t,
                              const int x, const int y, const int pw, const int phx, const int phy, const int xt)
{
  const int px = (x + phx) % 6;
  const int py = (y + phy) % 6;
  const int i = mad24(y, pw, x);
  const int own = t->color[py][px];

  float leak[6] = { 0.0f };
  float guide_lp = 0.0f;
  for(int d = -RS(xt); d <= RS(xt); d++)
  {
    global const float *l = rows + mad24(y + d, pw, x) * ROWS(xt);
    for(int k = 0; k < NLEAK(xt); k++) leak[k] += t->gleak[abs(d)] * l[k];
  }
  for(int d = -FDDM_RG; d <= FDDM_RG; d++)
    guide_lp += t->glp[abs(d)] * rows[mad24(y + d, pw, x) * ROWS(xt) + NLEAK(xt)];

  // average the copies, the more leak the less weight
  float zr[6];
  float num[2] = { 0.0f, 0.0f };
  float den[2] = { 0.0f, 0.0f };
  for(int k = 0; k < NK(xt); k++)
  {
    zr[k] = carriers[i * CARRIERS(xt) + k];
    const float w = k < NLEAK(xt) ? t->kgain[k] / fmax(leak[k], 1e-10f) : 1.0f;
    num[KGROUP(xt, k)] += w * zr[k];
    den[KGROUP(xt, k)] += w;
  }
  float D[3];
  _offsets(t, num[0] / den[0], num[1] / den[1], D);
  const float L = mosaic[i] - D[own];
  const float Llp = lowpass[i] - (t->dc[py][0][px] * (L + D[0])
                                + t->dc[py][1][px] * (L + D[1])
                                + t->dc[py][2][px] * (L + D[2]));

  // detail that the low passed color misses, from how the colors vary against the guide
  const float4 s = 0.5f * (slopes[mad24(y / 2, pw / 2, x / 2)] + slopes[mad24((y + 1) / 2, pw / 2, (x + 1) / 2)]);
  const float a[3] = { s.x, s.y, s.z };
  const float h = guide[i] - guide_lp;
  const float Ln = L - (a[own] - (t->lum[0] * a[0] + t->lum[1] * a[1] + t->lum[2] * a[2])) * h;

  float rgb[3];
  for(int c = 0; c < 3; c++)
  {
    const float v = Llp > 1e-4f ? L * (Llp + D[c]) / Llp : L + D[c];
    rgb[c] = L > 1e-4f ? v * (Ln / L) : v + (Ln - L);
  }

  if(xt && Llp > 1e-4f)
  {
    // where the copies agree, rebuild the colors from the color lines directly
    float mu[2] = { 0.0f, 0.0f };
    float m2[2] = { 0.0f, 0.0f };
    float kd[2] = { 0.0f, 0.0f };
    for(int k = 0; k < NK(xt); k++)
    {
      mu[KGROUP(xt, k)] += t->kgain[k] * zr[k];
      m2[KGROUP(xt, k)] += t->kgain[k] * zr[k] * zr[k];
      kd[KGROUP(xt, k)] += t->kgain[k];
    }
    float signal = 0.0f;
    float total = 0.0f;
    for(int n = 0; n < 2; n++)
    {
      const float mean = mu[n] / kd[n];
      const float var = fmax(m2[n] / kd[n] - mean * mean, 0.0f);
      signal += fmax(mean * mean - var, 0.0f);
      total += mean * mean + var;
    }
    const float guard = clamp(2.0f * signal / fmax(total, 1e-12f) - 1.0f, 0.0f, 1.0f);
    if(guard > 0.0f)
    {
      const float residual = L + D[own] - (Llp + D[own] + a[own] * h);
      const float A2 = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) / 3.0f;
      const float norm = residual / (a[own] * a[own] + 0.5f * A2 + 1e-12f);
      for(int c = 0; c < 3; c++)
      {
        const float prior = Llp + D[c];
        const float v = prior + a[c] * h + norm * (a[c] * a[own] + 0.5f * A2 * prior / Llp);
        rgb[c] += guard * (v - rgb[c]);
      }
    }
  }
  return (float4)(rgb[0], rgb[1], rgb[2], 0.0f);
}

kernel void fddm_combine_bayer(global const float *mosaic, global const float *carriers, global const float *rows,
                               global const float *lowpass, global const float *guide,
                               global const float4 *slopes, global float4 *rgb, constant fddm_tables_t *t,
                               const int4 area, const int pw, const int phx, const int phy)
{
  AREA_OR_RETURN
  rgb[mad24(y, pw, x)] = _combine(mosaic, carriers, rows, lowpass, guide, slopes, t, x, y, pw, phx, phy, 0);
}

kernel void fddm_combine_xtrans(global const float *mosaic, global const float *carriers, global const float *rows,
                                global const float *lowpass, global const float *guide,
                                global const float4 *slopes, global float4 *rgb, constant fddm_tables_t *t,
                                const int4 area, const int pw, const int phx, const int phy)
{
  AREA_OR_RETURN
  rgb[mad24(y, pw, x)] = _combine(mosaic, carriers, rows, lowpass, guide, slopes, t, x, y, pw, phx, phy, 1);
}

kernel void fddm_luma(global const float4 *rgb, global float *luma, constant fddm_tables_t *t,
                      const int4 area, const int pw, const int width, const int height, const int row0)
{
  AREA_OR_RETURN
  const int col = _wrap(x - FDDM_PX, width) + FDDM_PX;
  const int row = _wrap(y + row0, height) - row0;
  const float4 v = rgb[mad24(row, pw, col)];
  luma[mad24(y, pw, x)] = t->lum[0] * v.x + t->lum[1] * v.y + t->lum[2] * v.z;
}

/* correction of color fringes on X-Trans */

constant float fddm_gauss_edge[4] = { 1.0f, 0.6065306597f, 0.1353352832f, 0.0111089965f };
constant float fddm_gauss_tensor[5] = { 1.0f, 0.8007374029f, 0.4111122905f, 0.1353352832f, 0.0285655008f };

kernel void fddm_edge_blur(global const float *in, global float *out, const int4 area,
                           const int pw, const int step)
{
  AREA_OR_RETURN
  const int i = mad24(y, pw, x);
  float sum = 0.0f;
  for(int d = -3; d <= 3; d++) sum += fddm_gauss_edge[abs(d)] * in[i + d * step];
  out[i] = sum;
}

// structure tensor, blurred along the rows
kernel void fddm_tensor(global const float *blur, global float *rows, const int4 area, const int pw)
{
  AREA_OR_RETURN
  const int i = mad24(y, pw, x);
  float3 sum = 0.0f;
  float3 left = (float3)(blur[i - 5 - pw], blur[i - 5], blur[i - 5 + pw]);
  float3 mid = (float3)(blur[i - 4 - pw], blur[i - 4], blur[i - 4 + pw]);
  for(int d = -4; d <= 4; d++)
  {
    const float3 right = (float3)(blur[i + d + 1 - pw], blur[i + d + 1], blur[i + d + 1 + pw]);
    const float gx = right.x - left.x + 2.0f * (right.y - left.y) + right.z - left.z;
    const float gy = left.z - left.x + 2.0f * (mid.z - mid.x) + right.z - right.x;
    sum += fddm_gauss_tensor[abs(d)] * (float3)(gx * gx, gy * gy, gx * gy);
    left = mid;
    mid = right;
  }
  global float *o = rows + i * ROWS(1);
  o[0] = sum.x;
  o[1] = sum.y;
  o[2] = sum.z;
}

// what differs from the mean along each of the directions, into the buffer of the carriers
kernel void fddm_residual(global const float *luma, global float *residual, constant fddm_lines_t *l,
                          const int4 area, const int pw)
{
  AREA_OR_RETURN
  const int i = mad24(y, pw, x);
  for(int d = 0; d < FDDM_LD; d++)
  {
    float r = luma[i];
    for(int k = 0; k < l->n[d]; k++)
      r -= l->taps[d][k][2] * luma[i + (int)l->taps[d][k][1] * pw + (int)l->taps[d][k][0]];
    residual[i * FDDM_LD + d] = r;
  }
}

kernel void fddm_fringes(global const float *rows, global const float *residual, global float4 *rgb,
                         constant fddm_tables_t *t, constant fddm_lines_t *l,
                         const int4 area, const int pw, const int phx, const int phy)
{
  AREA_OR_RETURN
  const int i = mad24(y, pw, x);
  float3 j = 0.0f;
  for(int d = -4; d <= 4; d++) j += fddm_gauss_tensor[abs(d)] * vload3(0, rows + (i + d * pw) * ROWS(1));
  // the edge is at a right angle to the gradient
  const float angle = 0.5f * atan2(2.0f * j.z, j.x - j.y) + 0.5f * M_PI_F;
  const int dir = (int)(angle * (FDDM_LD / M_PI_F) + 0.5f) % FDDM_LD;

  const int px = (x + phx) % 6;
  const int py = (y + phy) % 6;
  float e[3] = { 0.0f };
  float total = 0.0f;
  for(int k = 0; k < l->n[dir]; k++)
  {
    const int dx = l->taps[dir][k][0];
    const int dy = l->taps[dir][k][1];
    const float v = residual[(i + dy * pw + dx) * FDDM_LD + dir];
    const float wv = l->taps[dir][k][2] * v;
    e[t->color[(py + dy + 6) % 6][(px + dx + 6) % 6]] += wv;
    total += wv * v;
  }
  float between = 0.0f;
  for(int c = 0; c < 3; c++)
  {
    const float mean = e[c] / fmax(l->norm[dir][py][px][c], 1e-4f);
    between += e[c] * mean;
    e[c] = mean;
  }
  const float f = clamp((between / fmax(total, 1e-12f) - FDDM_LMIN) / (FDDM_LMAX - FDDM_LMIN), 0.0f, 1.0f);
  const float blend = f * f * (3.0f - 2.0f * f);
  const float own = e[t->color[py][px]];
  rgb[i] += blend * (float4)(e[0] - own, e[1] - own, e[2] - own, 0.0f);
}

/* repair of dark pixels next to much brighter ones */

static inline float _median9(float *v)
{
  for(int a = 0; a < 5; a++)
    for(int b = a + 1; b < 9; b++)
    {
      const float lo = fmin(v[a], v[b]);
      v[b] = fmax(v[a], v[b]);
      v[a] = lo;
    }
  return v[4];
}

// 3x3 median of the mosaic
kernel void fddm_envelope(global const float *mosaic, global float *envelope, const int4 area,
                          const int pw, const int width, const int height, const int row0)
{
  AREA_OR_RETURN
  float v[9];
  for(int i = 0; i < 9; i++)
  {
    const int col = _mirror(x - FDDM_PX + i % 3 - 1, width) + FDDM_PX;
    const int row = _mirror(y + row0 + i / 3 - 1, height) - row0;
    v[i] = mosaic[mad24(row, pw, col)];
  }
  envelope[mad24(y, pw, x)] = _median9(v);
}

// blur the luminance like the color low pass, without the negative dots and what lies outside the image
kernel void fddm_window(global const float *luma, global float *window, constant fddm_tables_t *t,
                        const int4 area, const int pw, const int width)
{
  AREA_OR_RETURN
  const int i = mad24(y, pw, x);
  float sum = 0.0f;
  float weight = 0.0f;
  for(int d = -FDDM_RZ; d <= FDDM_RZ; d++)
  {
    const int col = x - FDDM_PX + d;
    if(col < 0 || col >= width || luma[i + d] < 0.0f) continue;
    sum += t->gz[abs(d)] * luma[i + d];
    weight += t->gz[abs(d)];
  }
  window[i] = weight > 0.0f ? sum / weight : 0.0f;
}

// new color of the pixel at col, row from its own side of the edge
static inline float4 _repair(const float4 old, global const float *mosaic, global const float *envelope,
                             global const float *luma, constant fddm_tables_t *t, constant fddm_noise_t *n,
                             const float window, const int col, const int row, const int pw,
                             const int width, const int height, const int row0,
                             const int phx, const int phy)
{
  const int R = FDDM_RZ;
  const int i0 = mad24(row - row0, pw, col + FDDM_PX);
  const float offset = 4.0f * n->floor;

  // follow the edge: sigma R / 2 along it, down to one pixel across
  float le[7][7];
  for(int dy = -3; dy <= 3; dy++) for(int dx = -3; dx <= 3; dx++)
  {
    if(abs(dx) == 3 && abs(dy) == 3) continue;
    const float e = envelope[mad24(_mirror(row + dy, height) - row0, pw, _mirror(col + dx, width) + FDDM_PX)];
    le[dy + 3][dx + 3] = log(fmax(e + offset, 1e-6f));
  }
  float jxx = 0.0f;
  float jyy = 0.0f;
  float jxy = 0.0f;
  float sx = 0.0f;
  float sy = 0.0f;
  for(int dy = 1; dy <= 5; dy++) for(int dx = 1; dx <= 5; dx++)
  {
    const float gx = le[dy][dx + 1] - le[dy][dx - 1];
    const float gy = le[dy + 1][dx] - le[dy - 1][dx];
    jxx += gx * gx;
    jyy += gy * gy;
    jxy += gx * gy;
    sx += gx;
    sy += gy;
  }
  const float trace = jxx + jyy;
  const float det = jxx * jyy - jxy * jxy;
  const float l1 = 0.5f * trace + sqrt(fmax(0.25f * trace * trace - det, 0.0f));
  float ax = jxx >= jyy ? 1.0f : 0.0f;
  float ay = 1.0f - ax;
  if(fabs(jxy) > 1e-12f)
  {
    const float len = sqrt((l1 - jyy) * (l1 - jyy) + jxy * jxy);
    ax = (l1 - jyy) / len;
    ay = jxy / len;
  }
  // across the edge, towards the bright side
  if(sx * ax + sy * ay < 0.0f)
  {
    ax = -ax;
    ay = -ay;
  }
  const float aniso = trace > 1e-12f ? (2.0f * l1 - trace) / trace : 0.0f;
  const float sa = 0.5f * R;
  const float sc = sa + aniso * (1.0f - sa);
  const float ku = -0.5f / (sc * sc);
  const float kv = -0.5f / (sa * sa);

  // fit each color as a share K of the envelope, m = K e. the first pass gets the variance of
  // the color itself, the second one is weighted by it and by the noise
  float s0[3] = { 0.0f }, sm[3] = { 0.0f }, se[3] = { 0.0f }, smm[3] = { 0.0f };
  float sme[3] = { 0.0f }, see[3] = { 0.0f }, snv[3] = { 0.0f };
  float tau2[3] = { 0.0f };
  float a1[3] = { 0.0f }, a2[3] = { 0.0f }, a4[3] = { 0.0f }, a5[3] = { 0.0f }, a6[3] = { 0.0f };
  float bu[3] = { 0.0f }, buu[3] = { 0.0f }, bmu[3] = { 0.0f };
  int count[3] = { 0 };
  for(int pass = 0; pass < 2; pass++)
  {
    for(int dy = max(-R, -row); dy <= min(R, height - 1 - row); dy++)
      for(int dx = max(-R, -col); dx <= min(R, width - 1 - col); dx++)
      {
        const float u = dx * ax + dy * ay;
        if(u > 0.5f) continue;
        const float v = dy * ax - dx * ay;
        const int c = t->color[(row + dy + phy) % 6][(col + dx + phx) % 6];
        const float g = exp(ku * u * u + kv * v * v);
        const float mm = mosaic[i0 + dy * pw + dx];
        const float ee = envelope[i0 + dy * pw + dx];
        const float nv = fmax(n->gauss[c] + n->poisson[c] * fmax(mm, 0.0f), n->floor * n->floor);
        if(pass == 0)
        {
          s0[c] += g;
          sm[c] += g * mm;
          se[c] += g * ee;
          smm[c] += g * mm * mm;
          sme[c] += g * mm * ee;
          see[c] += g * ee * ee;
          snv[c] += g * nv;
        }
        else
        {
          const float w = g / (nv + tau2[c] * ee * ee);
          a1[c] += w * mm * ee;
          a2[c] += w * ee * ee;
          a4[c] += w * mm * mm;
          a5[c] += w * nv;
          a6[c] += w * w * ee * ee * ee * ee;
          bu[c] += w * ee * ee * u;
          buu[c] += w * ee * ee * u * u;
          bmu[c] += w * mm * ee * u;
          count[c]++;
        }
      }
    if(pass) break;
    for(int c = 0; c < 3; c++)
    {
      if(s0[c] <= 0.0f || se[c] <= 0.0f) return old;
      const float K = sm[c] / se[c];
      tau2[c] = fmax(smm[c] - 2.0f * K * sme[c] + K * K * see[c] - snv[c], 0.0f) / fmax(see[c], 1e-30f);
    }
  }
  // a spread needs two photosites per color
  for(int c = 0; c < 3; c++) if(a2[c] <= 0.0f || count[c] < 2) return old;

  const float W[3] = { t->lum[0], t->lum[1], t->lum[2] };
  const float Kr[3] = { a1[0] / a2[0], a1[1] / a2[1], a1[2] / a2[2] };
  const float nK = W[0] * Kr[0] + W[1] * Kr[1] + W[2] * Kr[2];
  if(nK <= 0.0f) return old;
  const float K[3] = { Kr[0] / nK, Kr[1] / nK, Kr[2] / nK };
  const int own = t->color[(row + phy) % 6][(col + phx) % 6];
  if(K[own] <= 0.0f) return old;

  // expected error of the fit
  float ec[3];
  for(int c = 0; c < 3; c++)
  {
    const float sp = fmax(a4[c] - 2.0f * Kr[c] * a1[c] + Kr[c] * Kr[c] * a2[c], 0.0f) / a2[c];
    const float ne = a2[c] * a2[c] / fmax(a6[c], 1e-30f);
    const float dof = fmax(ne - 1.0f, 1e-3f);
    const float wh = 1.0f - 2.0f / (9.0f * dof) - 1.6449f * sqrt(2.0f / (9.0f * dof));
    const float chi = dof * fmax(wh * wh * wh, 1e-6f);
    const float de = a2[c] * buu[c] - bu[c] * bu[c];
    const float bias = de > 1e-6f * a2[c] * buu[c]
      ? (a2[c] * bmu[c] - bu[c] * a1[c]) / fmax(de, 1e-30f) * bu[c] / a2[c]
      : 0.0f;
    ec[c] = ((fmax(sp - a5[c] / a2[c], 0.0f) * ne + sp) / chi + bias * bias) / (nK * nK);
  }
  const float KK = K[0] * K[0] + K[1] * K[1] + K[2] * K[2];
  const float efit = ec[0] + ec[1] + ec[2] + KK * ec[own] / (K[own] * K[own]);

  // and of the low passed color, from the pixel's share of the window's luminance
  float l9[9];
  for(int i = 0; i < 9; i++)
    l9[i] = fmax(luma[mad24(clamp(row + i / 3 - 1, 0, height - 1) - row0, pw,
                            clamp(col + i % 3 - 1, 0, width - 1) + FDDM_PX)], 0.0f);
  const float q = fmin((_median9(l9) + offset) / (window + offset), 1.0f);
  const float rgb[3] = { old.x, old.y, old.z };
  const float L = fmax(W[0] * rgb[0] + W[1] * rgb[1] + W[2] * rgb[2], n->floor);
  float dist = 0.0f;
  float limit = 0.0f;
  for(int c = 0; c < 3; c++)
  {
    const float d = clamp(K[c], 0.0f, 1.0f / W[c]) - clamp(rgb[c] / L, 0.0f, 1.0f / W[c]);
    dist += d * d;
    limit += 1.0f / (W[c] * W[c]);
  }
  const float elow = fmin((1.0f - q) * (1.0f - q) / (q * q) * dist, limit);
  const float blend = elow / fmax(elow + efit, 1e-30f);
  const float scale = mosaic[i0] / K[own];
  return old + blend * ((float4)(scale * K[0], scale * K[1], scale * K[2], 0.0f) - old);
}

kernel void fddm_repair(global const float *mosaic, global const float *envelope, global const float *luma,
                        global const float *window, global const float4 *rgb, write_only image2d_t out,
                        constant fddm_tables_t *t, constant fddm_noise_t *n, const int4 area,
                        const int pw, const int width, const int height, const int row0,
                        const int phx, const int phy, const float lowest)
{
  AREA_OR_RETURN
  const int i = mad24(y, pw, x);
  const int row = y + row0;
  const int col = x - FDDM_PX;

  float sum = 0.0f;
  float weight = 0.0f;
  for(int d = -FDDM_RZ; d <= FDDM_RZ; d++)
  {
    if(row + d < 0 || row + d >= height) continue;
    sum += t->gz[abs(d)] * window[i + d * pw];
    weight += t->gz[abs(d)];
  }
  const float w = sum / weight;
  const float L = fmax(luma[i], 0.0f);
  float4 v = rgb[i];
  // 4 sigma, so noise alone gets one pixel in 30000 here
  if(w - L > 4.0f * fmax(n->wb * sqrt(n->a + n->b * L / n->wb), n->floor))
    v = _repair(v, mosaic, envelope, luma, t, n, w, col, row, pw, width, height, row0, phx, phy);
  v.w = 0.0f;
  write_imagef(out, (int2)(col, row), fmax(v, lowest));
}

kernel void fddm_output(global const float4 *rgb, write_only image2d_t out, const int4 area,
                        const int pw, const int row0, const float lowest)
{
  AREA_OR_RETURN
  write_imagef(out, (int2)(x - FDDM_PX, y + row0), fmax(rgb[mad24(y, pw, x)], lowest));
}

/*
    Color denoising, see fddm_denoise() in fddm.c. Its images hold L, S / (2L) and T / (2L) for
    each pixel.
*/

#define SIZE_OR_RETURN \
  const int x = get_global_id(0); \
  const int y = get_global_id(1); \
  if(x >= width || y >= height) return;

// noise variance of L and both color ratios for a local mean m
static inline float3 _color_noise(constant fddm_denoise_t *n, const int scale, const float3 m)
{
  constant fddm_noise_t *nn = &n->noise;
  constant fddm_scale_noise_t *ns = &n->scales[scale];
  const float Lp = fmax(m.x, 0.0f);
  const float Lf = fmax(m.x, nn->floor);
  const float r = m.y + 1.0f + m.z;
  const float b = m.y + 1.0f - m.z;
  const float g = (1.0f - n->lum[0] * r - n->lum[2] * b) / n->lum[1];
  const float vr = nn->gauss[0] + nn->poisson[0] * fmax(Lp + Lf * (r - 1.0f), 0.0f);
  const float vg = nn->gauss[1] + nn->poisson[1] * fmax(Lp + Lf * (g - 1.0f), 0.0f);
  const float vb = nn->gauss[2] + nn->poisson[2] * fmax(Lp + Lf * (b - 1.0f), 0.0f);
  const float vL = ns->L[0] * vr + ns->L[1] * vg + ns->L[2] * vb;
  const float vlp = ns->Llp[0] * vr + ns->Llp[1] * vg + ns->Llp[2] * vb;
  const float s2 = ns->C[0][0] * vr + ns->C[0][1] * vg + ns->C[0][2] * vb;
  const float d2 = ns->C[1][0] * vr + ns->C[1][1] * vg + ns->C[1][2] * vb;
  const float sl = ns->CLlp[0][0] * vr + ns->CLlp[0][1] * vg + ns->CLlp[0][2] * vb;
  const float dl = ns->CLlp[1][0] * vr + ns->CLlp[1][1] * vg + ns->CLlp[1][2] * vb;
  return (float3)(vL,
                  fmax(s2 + m.y * m.y * vlp - 2.0f * m.y * sl, 0.0f) / (Lf * Lf),
                  fmax(d2 + m.z * m.z * vlp - 2.0f * m.z * dl, 0.0f) / (Lf * Lf));
}

// means of 2x2 pixels
kernel void fddm_dn_half(read_only image2d_t in, global float *out, constant fddm_denoise_t *n,
                         const int iwidth, const int iheight, const int width, const int height)
{
  SIZE_OR_RETURN
  float4 sum = 0.0f;
  int count = 0;
  for(int j = 2 * y; j < min(2 * y + 2, iheight); j++)
    for(int i = 2 * x; i < min(2 * x + 2, iwidth); i++)
    {
      sum += readpixel(in, i, j);
      count++;
    }
  sum /= (float)count;
  const float L = n->lum[0] * sum.x + n->lum[1] * sum.y + n->lum[2] * sum.z;
  const float Lf = fmax(L, n->noise.floor);
  vstore3((float3)(L, (0.5f * (sum.x + sum.z) - L) / Lf, 0.5f * (sum.x - sum.z) / Lf), mad24(y, width, x), out);
}

// edge-avoiding blur
kernel void fddm_dn_blur(global const float *in, global float *out, constant fddm_denoise_t *n,
                         const int scale, const int step, const int width, const int height)
{
  SIZE_OR_RETURN
  const float b3[5] = { 1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f };
  const int i0 = mad24(y, width, x);
  const float3 c = vload3(i0, in);
  const float3 var = _color_noise(n, scale, c);
  const float Lf = n->noise.floor;
  // gaussians as powers of two
  const float e = FDDM_DN_EDGE_L_MIN * fmax(c.x, 1e-4f);
  const float3 k = 0.5f * 1.442695f
    / (float3)(fmax(FDDM_DN_EDGE_L * FDDM_DN_EDGE_L * var.x, e * e),
               fmax(FDDM_DN_EDGE_C * FDDM_DN_EDGE_C * var.y, 1e-12f),
               fmax(FDDM_DN_EDGE_C * FDDM_DN_EDGE_C * var.z, 1e-12f));
  float3 sum = 0.0f;
  float wsum = 0.0f;
  for(int j = 0; j < 5; j++)
  {
    const int row = _mirror(y + (j - 2) * step, height) * width;
    for(int i = 0; i < 5; i++)
    {
      const float3 v = vload3(row + _mirror(x + (i - 2) * step, width), in);
      const float3 d = v - c;
      const float w = b3[i] * b3[j] * fast_mexp2f(fmin(dot(k, d * d), 126.0f));
      // average the colors, not their ratios, which would turn gray at low signal
      const float wl = w * fmax(v.x, Lf);
      sum += (float3)(w * v.x, wl * v.y, wl * v.z);
      wsum += w;
    }
  }
  const float l = fmax(sum.x, Lf * wsum);
  vstore3((float3)(sum.x / wsum, sum.y / l, sum.z / l), i0, out);
}

kernel void fddm_dn_decimate(global const float *in, global float *out, const int iwidth,
                             const int width, const int height)
{
  SIZE_OR_RETURN
  vstore3(vload3(2 * (y * iwidth + x), in), mad24(y, width, x), out);
}

// how much of the shrinkage to apply, less where there is luminance detail
static inline float _keep(const float energy, const float var, const float detail)
{
  const float s0 = fmax(energy - var, 0.0f);
  const float d = s0 / fmax(s0 + var, 1e-20f) * detail;
  return 1.0f - FDDM_DN_PROTECT_MAX * (1.0f - exp(-d * d / fmax(FDDM_DN_PROTECT * var, 1e-20f)));
}

// energy of the luminance detail, and of the color details after a first shrinkage
kernel void fddm_dn_pilot(global const float *c0, global const float *c1, global float *pilot,
                          constant fddm_denoise_t *n, const int scale, const int width, const int height)
{
  SIZE_OR_RETURN
  float3 m2 = 0.0f;
  for(int j = -2; j <= 2; j++)
  {
    const int row = _mirror(y + j, height) * width;
    for(int i = -2; i <= 2; i++)
    {
      const int k = row + _mirror(x + i, width);
      const float3 d = vload3(k, c0) - vload3(k, c1);
      m2 += d * d;
    }
  }
  m2 /= 25.0f;

  const int i0 = mad24(y, width, x);
  const float3 mean = vload3(i0, c1);
  const float3 d = vload3(i0, c0) - mean;
  const float3 var = _color_noise(n, scale, mean);
  const float keep = _keep(m2.x, var.x, d.x);
  const float3 s2 = fmax(m2 - var, 0.0f);
  const float3 gain = s2 / fmax(s2 + FDDM_DN_LAMBDA * FDDM_DN_LAMBDA * var, 1e-20f);
  const float3 left = (1.0f - (1.0f - gain) * keep) * d;
  vstore3((float3)(d.x * d.x, left.y * left.y, left.z * left.z), i0, pilot);
}

// shrink the color details with the gains of the pilot and add what changed on the coarser
// scales. c1 gets replaced as in _fddm_dn_shrink(). cwidth is 0 without a coarser scale
kernel void fddm_dn_shrink(global const float *c0, global float *c1, global const float *coarse,
                           global const float *pilot, constant fddm_denoise_t *n, const int scale,
                           const int cwidth, const int cheight, const int width, const int height)
{
  SIZE_OR_RETURN
  float3 m2 = 0.0f;
  for(int j = -2; j <= 2; j++)
  {
    const int row = _mirror(y + j, height) * width;
    for(int i = -2; i <= 2; i++) m2 += vload3(row + _mirror(x + i, width), pilot);
  }
  m2 /= 25.0f;

  const int i0 = mad24(y, width, x);
  const float3 a = vload3(i0, c0);
  const float3 mean = vload3(i0, c1);
  const float3 d = a - mean;
  const float3 var = _color_noise(n, scale, mean);
  const float keep = _keep(m2.x, var.x, d.x);
  const float3 gain = m2 / fmax(m2 + FDDM_DN_LAMBDA2 * FDDM_DN_LAMBDA2 * var, 1e-20f);

  float3 change = 0.0f;
  if(cwidth == width && cheight == height)
    change = vload3(i0, coarse);
  else if(cwidth > 0)
  {
    // Catmull-Rom halfway between two pixels
    const float w[4] = { -0.0625f, 0.5625f, 0.5625f, -0.0625f };
    for(int j = 0; j < 4; j++)
    {
      const float wy = y & 1 ? w[j] : (j == 1 ? 1.0f : 0.0f);
      const int row = clamp(y / 2 - 1 + j, 0, cheight - 1) * cwidth;
      if(wy != 0.0f)
        for(int i = 0; i < 4; i++)
        {
          const float wx = x & 1 ? w[i] : (i == 1 ? 1.0f : 0.0f);
          if(wx != 0.0f) change += wy * wx * vload3(row + clamp(x / 2 - 1 + i, 0, cwidth - 1), coarse);
        }
    }
  }

  float3 o = change - (1.0f - gain) * keep * d;
  o.x = mean.x;
  if(scale == 0)
  {
    o.yz += a.yz;
    // no color can be negative
    const float dr = o.y + o.z;
    const float db = o.y - o.z;
    const float dg = -(n->lum[0] * dr + n->lum[2] * db) / n->lum[1];
    o.yz /= fmax(1.0f, -fmin(dr, fmin(dg, db)));
  }
  vstore3(o, i0, c1);
}

// give the pixels of a band their new color. fine is the input of the finest scale, color its result
kernel void fddm_dn_apply(global const float4 *rgb, write_only image2d_t out, global const float *fine,
                          global const float *color, constant fddm_denoise_t *n, const float strength,
                          const int hwidth, const int hheight, const int row0, const int width, const int height)
{
  SIZE_OR_RETURN
  const int row = y + row0;
  float4 o = rgb[mad24(y, width, x)];
  const float lr = n->lum[0];
  const float lg = n->lum[1];
  const float lb = n->lum[2];
  const float L = lr * o.x + lg * o.y + lb * o.z;
  const float Lp = fmax(L, 0.0f);
  constant fddm_noise_t *nn = &n->noise;
  const float slack = 4.0f * fmax(nn->wb * sqrt(nn->a + nn->b * Lp / nn->wb), nn->floor);

  // bilinear, with less weight for neighbors that are darker or brighter than the pixel
  float sumw = 0.0f;
  float2 sum = 0.0f;
  for(int j = 0; j < 2; j++)
    for(int i = 0; i < 2; i++)
    {
      const int k = clamp((row - 1 + 2 * j) >> 1, 0, hheight - 1) * hwidth
                  + clamp((x - 1 + 2 * i) >> 1, 0, hwidth - 1);
      const float w = ((row + j) & 1 ? 0.75f : 0.25f) * ((x + i) & 1 ? 0.75f : 0.25f);
      const float q = fmax(fine[3 * k], 0.0f);
      const float v = w * (fmin(q, Lp) + slack) / (fmax(q, Lp) + slack);
      sumw += v;
      sum += v * vload3(k, color).yz;
    }
  const float2 old = (float2)(0.5f * (o.x + o.z) - L, 0.5f * (o.x - o.z)) / fmax(L, nn->floor);
  const float2 c = old + strength * (sum / sumw - old);
  const float r = c.x + 1.0f + c.y;
  const float b = c.x + 1.0f - c.y;
  o = (float4)(Lp * r, Lp * (1.0f - lr * r - lb * b) / lg, Lp * b, 0.0f);
  write_imagef(out, (int2)(x, row), fmax(o, 0.0f));
}
