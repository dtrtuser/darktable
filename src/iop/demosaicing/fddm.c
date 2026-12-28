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
    Frequency-domain demosaicing by niklasiivari, ported from the separation,
    repair and color denoising shaders of the fddm module in vkdt
    (https://github.com/hanatos/vkdt), which come under this license:

    copyright 2019 johannes hanika

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are met:

    1. Redistributions of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.

    2. Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
    AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
    ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
    LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
    CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
    SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
    INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
    CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
    ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
    POSSIBILITY OF SUCH DAMAGE.
*/

/*
    The spectrum of a mosaic is the luminance around zero frequency plus the
    color differences S = R + B - 2L and T = R - B, modulated onto a few carrier
    frequencies that depend on the pattern (Alleysson et al. 2005, Dubois 2005,
    Rafinazari and Dubois 2014 for X-Trans). Each carrier is demodulated and low
    passed, its copies are averaged with less weight where luminance leaks into
    them, and the luminance is the photosite minus the offset of its color.
    The correction of color fringes on X-Trans is not part of vkdt.
*/

#define FDDM_TS 96     // tile size, even
#define FDDM_RZ 5      // radius of the color low pass
#define FDDM_RE 4      // largest radius of the leak smoothing
#define FDDM_RG 3      // radius of the guide blur
#define FDDM_RW 3      // radius of the slope window
#define FDDM_BORDER (FDDM_RZ + FDDM_RE)
#define FDDM_STRIDE (FDDM_TS + 2 * FDDM_BORDER)
#define FDDM_PLANE (FDDM_STRIDE * FDDM_STRIDE)
#define FDDM_NBLOCK (FDDM_TS / 2 + 1)
#define FDDM_MAXK 6    // carriers
#define FDDM_MAXF 6    // real planes of the row pass

// bandwidth of the color low pass as a fraction of the distance to the nearest carrier
#define FDDM_CHROMA 0.34f
// pulls the color-line slopes towards the plain ratio on flat areas
#define FDDM_SLOPE_FLOOR 0.0001f
// weight of the image gradient in the leak of a Bayer copy
#define FDDM_LEAK_GRADIENT 2.0f

static const float _fddm_gauss_guide[FDDM_RG + 1] = { 1.0f, 0.6065306597f, 0.1353352832f, 0.0111089965f };
static const float _fddm_gauss_slope[FDDM_RW + 1] = { 1.0f, 0.8824969026f, 0.6065306597f, 0.3246524674f };

typedef struct _fddm_pattern_t
{
  uint8_t color[6][6];
  float lum[3];                // share of each color in the pattern
  float carrier;               // distance to the nearest carrier
  int nf;                      // real planes of the row pass
  int ffreq[FDDM_MAXF];        // their frequency in sixths
  gboolean fimag[FDDM_MAXF];   // sine instead of cosine
  int nk;                      // carriers
  int kplane[FDDM_MAXK];       // plane of the real part, the imaginary one follows
  int ksign[FDDM_MAXK];        // sign of the imaginary part, 0 if there is none
  int kfy[FDDM_MAXK];          // vertical frequency in sixths
  float kinv[FDDM_MAXK][2];    // 1 / amplitude
  float kgain[FDDM_MAXK];      // squared amplitude
  int kgroup[FDDM_MAXK];       // 0: carries S, 1: carries T
  int rs;                      // leak smoothing
  float gs[FDDM_RE + 1];
} _fddm_pattern_t;

static const _fddm_pattern_t _fddm_bayer =
{
  .color = { { 0, 1, 0, 1, 0, 1 }, { 1, 2, 1, 2, 1, 2 }, { 0, 1, 0, 1, 0, 1 },
             { 1, 2, 1, 2, 1, 2 }, { 0, 1, 0, 1, 0, 1 }, { 1, 2, 1, 2, 1, 2 } },
  .lum = { 0.25f, 0.5f, 0.25f },
  .carrier = 0.5f,
  .nf = 2,
  .ffreq = { 0, 3 },
  .nk = 3,
  .kplane = { 1, 0, 1 },
  .kfy = { 0, 3, 3 },
  .kinv = { { 4.0f, 0.0f }, { 4.0f, 0.0f }, { 2.0f, 0.0f } },
  .kgain = { 0.0625f, 0.0625f, 0.25f },
  .kgroup = { 1, 1, 0 },
  .rs = 2,
  .gs = { 0.29208f, 0.23388f, 0.12008f }
};

static const _fddm_pattern_t _fddm_xtrans =
{
  .color = { { 1, 0, 1, 1, 2, 1 }, { 2, 1, 2, 0, 1, 0 }, { 1, 0, 1, 1, 2, 1 },
             { 1, 2, 1, 1, 0, 1 }, { 0, 1, 0, 2, 1, 2 }, { 1, 2, 1, 1, 0, 1 } },
  .lum = { 2.0f / 9.0f, 5.0f / 9.0f, 2.0f / 9.0f },
  .carrier = 1.0f / 3.0f,
  .nf = 6,
  .ffreq = { 0, 1, 1, 2, 2, 3 },
  .fimag = { FALSE, FALSE, TRUE, FALSE, TRUE, FALSE },
  .nk = 6,
  .kplane = { 3, 5, 0, 3, 3, 1 },
  .ksign = { 1, 0, 0, 1, -1, 1 },
  .kfy = { 0, 1, 2, 2, 2, 3 },
  .kinv = { { -5.0f, 8.660254038f }, { -3.0f, -5.196152423f }, { -5.0f, 8.660254038f },
            { 2.5f, 4.330127019f }, { -5.0f, 0.0f }, { 3.0f, 5.196152423f } },
  .kgain = { 0.01f, 1.0f / 36.0f, 0.01f, 0.04f, 0.04f, 1.0f / 36.0f },
  .kgroup = { 0, 1, 0, 0, 0, 1 },
  .rs = 4,
  .gs = { 0.15317f, 0.14489f, 0.12265f, 0.09290f, 0.06297f }
};

// everything that depends on the position in the pattern, per row phase and laid
// out along x so that a tile row can read it from its own phase onwards
#define FDDM_ROW (FDDM_STRIDE + 6)
typedef struct _fddm_tables_t
{
  int rz;                                          // radius where the low pass is cut
  float gz[FDDM_RZ + 1];                           // low pass
  float osc[FDDM_MAXF][FDDM_ROW];                  // row oscillators
  uint8_t color[6][FDDM_ROW];
  float mask[6][3][FDDM_ROW];                      // 1 where the photosite has the color
  float re[6][FDDM_MAXK][3][FDDM_ROW];             // what the low pass lets through of a
  float im[6][FDDM_MAXK][3][FDDM_ROW];             // flat field, per carrier and color
  float dc[6][3][FDDM_ROW];                        // ripple of the low passed mosaic
  float guide[6][3][FDDM_ROW];                     // 1 / sum of the guide blur's weights
  float slope[6][6][3];                            // 1 / sum of the slope window's weights
} _fddm_tables_t;

// exp(-i pi j / 3)
static inline void _fddm_osc(const int j, float o[2])
{
  static const float c[6] = { 1.0f, 0.5f, -0.5f, -1.0f, -0.5f, 0.5f };
  static const float s[6] = { 0.0f, -0.8660254038f, -0.8660254038f, 0.0f, 0.8660254038f, 0.8660254038f };
  o[0] = c[j % 6];
  o[1] = s[j % 6];
}

// offsets (r, g, b) - L from the color differences
static inline void _fddm_offsets(const float lum[3], const float S, const float T, float D[3])
{
  D[0] = 0.5f * (S + T);
  D[2] = 0.5f * (S - T);
  D[1] = -(lum[0] * D[0] + lum[2] * D[2]) / lum[1];
}

static void _fddm_init_tables(const _fddm_pattern_t *const p, _fddm_tables_t *const t)
{
  memset(t, 0, sizeof(*t));

  const float sigma = 1.0f / (2.0f * M_PI_F * FDDM_CHROMA * p->carrier);
  t->rz = MIN((int)ceilf(3.0f * sigma), FDDM_RZ);
  float sum = 0.0f;
  for(int i = 0; i <= t->rz; i++)
  {
    t->gz[i] = expf(-(float)(i * i) / (2.0f * sigma * sigma));
    sum += (i ? 2.0f : 1.0f) * t->gz[i];
  }
  for(int i = 0; i <= t->rz; i++) t->gz[i] /= sum;

  for(int f = 0; f < p->nf; f++)
    for(int x = 0; x < FDDM_ROW; x++)
    {
      float o[2];
      _fddm_osc(p->ffreq[f] * (x % 6), o);
      t->osc[f][x] = o[p->fimag[f] ? 1 : 0];
    }

  for(int py = 0; py < 6; py++) for(int px = 0; px < 6; px++)
  {
    float zr[FDDM_MAXK][3] = { { 0.0f } };
    float zi[FDDM_MAXK][3] = { { 0.0f } };
    float dc[3] = { 0.0f };
    for(int dy = -t->rz; dy <= t->rz; dy++) for(int dx = -t->rz; dx <= t->rz; dx++)
    {
      const int qx = (px + dx + 6) % 6;
      const int qy = (py + dy + 6) % 6;
      const int c = p->color[qy][qx];
      const float g = t->gz[abs(dx)] * t->gz[abs(dy)];
      dc[c] += g;
      for(int k = 0; k < p->nk; k++)
      {
        const int fx = p->ffreq[p->kplane[k]] * (p->ksign[k] < 0 ? 5 : 1);
        float o[2];
        _fddm_osc(fx * qx + p->kfy[k] * qy, o);
        zr[k][c] += g * (o[0] * p->kinv[k][0] - o[1] * p->kinv[k][1]);
        zi[k][c] += g * (o[0] * p->kinv[k][1] + o[1] * p->kinv[k][0]);
      }
    }

    // the correction works on colors which come from the uncorrected carriers
    // themselves: A maps true colors to those, so undo it
    float num[2][3] = { { 0.0f } };
    float den[2] = { 0.0f };
    for(int k = 0; k < p->nk; k++)
    {
      for_three_channels(c) num[p->kgroup[k]][c] += p->kgain[k] * zr[k][c];
      den[p->kgroup[k]] += p->kgain[k];
    }
    const int own = p->color[py][px];
    float A[9];
    for(int c = 0; c < 3; c++)
    {
      float D[3];
      _fddm_offsets(p->lum, num[0][c] / den[0], num[1][c] / den[1], D);
      for(int j = 0; j < 3; j++) A[3 * c + j] = (c == own ? 1.0f : 0.0f) - D[own] + D[j];
    }
    float Ai[9];
    if(mat3inv(Ai, A))
      for(int i = 0; i < 9; i++) Ai[i] = i % 4 ? 0.0f : 1.0f;

    float gn[3] = { 0.0f };
    float sn[3] = { 0.0f };
    for(int dy = -FDDM_RG; dy <= FDDM_RG; dy++) for(int dx = -FDDM_RG; dx <= FDDM_RG; dx++)
      gn[p->color[(py + dy + 6) % 6][(px + dx + 6) % 6]]
        += _fddm_gauss_guide[abs(dx)] * _fddm_gauss_guide[abs(dy)];
    for(int dy = -FDDM_RW; dy <= FDDM_RW; dy++) for(int dx = -FDDM_RW; dx <= FDDM_RW; dx++)
      sn[p->color[(py + dy + 6) % 6][(px + dx + 6) % 6]]
        += _fddm_gauss_slope[abs(dx)] * _fddm_gauss_slope[abs(dy)];

    for(int c = 0; c < 3; c++) t->slope[py][px][c] = 1.0f / sn[c];

    for(int x = px; x < FDDM_ROW; x += 6)
    {
      t->color[py][x] = own;
      for(int c = 0; c < 3; c++)
      {
        t->mask[py][c][x] = c == own ? 1.0f : 0.0f;
        t->dc[py][c][x] = dc[c] - p->lum[c];
        t->guide[py][c][x] = 1.0f / gn[c];
      }
      for(int k = 0; k < p->nk; k++)
      {
        const float ideal[3] = { p->kgroup[k] ? 1.0f : 1.0f - 2.0f * p->lum[0],
                                 p->kgroup[k] ? 0.0f : -2.0f * p->lum[1],
                                 p->kgroup[k] ? -1.0f : 1.0f - 2.0f * p->lum[2] };
        for(int c = 0; c < 3; c++)
        {
          float re = 0.0f;
          float im = 0.0f;
          for(int j = 0; j < 3; j++)
          {
            re += Ai[3 * c + j] * (zr[k][j] - ideal[j]);
            im += Ai[3 * c + j] * zi[k][j];
          }
          t->re[py][k][c][x] = re;
          t->im[py][k][c][x] = im;
        }
      }
    }
  }
}

// position of the sensor's top left photosite in the reference pattern
static gboolean _fddm_find_phase(const _fddm_pattern_t *const p,
                                 const uint32_t filters,
                                 const uint8_t (*const xtrans)[6],
                                 int *phx,
                                 int *phy)
{
  for(int oy = 0; oy < 6; oy++) for(int ox = 0; ox < 6; ox++)
  {
    gboolean match = TRUE;
    for(int i = 0; match && i < 36; i++)
    {
      const int c = fcol(i / 6, i % 6, filters, xtrans);
      match = (c == 3 ? 1 : c) == p->color[(i / 6 + oy) % 6][(i % 6 + ox) % 6];
    }
    if(match)
    {
      *phx = ox;
      *phy = oy;
      return TRUE;
    }
  }
  return FALSE;
}

// repeat whole pattern periods past the image edge so that colors stay in place
static inline int _fddm_wrap(int i, const int size)
{
  while(i < 0) i += 6;
  while(i >= size) i -= 6;
  return i;
}

// symmetric blur of n values along x, or along y with a step of one row
static inline void _fddm_blur(float *const restrict out,
                              const float *const restrict in,
                              const int step,
                              const float *const g,
                              const int radius,
                              const int n)
{
  for(int x = 0; x < n; x++) out[x] = g[0] * in[x];
  for(int i = 1; i <= radius; i++)
  {
    const float w = g[i];
    const float *const restrict a = in - i * step;
    const float *const restrict b = in + i * step;
    DT_OMP_SIMD()
    for(int x = 0; x < n; x++) out[x] += w * (a[x] + b[x]);
  }
}

typedef struct _fddm_buffers_t
{
  float DT_ALIGNED_ARRAY mosaic[FDDM_PLANE]; // aligns the size of the struct too
  float rows[FDDM_MAXF][FDDM_PLANE];
  float zr[FDDM_MAXK][FDDM_PLANE];    // demodulated carriers
  float zi[FDDM_MAXK][FDDM_PLANE];
  float leak[FDDM_MAXK][FDDM_PLANE];
  float tmp[FDDM_PLANE];
  float lowpass[FDDM_PLANE];          // low passed mosaic
  float guide[FDDM_PLANE];
  float guide_lp[FDDM_PLANE];
  float sums[FDDM_STRIDE][FDDM_NBLOCK][3][4];
  float slopes[FDDM_NBLOCK][FDDM_NBLOCK][3];
} _fddm_buffers_t;

// all planes share the mosaic's coordinates: the tile starts at (B, B)
static void _fddm_tile(const _fddm_pattern_t *const p,
                       const _fddm_tables_t *const t,
                       _fddm_buffers_t *const restrict b,
                       const float *const restrict in,
                       float *const restrict out,
                       const int width,
                       const int height,
                       const int left,
                       const int top,
                       const int phx,
                       const int phy)
{
  enum { B = FDDM_BORDER, W = FDDM_STRIDE };
  const int tw = MIN(FDDM_TS, width - left);
  const int th = MIN(FDDM_TS, height - top);
  const int mw = tw + 2 * B;
  const int mh = th + 2 * B;
  const int nk = p->nk;
  const gboolean is_xtrans = p->nf > 2;
  // pattern phase of the first mosaic column and row
  const int px = (left - B + phx + 12) % 6;
  const int py = (top - B + phy + 12) % 6;

  const gboolean inside = left >= B && left + tw + B <= width;
  for(int y = 0; y < mh; y++)
  {
    const float *const restrict src = in + (size_t)width * _fddm_wrap(top - B + y, height);
    float *const restrict m = b->mosaic + y * W;
    if(inside)
      memcpy(m, src + left - B, sizeof(float) * mw);
    else
      for(int x = 0; x < mw; x++) m[x] = src[_fddm_wrap(left - B + x, width)];
  }

  // demodulate and low pass along the rows
  const int zx0 = B - p->rs;
  const int zw = tw + 2 * p->rs;
  for(int y = 0; y < mh; y++)
  {
    const float *const restrict m = b->mosaic + y * W;
    for(int f = 0; f < p->nf; f++)
    {
      float DT_ALIGNED_ARRAY v[W];
      const float *const restrict osc = t->osc[f] + px;
      DT_OMP_SIMD()
      for(int x = 0; x < mw; x++) v[x] = m[x] * osc[x];
      _fddm_blur(b->rows[f] + y * W + zx0, v + zx0, 1, t->gz, t->rz, zw);
    }
  }

  // and along the columns
  for(int y = zx0; y < B + th + p->rs; y++)
  {
    const int phase = (py + y) % 6;
    const size_t o = y * W + zx0;
    _fddm_blur(b->lowpass + o, b->rows[0] + o, W, t->gz, t->rz, zw);

    float DT_ALIGNED_ARRAY num[2][W];
    float den[2] = { 0.0f };
    memset(num, 0, sizeof(num));
    for(int k = 0; k < nk; k++)
    {
      float *const restrict zr = b->zr[k] + o;
      float *const restrict zi = b->zi[k] + o;
      memset(zr, 0, sizeof(float) * zw);
      memset(zi, 0, sizeof(float) * zw);
      for(int d = -t->rz; d <= t->rz; d++)
      {
        float osc[2];
        _fddm_osc(p->kfy[k] * ((phase + d + 6) % 6), osc);
        // oscillator over the amplitude, times the weight of this row
        const float wr = t->gz[abs(d)] * (osc[0] * p->kinv[k][0] - osc[1] * p->kinv[k][1]);
        const float wi = t->gz[abs(d)] * (osc[0] * p->kinv[k][1] + osc[1] * p->kinv[k][0]);
        const float *const restrict re = b->rows[p->kplane[k]] + o + d * W;
        if(p->ksign[k])
        {
          const float *const restrict im = b->rows[p->kplane[k] + 1] + o + d * W;
          const float s = p->ksign[k];
          DT_OMP_SIMD()
          for(int x = 0; x < zw; x++)
          {
            zr[x] += wr * re[x] - s * wi * im[x];
            zi[x] += wi * re[x] + s * wr * im[x];
          }
        }
        else
        {
          DT_OMP_SIMD()
          for(int x = 0; x < zw; x++)
          {
            zr[x] += wr * re[x];
            zi[x] += wi * re[x];
          }
        }
      }
      float *const restrict n = num[p->kgroup[k]];
      const float gain = p->kgain[k];
      den[p->kgroup[k]] += gain;
      DT_OMP_SIMD()
      for(int x = 0; x < zw; x++) n[x] += gain * zr[x];
    }

    // take out what the low pass lets through of the mosaic of a flat field
    float DT_ALIGNED_ARRAY col[3][W];
    const float *const restrict m = b->mosaic + o;
    const float *const restrict mr = t->mask[phase][0] + px + zx0;
    const float *const restrict mg = t->mask[phase][1] + px + zx0;
    const float *const restrict mb = t->mask[phase][2] + px + zx0;
    const float is = 1.0f / den[0];
    const float it = 1.0f / den[1];
    const float lr = p->lum[0] / p->lum[1];
    const float lb = p->lum[2] / p->lum[1];
    DT_OMP_SIMD()
    for(int x = 0; x < zw; x++)
    {
      const float S = num[0][x] * is;
      const float T = num[1][x] * it;
      const float dr = 0.5f * (S + T);
      const float db = 0.5f * (S - T);
      const float dg = -(lr * dr + lb * db);
      const float L = m[x] - (mr[x] * dr + mg[x] * dg + mb[x] * db);
      col[0][x] = L + dr;
      col[1][x] = L + dg;
      col[2][x] = L + db;
    }
    for(int k = 0; k < nk; k++)
    {
      float *const restrict zr = b->zr[k] + o;
      float *const restrict zi = b->zi[k] + o;
      for(int c = 0; c < 3; c++)
      {
        const float *const restrict re = t->re[phase][k][c] + px + zx0;
        const float *const restrict im = t->im[phase][k][c] + px + zx0;
        const float *const restrict cc = col[c];
        DT_OMP_SIMD()
        for(int x = 0; x < zw; x++)
        {
          zr[x] -= cc[x] * re[x];
          zi[x] -= cc[x] * im[x];
        }
      }
    }

    // the true color difference is real: on X-Trans the imaginary part has leaked in from
    // the luminance. Bayer copies are real, so go by their energy and the image gradient
    if(is_xtrans)
    {
      for(int k = 0; k < nk; k++)
      {
        const float *const restrict zi = b->zi[k] + o;
        float *const restrict e = b->leak[k] + o;
        DT_OMP_SIMD()
        for(int x = 0; x < zw; x++) e[x] = zi[x] * zi[x];
      }
    }
    else
    {
      for(int k = 0; k < 2; k++)
      {
        const int s = k ? W : 1;
        const float *const restrict zr = b->zr[k] + o;
        float *const restrict e = b->leak[k] + o;
        DT_OMP_SIMD()
        for(int x = 0; x < zw; x++)
        {
          const float d = fabsf(m[x - s] - m[x + s]) + fabsf(2.0f * m[x] - m[x - 2 * s] - m[x + 2 * s]);
          e[x] = zr[x] * zr[x] + FDDM_LEAK_GRADIENT * d * d;
        }
      }
    }
  }

  const int nleak = is_xtrans ? nk : 2;
  for(int k = 0; k < nleak; k++)
  {
    for(int y = zx0; y < B + th + p->rs; y++)
      _fddm_blur(b->tmp + y * W + B, b->leak[k] + y * W + B, 1, p->gs, p->rs, tw);
    for(int y = B; y < B + th; y++)
      _fddm_blur(b->leak[k] + y * W + B, b->tmp + y * W + B, W, p->gs, p->rs, tw);
  }

  // the guide of the color lines is the mosaic blurred per color. it reaches past the
  // tile by the slope window, and one more pixel for the slope block after the tile
  const int gx0 = B - FDDM_RW;
  const int gw = tw + 2 * FDDM_RW + 1;
  memset(b->guide, 0, sizeof(b->guide));
  for(int c = 0; c < 3; c++)
  {
    for(int y = gx0 - FDDM_RG; y < MIN(mh, gx0 + th + 2 * FDDM_RW + 1 + FDDM_RG); y++)
    {
      float DT_ALIGNED_ARRAY v[W];
      const float *const restrict m = b->mosaic + y * W;
      const float *const restrict mask = t->mask[(py + y) % 6][c] + px;
      DT_OMP_SIMD()
      for(int x = 0; x < mw; x++) v[x] = m[x] * mask[x];
      _fddm_blur(b->tmp + y * W + gx0, v + gx0, 1, _fddm_gauss_guide, FDDM_RG, gw);
    }
    for(int y = gx0; y < gx0 + th + 2 * FDDM_RW + 1; y++)
    {
      float DT_ALIGNED_ARRAY v[W];
      _fddm_blur(v, b->tmp + y * W + gx0, W, _fddm_gauss_guide, FDDM_RG, gw);
      float *const restrict g = b->guide + y * W + gx0;
      const float *const restrict norm = t->guide[(py + y) % 6][c] + px + gx0;
      DT_OMP_SIMD()
      for(int x = 0; x < gw; x++) g[x] += v[x] * norm[x] * (1.0f / 3.0f);
    }
  }

  // least squares slope of each color against the guide, on every other pixel
  const int nbx = tw / 2 + 1;
  const int nby = th / 2 + 1;
  for(int y = gx0; y < gx0 + 2 * (nby - 1) + 2 * FDDM_RW + 1; y++)
  {
    const float *const restrict m = b->mosaic + y * W;
    const float *const restrict g = b->guide + y * W;
    const uint8_t *const restrict color = t->color[(py + y) % 6] + px;
    memset(b->sums[y], 0, sizeof(b->sums[y]));
    for(int bx = 0; bx < nbx; bx++)
      for(int d = -FDDM_RW; d <= FDDM_RW; d++)
      {
        const int x = B + 2 * bx + d;
        float *const restrict s = b->sums[y][bx][color[x]];
        const float w = _fddm_gauss_slope[abs(d)];
        const dt_aligned_pixel_t v = { g[x], m[x], g[x] * g[x], g[x] * m[x] };
        for_four_channels(c) s[c] += w * v[c];
      }
  }
  for(int by = 0; by < nby; by++)
    for(int bx = 0; bx < nbx; bx++)
    {
      float DT_ALIGNED_ARRAY s[12] = { 0.0f };
      for(int d = -FDDM_RW; d <= FDDM_RW; d++)
      {
        const float *const restrict r = &b->sums[B + 2 * by + d][bx][0][0];
        const float w = _fddm_gauss_slope[abs(d)];
        DT_OMP_SIMD()
        for(int i = 0; i < 12; i++) s[i] += w * r[i];
      }
      const float *const norm = t->slope[(py + B + 2 * by) % 6][(px + B + 2 * bx) % 6];
      for(int c = 0; c < 3; c++)
      {
        const float mg = s[4 * c] * norm[c];
        const float mm = s[4 * c + 1] * norm[c];
        const float cov = s[4 * c + 3] * norm[c] - mg * mm;
        const float var = s[4 * c + 2] * norm[c] - mg * mg;
        b->slopes[by][bx][c] = (cov + FDDM_SLOPE_FLOOR * mg * mm)
                             / (var + FDDM_SLOPE_FLOOR * mg * mg + 1e-12f);
      }
    }

  // low passed guide. the color low pass cut to this radius does better than the full one
  const int rl = MIN(t->rz, FDDM_RW);
  float ls = t->gz[0];
  for(int i = 1; i <= rl; i++) ls += 2.0f * t->gz[i];
  for(int y = B - rl; y < B + th + rl; y++)
    _fddm_blur(b->tmp + y * W + B, b->guide + y * W + B, 1, t->gz, rl, tw);
  for(int y = B; y < B + th; y++)
    _fddm_blur(b->guide_lp + y * W + B, b->tmp + y * W + B, W, t->gz, rl, tw);

  const float *const lum = p->lum;
  for(int y = 0; y < th; y++)
  {
    float *const restrict o = out + 4 * ((size_t)width * (top + y) + left);
    const int phase = (py + B + y) % 6;
    for(int x = 0; x < tw; x++)
    {
      const int i = (B + y) * W + B + x;
      const int xp = px + B + x;
      const int own = t->color[phase][xp];

      // average the copies, the more leak the less weight
      float num[2] = { 0.0f };
      float den[2] = { 0.0f };
      for(int k = 0; k < nk; k++)
      {
        const float w = k < nleak ? p->kgain[k] / fmaxf(b->leak[k][i], 1e-10f) : 1.0f;
        num[p->kgroup[k]] += w * b->zr[k][i];
        den[p->kgroup[k]] += w;
      }
      float D[3];
      _fddm_offsets(lum, num[0] / den[0], num[1] / den[1], D);
      const float L = b->mosaic[i] - D[own];
      const float Llp = b->lowpass[i] - (t->dc[phase][0][xp] * (L + D[0])
                                       + t->dc[phase][1][xp] * (L + D[1])
                                       + t->dc[phase][2][xp] * (L + D[2]));

      // the low passed color misses detail at color edges, which ends up in the luminance.
      // estimate it from how the colors vary against the guide and take it back out
      const float *const s00 = b->slopes[y / 2][x / 2];
      const float *const s11 = b->slopes[(y + 1) / 2][(x + 1) / 2];
      float a[3];
      for(int c = 0; c < 3; c++) a[c] = 0.5f * (s00[c] + s11[c]);
      const float h = b->guide[i] - b->guide_lp[i] / (ls * ls);
      const float Ln = L - (a[own] - (lum[0] * a[0] + lum[1] * a[1] + lum[2] * a[2])) * h;

      float rgb[3];
      for(int c = 0; c < 3; c++)
      {
        // color is kept as a ratio to the luminance so it doesn't bleed into the dark
        const float v = Llp > 1e-4f ? L * (Llp + D[c]) / Llp : L + D[c];
        rgb[c] = L > 1e-4f ? v * (Ln / L) : v + (Ln - L);
      }

      if(is_xtrans && Llp > 1e-4f)
      {
        // where the copies agree, rebuild the colors from the color lines directly
        float mu[2] = { 0.0f };
        float m2[2] = { 0.0f };
        float kd[2] = { 0.0f };
        for(int k = 0; k < nk; k++)
        {
          const float r = b->zr[k][i];
          mu[p->kgroup[k]] += p->kgain[k] * r;
          m2[p->kgroup[k]] += p->kgain[k] * r * r;
          kd[p->kgroup[k]] += p->kgain[k];
        }
        float signal = 0.0f;
        float total = 0.0f;
        for(int n = 0; n < 2; n++)
        {
          const float mean = mu[n] / kd[n];
          const float var = fmaxf(m2[n] / kd[n] - mean * mean, 0.0f);
          signal += fmaxf(mean * mean - var, 0.0f);
          total += mean * mean + var;
        }
        const float guard = CLIP(2.0f * signal / fmaxf(total, 1e-12f) - 1.0f);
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

      // negative values tell the repair where the low pass took on a brighter color
      for(int c = 0; c < 3; c++) o[4 * x + c] = rgb[c];
      o[4 * x + 3] = 0.0f;
    }
  }
}

/*
    The low passed color is a mean weighted by luminance, so dark pixels next to
    much brighter ones take on the wrong color and show as colored dots. Where the
    window of the low pass is brighter than a pixel by more than noise explains,
    fit the color again to the photosites on the pixel's own side of the edge, as
    ratios to an envelope of the mosaic, and blend both by their expected errors.
*/
#define FDDM_FT 64               // tile size of the repair
#define FDDM_FA (FDDM_RZ + 1)    // border around it
#define FDDM_FS (FDDM_FT + 2 * FDDM_FA)

typedef struct _fddm_repair_t
{
  float DT_ALIGNED_ARRAY rows[FDDM_FS * FDDM_FS];
  float window[FDDM_FT * FDDM_FT];     // low passed luminance
  float mosaic[FDDM_FS * FDDM_FS];
  float envelope[FDDM_FS * FDDM_FS];   // 3x3 median of the mosaic
  float loge[FDDM_FS * FDDM_FS];
} _fddm_repair_t;

typedef struct _fddm_noise_t
{
  float gauss[3];                // noise variance of a white balanced photosite is
  float poisson[3];              // gauss + poisson * value, per color
  float wb;                      // white balance of the luminance
  float a, b;                    // the same before white balance
  float floor;                   // luminance of the read noise
} _fddm_noise_t;

static void _fddm_noise_init(_fddm_noise_t *const n,
                             const _fddm_pattern_t *const p,
                             const float noise_a,
                             const float noise_b,
                             const float wb[3])
{
  n->a = noise_b;
  n->b = noise_a;
  n->wb = 0.0f;
  for(int c = 0; c < 3; c++)
  {
    n->gauss[c] = wb[c] * wb[c] * noise_b;
    n->poisson[c] = wb[c] * noise_a;
    n->wb += p->lum[c] * wb[c];
  }
  n->floor = MAX(sqrtf(noise_b) * n->wb, 1e-4f);
}

static inline float _fddm_noise_limit(const _fddm_noise_t *const n, const float L)
{
  // 4 sigma, so noise alone gets one pixel in 30000 here
  return 4.0f * MAX(n->wb * sqrtf(n->a + n->b * MAX(L, 0.0f) / n->wb), n->floor);
}

static inline float _fddm_median9(float v[9])
{
  for(int a = 0; a < 5; a++)
    for(int b = a + 1; b < 9; b++)
    {
      const float lo = MIN(v[a], v[b]);
      v[b] = MAX(v[a], v[b]);
      v[a] = lo;
    }
  return v[4];
}

static inline int _fddm_mirror(const int i, const int size)
{
  const int q = abs(i);
  return CLAMP(MIN(q, 2 * (size - 1) - q), 0, size - 1);
}

// new color of the pixel at x, y from its own side of the edge. m, e and le point to it in the
// mosaic, envelope and log envelope of the tile
static void _fddm_repair_pixel(const _fddm_pattern_t *const p,
                               const _fddm_noise_t *const n,
                               const float *const luma,
                               const float *const m,
                               const float *const e,
                               const float *const le,
                               const float window,
                               float *const rgb,
                               const int width,
                               const int height,
                               const int x,
                               const int y,
                               const int phx,
                               const int phy)
{
  enum { S = FDDM_FS, R = FDDM_RZ };
  // follow the edge: sigma R / 2 along it, down to one pixel across
  float jxx = 0.0f;
  float jyy = 0.0f;
  float jxy = 0.0f;
  float sx = 0.0f;
  float sy = 0.0f;
  for(int dy = -2; dy <= 2; dy++) for(int dx = -2; dx <= 2; dx++)
  {
    const float *const l = le + dy * S + dx;
    const float gx = l[1] - l[-1];
    const float gy = l[S] - l[-S];
    jxx += gx * gx;
    jyy += gy * gy;
    jxy += gx * gy;
    sx += gx;
    sy += gy;
  }
  const float trace = jxx + jyy;
  const float det = jxx * jyy - jxy * jxy;
  const float l1 = 0.5f * trace + sqrtf(MAX(0.25f * trace * trace - det, 0.0f));
  float ax = jxx >= jyy ? 1.0f : 0.0f;
  float ay = 1.0f - ax;
  if(fabsf(jxy) > 1e-12f)
  {
    const float len = sqrtf((l1 - jyy) * (l1 - jyy) + jxy * jxy);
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

  struct { float u, g, m, e, nv; int c; } tap[(2 * R + 1) * (2 * R + 1)];
  int taps = 0;
  // fit each color as a share K of the envelope, m = K e. the first pass also gets the
  // variance of the color itself
  float s0[3] = { 0.0f }, sm[3] = { 0.0f }, se[3] = { 0.0f }, smm[3] = { 0.0f };
  float sme[3] = { 0.0f }, see[3] = { 0.0f }, snv[3] = { 0.0f };
  for(int dy = MAX(-R, -y); dy <= MIN(R, height - 1 - y); dy++)
    for(int dx = MAX(-R, -x); dx <= MIN(R, width - 1 - x); dx++)
    {
      const float u = dx * ax + dy * ay;
      if(u > 0.5f) continue;
      const float v = dy * ax - dx * ay;
      const int c = p->color[(y + dy + phy) % 6][(x + dx + phx) % 6];
      const float g = expf(ku * u * u + kv * v * v);
      const float mm = m[dy * S + dx];
      const float ee = e[dy * S + dx];
      const float nv = MAX(n->gauss[c] + n->poisson[c] * MAX(mm, 0.0f), n->floor * n->floor);
      tap[taps].u = u;
      tap[taps].g = g;
      tap[taps].m = mm;
      tap[taps].e = ee;
      tap[taps].nv = nv;
      tap[taps++].c = c;
      s0[c] += g;
      sm[c] += g * mm;
      se[c] += g * ee;
      smm[c] += g * mm * mm;
      sme[c] += g * mm * ee;
      see[c] += g * ee * ee;
      snv[c] += g * nv;
    }
  float tau2[3];
  for(int c = 0; c < 3; c++)
  {
    if(s0[c] <= 0.0f || se[c] <= 0.0f) return;
    const float K = sm[c] / se[c];
    tau2[c] = MAX(smm[c] - 2.0f * K * sme[c] + K * K * see[c] - snv[c], 0.0f) / MAX(see[c], 1e-30f);
  }

  // second pass: least squares, weighted by noise plus color variance
  float a1[3] = { 0.0f }, a2[3] = { 0.0f }, a4[3] = { 0.0f }, a5[3] = { 0.0f }, a6[3] = { 0.0f };
  float bu[3] = { 0.0f }, buu[3] = { 0.0f }, bmu[3] = { 0.0f };
  int count[3] = { 0 };
  for(int i = 0; i < taps; i++)
  {
    const int c = tap[i].c;
    const float u = tap[i].u;
    const float mm = tap[i].m;
    const float ee = tap[i].e;
    const float w = tap[i].g / (tap[i].nv + tau2[c] * ee * ee);
    a1[c] += w * mm * ee;
    a2[c] += w * ee * ee;
    a4[c] += w * mm * mm;
    a5[c] += w * tap[i].nv;
    a6[c] += w * w * ee * ee * ee * ee;
    bu[c] += w * ee * ee * u;
    buu[c] += w * ee * ee * u * u;
    bmu[c] += w * mm * ee * u;
    count[c]++;
  }
  // a spread needs two photosites per color
  for(int c = 0; c < 3; c++) if(a2[c] <= 0.0f || count[c] < 2) return;

  const float *const W = p->lum;
  const float Kr[3] = { a1[0] / a2[0], a1[1] / a2[1], a1[2] / a2[2] };
  const float nK = W[0] * Kr[0] + W[1] * Kr[1] + W[2] * Kr[2];
  if(nK <= 0.0f) return;
  const float K[3] = { Kr[0] / nK, Kr[1] / nK, Kr[2] / nK };
  const int own = p->color[(y + phy) % 6][(x + phx) % 6];
  if(K[own] <= 0.0f) return;

  // expected error of the fit: color and fit variance at their 95% bound (Wilson-Hilferty)
  // plus the bias, in rgb and in L
  float ec[3];
  for(int c = 0; c < 3; c++)
  {
    const float sp = MAX(a4[c] - 2.0f * Kr[c] * a1[c] + Kr[c] * Kr[c] * a2[c], 0.0f) / a2[c];
    const float ne = a2[c] * a2[c] / MAX(a6[c], 1e-30f);
    const float dof = MAX(ne - 1.0f, 1e-3f);
    const float wh = 1.0f - 2.0f / (9.0f * dof) - 1.6449f * sqrtf(2.0f / (9.0f * dof));
    const float chi = dof * MAX(wh * wh * wh, 1e-6f);
    const float de = a2[c] * buu[c] - bu[c] * bu[c];
    const float bias = de > 1e-6f * a2[c] * buu[c]
      ? (a2[c] * bmu[c] - bu[c] * a1[c]) / MAX(de, 1e-30f) * bu[c] / a2[c]
      : 0.0f;
    ec[c] = ((MAX(sp - a5[c] / a2[c], 0.0f) * ne + sp) / chi + bias * bias) / (nK * nK);
  }
  const float KK = K[0] * K[0] + K[1] * K[1] + K[2] * K[2];
  const float efit = ec[0] + ec[1] + ec[2] + KK * ec[own] / (K[own] * K[own]);

  // and of the low passed color, from the pixel's share of the window's luminance
  float l9[9];
  for(int i = 0; i < 9; i++)
    l9[i] = MAX(luma[(size_t)width * CLAMP(y + i / 3 - 1, 0, height - 1) + CLAMP(x + i % 3 - 1, 0, width - 1)], 0.0f);
  const float q = MIN((_fddm_median9(l9) + 4.0f * n->floor) / (window + 4.0f * n->floor), 1.0f);
  const float L = MAX(W[0] * rgb[0] + W[1] * rgb[1] + W[2] * rgb[2], n->floor);
  float dist = 0.0f;
  float limit = 0.0f;
  for(int c = 0; c < 3; c++)
  {
    const float d = CLAMP(K[c], 0.0f, 1.0f / W[c]) - CLAMP(rgb[c] / L, 0.0f, 1.0f / W[c]);
    dist += d * d;
    limit += 1.0f / (W[c] * W[c]);
  }
  const float elow = MIN((1.0f - q) * (1.0f - q) / (q * q) * dist, limit);
  const float blend = elow / MAX(elow + efit, 1e-30f);
  const float scale = m[0] / K[own];
  for(int c = 0; c < 3; c++) rgb[c] += blend * (scale * K[c] - rgb[c]);
}

static void _fddm_repair_tile(const _fddm_pattern_t *const p,
                              const _fddm_tables_t *const t,
                              const _fddm_noise_t *const n,
                              _fddm_repair_t *const restrict b,
                              const float *const restrict in,
                              const float *const restrict luma,
                              float *const restrict out,
                              const int width,
                              const int height,
                              const int left,
                              const int top,
                              const int phx,
                              const int phy)
{
  enum { A = FDDM_FA, S = FDDM_FS, T = FDDM_FT };
  const int tw = MIN(T, width - left);
  const int th = MIN(T, height - top);
  const int rz = t->rz;

  // blur the luminance like the color low pass, without the negative dots and what lies
  // outside the image
  const int y0 = MAX(top - rz, 0);
  const int y1 = MIN(top + th + rz, height);
  for(int y = y0; y < y1; y++)
  {
    const float *const restrict l = luma + (size_t)width * y;
    float DT_ALIGNED_ARRAY v[S];
    float DT_ALIGNED_ARRAY w[S];
    for(int x = 0; x < tw + 2 * A; x++)
    {
      const int q = left - A + x;
      const gboolean valid = q >= 0 && q < width && l[q] >= 0.0f;
      v[x] = valid ? l[q] : 0.0f;
      w[x] = valid ? 1.0f : 0.0f;
    }
    float DT_ALIGNED_ARRAY wsum[S];
    float *const restrict r = b->rows + (y - top + A) * S;
    _fddm_blur(r, v + A, 1, t->gz, rz, tw);
    _fddm_blur(wsum, w + A, 1, t->gz, rz, tw);
    for(int x = 0; x < tw; x++) r[x] = wsum[x] > 0.0f ? r[x] / wsum[x] : 0.0f;
  }
  gboolean any = FALSE;
  for(int y = 0; y < th; y++)
  {
    float *const restrict w = b->window + y * T;
    float sum = 0.0f;
    memset(w, 0, sizeof(float) * tw);
    for(int d = -rz; d <= rz; d++)
    {
      if(top + y + d < 0 || top + y + d >= height) continue;
      const float g = t->gz[abs(d)];
      const float *const restrict r = b->rows + (y + d + A) * S;
      for(int x = 0; x < tw; x++) w[x] += g * r[x];
      sum += g;
    }
    const float *const restrict l = luma + (size_t)width * (top + y) + left;
    for(int x = 0; x < tw; x++)
    {
      const float L = MAX(l[x], 0.0f);
      w[x] /= sum;
      any |= w[x] - L > _fddm_noise_limit(n, L);
    }
  }
  if(!any) return;

  for(int y = 0; y < th + 2 * A; y++)
  {
    const float *const restrict src = in + (size_t)width * _fddm_mirror(top - A + y, height);
    for(int x = 0; x < tw + 2 * A; x++)
      b->mosaic[y * S + x] = src[_fddm_mirror(left - A + x, width)];
  }
  for(int y = 1; y < th + 2 * A - 1; y++)
    for(int x = 1; x < tw + 2 * A - 1; x++)
    {
      const float *const m = b->mosaic + y * S + x;
      float v[9] = { m[-S - 1], m[-S], m[-S + 1], m[-1], m[0], m[1], m[S - 1], m[S], m[S + 1] };
      b->envelope[y * S + x] = _fddm_median9(v);
      // with black level noise the median can fall below zero by more than the offset
      b->loge[y * S + x] = logf(MAX(b->envelope[y * S + x] + 4.0f * n->floor, 1e-6f));
    }

  for(int y = 0; y < th; y++)
    for(int x = 0; x < tw; x++)
    {
      const size_t k = (size_t)width * (top + y) + left + x;
      const float L = MAX(luma[k], 0.0f);
      const float window = b->window[y * T + x];
      if(window - L <= _fddm_noise_limit(n, L)) continue;
      const int i = (y + A) * S + x + A;
      _fddm_repair_pixel(p, n, luma, b->mosaic + i, b->envelope + i, b->loge + i, window,
                         out + 4 * k, width, height, left + x, top + y, phx, phy);
    }
}

/*
    Color that changes faster than the low pass, mostly the fringes of lateral
    chromatic aberration, ends up in the luminance as a pattern of the photosites
    along edges. There the luminance varies little along the edge, so each color's
    photosites have to agree on it. Where most of the variation along the edge is
    between the colors, their mean deviations are moved back into the color. Only
    done for X-Trans: on Bayer it gains less and harms images without fringes.
*/
#define FDDM_LR 5                  // radius of the window along the edge
#define FDDM_LA (2 * FDDM_LR)      // tile border: the window of the window
#define FDDM_LS (FDDM_FT + 2 * FDDM_LA)
#define FDDM_LD 12                 // directions
#define FDDM_LTAPS ((2 * FDDM_LR + 1) * (2 * FDDM_LR + 1))
#define FDDM_LG1 3                 // radii of the blurs for the direction
#define FDDM_LG2 4
#define FDDM_LMIN 0.2f             // fraction of the variation between the colors where the
#define FDDM_LMAX 0.5f             // correction starts, and where it is complete

static const float _fddm_gauss_edge[FDDM_LG1 + 1] = { 1.0f, 0.6065306597f, 0.1353352832f, 0.0111089965f };
static const float _fddm_gauss_tensor[FDDM_LG2 + 1] = { 1.0f, 0.8007374029f, 0.4111122905f, 0.1353352832f, 0.0285655008f };

typedef struct _fddm_lines_t
{
  int n[FDDM_LD];                  // photosites in the window
  int offset[FDDM_LD][FDDM_LTAPS]; // in a tile
  int8_t dx[FDDM_LD][FDDM_LTAPS];
  int8_t dy[FDDM_LD][FDDM_LTAPS];
  float w[FDDM_LD][FDDM_LTAPS];
  float norm[FDDM_LD][6][6][3];    // sum of the weights of each color
} _fddm_lines_t;

typedef struct _fddm_fringe_t
{
  float DT_ALIGNED_ARRAY luma[FDDM_LS * FDDM_LS];
  float tmp[FDDM_LS * FDDM_LS];
  float blur[FDDM_LS * FDDM_LS];
  float tensor[3][FDDM_LS * FDDM_LS];
  float residual[FDDM_LS * FDDM_LS];
  uint8_t dir[FDDM_FT * FDDM_FT];
} _fddm_fringe_t;

static void _fddm_init_lines(const _fddm_pattern_t *const p, _fddm_lines_t *const l)
{
  memset(l, 0, sizeof(_fddm_lines_t));
  for(int d = 0; d < FDDM_LD; d++)
  {
    const float dirx = cosf(d * M_PI_F / FDDM_LD);
    const float diry = sinf(d * M_PI_F / FDDM_LD);
    float sum = 0.0f;
    int n = 0;
    for(int y = -FDDM_LR; y <= FDDM_LR; y++)
      for(int x = -FDDM_LR; x <= FDDM_LR; x++)
      {
        // deviations of 2 pixels along the edge and half a pixel across
        const float along = (x * dirx + y * diry) / 2.0f;
        const float across = (y * dirx - x * diry) / 0.5f;
        const float w = expf(-0.5f * (along * along + across * across));
        if(w < 0.02f) continue;
        l->offset[d][n] = y * FDDM_LS + x;
        l->dx[d][n] = x;
        l->dy[d][n] = y;
        l->w[d][n++] = w;
        sum += w;
      }
    l->n[d] = n;
    for(int i = 0; i < n; i++)
    {
      l->w[d][i] /= sum;
      for(int y = 0; y < 6; y++)
        for(int x = 0; x < 6; x++)
          l->norm[d][y][x][p->color[(y + l->dy[d][i] + 6) % 6][(x + l->dx[d][i] + 6) % 6]] += l->w[d][i];
    }
  }
}

static void _fddm_fringe_tile(const _fddm_pattern_t *const p,
                              const _fddm_lines_t *const l,
                              _fddm_fringe_t *const restrict b,
                              const float *const restrict luma,
                              float *const restrict out,
                              const int width,
                              const int height,
                              const int left,
                              const int top,
                              const int phx,
                              const int phy)
{
  enum { A = FDDM_LA, S = FDDM_LS, T = FDDM_FT, R = FDDM_LR };
  const int tw = MIN(T, width - left);
  const int th = MIN(T, height - top);
  // pattern phase of the first column and row with the border
  const int px = (left - A + phx + 12) % 6;
  const int py = (top - A + phy + 12) % 6;

  for(int y = 0; y < th + 2 * A; y++)
  {
    const float *const restrict src = luma + (size_t)width * _fddm_wrap(top - A + y, height);
    for(int x = 0; x < tw + 2 * A; x++) b->luma[y * S + x] = src[_fddm_wrap(left - A + x, width)];
  }

  // direction of the edges from the structure tensor
  const int g0 = A - FDDM_LG2 - 1;
  const int gw = tw + 2 * (FDDM_LG2 + 1);
  const int gh = th + 2 * (FDDM_LG2 + 1);
  for(int y = g0 - FDDM_LG1; y < g0 + gh + FDDM_LG1; y++)
    _fddm_blur(b->tmp + y * S + g0, b->luma + y * S + g0, 1, _fddm_gauss_edge, FDDM_LG1, gw);
  for(int y = g0; y < g0 + gh; y++)
    _fddm_blur(b->blur + y * S + g0, b->tmp + y * S + g0, S, _fddm_gauss_edge, FDDM_LG1, gw);
  for(int y = g0 + 1; y < g0 + gh - 1; y++)
  {
    const float *const restrict v = b->blur + y * S;
    float *const restrict xx = b->tensor[0] + y * S;
    float *const restrict yy = b->tensor[1] + y * S;
    float *const restrict xy = b->tensor[2] + y * S;
    DT_OMP_SIMD()
    for(int x = g0 + 1; x < g0 + gw - 1; x++)
    {
      const float gx = v[x - S + 1] - v[x - S - 1] + 2.0f * (v[x + 1] - v[x - 1]) + v[x + S + 1] - v[x + S - 1];
      const float gy = v[x + S - 1] - v[x - S - 1] + 2.0f * (v[x + S] - v[x - S]) + v[x + S + 1] - v[x - S + 1];
      xx[x] = gx * gx;
      yy[x] = gy * gy;
      xy[x] = gx * gy;
    }
  }
  for(int k = 0; k < 3; k++)
  {
    for(int y = g0 + 1; y < g0 + gh - 1; y++)
      _fddm_blur(b->tmp + y * S + A, b->tensor[k] + y * S + A, 1, _fddm_gauss_tensor, FDDM_LG2, tw);
    for(int y = A; y < A + th; y++)
      _fddm_blur(b->tensor[k] + y * S + A, b->tmp + y * S + A, S, _fddm_gauss_tensor, FDDM_LG2, tw);
  }
  int count[FDDM_LD] = { 0 };
  for(int y = 0; y < th; y++)
    for(int x = 0; x < tw; x++)
    {
      const int i = (y + A) * S + x + A;
      // the edge is at a right angle to the gradient
      const float angle = 0.5f * atan2f(2.0f * b->tensor[2][i], b->tensor[0][i] - b->tensor[1][i]) + 0.5f * M_PI_F;
      const int d = (int)(angle * (FDDM_LD / M_PI_F) + 0.5f) % FDDM_LD;
      b->dir[y * T + x] = d;
      count[d]++;
    }

  for(int d = 0; d < FDDM_LD; d++)
  {
    if(!count[d]) continue;
    const int n = l->n[d];
    const int *const offset = l->offset[d];
    const float *const w = l->w[d];

    // what differs from the mean along the edge
    for(int y = A - R; y < A + th + R; y++)
    {
      const float *const restrict v = b->luma + y * S;
      float *const restrict r = b->residual + y * S;
      memcpy(r + A - R, v + A - R, sizeof(float) * (tw + 2 * R));
      for(int k = 0; k < n; k++)
      {
        const float *const restrict q = v + offset[k];
        const float wk = w[k];
        DT_OMP_SIMD()
        for(int x = A - R; x < A + tw + R; x++) r[x] -= wk * q[x];
      }
    }

    for(int y = 0; y < th; y++)
    {
      float *const restrict o = out + 4 * ((size_t)width * (top + y) + left);
      const int phase = (py + A + y) % 6;
      for(int x = 0; x < tw; x++)
      {
        if(b->dir[y * T + x] != d) continue;
        const float *const restrict r = b->residual + (y + A) * S + x + A;
        const int xp = (px + A + x) % 6;
        float e[3] = { 0.0f };
        float total = 0.0f;
        for(int k = 0; k < n; k++)
        {
          const float v = r[offset[k]];
          const float wv = w[k] * v;
          e[p->color[(phase + l->dy[d][k] + 6) % 6][(xp + l->dx[d][k] + 6) % 6]] += wv;
          total += wv * v;
        }
        const float *const norm = l->norm[d][phase][xp];
        float between = 0.0f;
        for(int c = 0; c < 3; c++)
        {
          const float mean = e[c] / MAX(norm[c], 1e-4f);
          between += e[c] * mean;
          e[c] = mean;
        }
        const float f = CLIP((between / MAX(total, 1e-12f) - FDDM_LMIN) / (FDDM_LMAX - FDDM_LMIN));
        const float blend = f * f * (3.0f - 2.0f * f);
        const float own = e[p->color[phase][xp]];
        for(int c = 0; c < 3; c++) o[4 * x + c] += blend * (e[c] - own);
      }
    }
  }
}

static gboolean _fddm_fringes(const _fddm_pattern_t *const p,
                              const float *const restrict luma,
                              float *const restrict out,
                              const int width,
                              const int height,
                              const int phx,
                              const int phy)
{
  _fddm_lines_t *const lines = dt_alloc_aligned(sizeof(_fddm_lines_t));
  size_t padded_size;
  _fddm_fringe_t *const buffers = dt_alloc_perthread(1, sizeof(_fddm_fringe_t), &padded_size);
  const gboolean ok = lines && buffers;
  if(ok)
  {
    _fddm_init_lines(p, lines);
    DT_OMP_FOR(collapse(2))
    for(int top = 0; top < height; top += FDDM_FT)
      for(int left = 0; left < width; left += FDDM_FT)
        _fddm_fringe_tile(p, lines, dt_get_perthread(buffers, padded_size),
                          luma, out, width, height, left, top, phx, phy);
  }
  dt_free_align(lines);
  dt_free_align(buffers);
  return ok;
}

static void _fddm_luma(const _fddm_pattern_t *const p,
                       const float *const restrict in,
                       float *const restrict luma,
                       const size_t npixels)
{
  const float *const lum = p->lum;
  DT_OMP_FOR()
  for(size_t k = 0; k < npixels; k++)
    luma[k] = lum[0] * in[4 * k] + lum[1] * in[4 * k + 1] + lum[2] * in[4 * k + 2];
}

// the variance of a photosite before white balance is noise_a * value + noise_b. if both are zero
// the repair is skipped, as it can't tell a dark pixel from noise.
// the output can be negative: call fddm_denoise() if wanted and then clip it.
// returns FALSE if the pattern is neither Bayer nor X-Trans, or there is no memory
static gboolean fddm_demosaic(float *const restrict out,
                              const float *const restrict in,
                              const int width,
                              const int height,
                              const uint32_t filters,
                              const uint8_t (*const xtrans)[6],
                              const float noise_a,
                              const float noise_b,
                              const float wb[3])
{
  const _fddm_pattern_t *const pattern = filters == 9u ? &_fddm_xtrans : &_fddm_bayer;
  int phx = 0;
  int phy = 0;
  if(!_fddm_find_phase(pattern, filters, xtrans, &phx, &phy))
  {
    dt_print(DT_DEBUG_ALWAYS, "[demosaic] FDDM doesn't know this color filter pattern");
    return FALSE;
  }

  _fddm_tables_t *const tables = dt_alloc_aligned(sizeof(_fddm_tables_t));
  size_t padded_size;
  _fddm_buffers_t *const buffers = dt_alloc_perthread(1, sizeof(_fddm_buffers_t), &padded_size);
  if(!tables || !buffers)
  {
    dt_print(DT_DEBUG_ALWAYS, "[demosaic] not able to allocate FDDM buffers");
    dt_free_align(tables);
    dt_free_align(buffers);
    return FALSE;
  }
  _fddm_init_tables(pattern, tables);

  DT_OMP_FOR(collapse(2))
  for(int top = 0; top < height; top += FDDM_TS)
    for(int left = 0; left < width; left += FDDM_TS)
      _fddm_tile(pattern, tables, dt_get_perthread(buffers, padded_size),
                 in, out, width, height, left, top, phx, phy);

  dt_free_align(buffers);

  const gboolean do_fringes = filters == 9u;
  const gboolean do_repair = noise_a > 0.0f || noise_b > 0.0f;
  const size_t npixels = (size_t)width * height;
  float *const luma = do_fringes || do_repair ? dt_alloc_align_float(npixels) : NULL;
  if(luma) _fddm_luma(pattern, out, luma, npixels);

  if(do_fringes)
  {
    if(luma && _fddm_fringes(pattern, luma, out, width, height, phx, phy))
      _fddm_luma(pattern, out, luma, npixels);
    else
      dt_print(DT_DEBUG_ALWAYS, "[demosaic] not able to allocate FDDM fringe buffers");
  }

  if(do_repair)
  {
    _fddm_noise_t noise;
    _fddm_noise_init(&noise, pattern, noise_a, noise_b, wb);

    _fddm_repair_t *const repair = dt_alloc_perthread(1, sizeof(_fddm_repair_t), &padded_size);
    if(luma && repair)
    {
      // edges cluster, so hand out the tiles on demand
      DT_OMP_PRAGMA(parallel for default(firstprivate) schedule(dynamic) collapse(2)
                    num_threads(darktable.num_openmp_threads))
      for(int top = 0; top < height; top += FDDM_FT)
        for(int left = 0; left < width; left += FDDM_FT)
          _fddm_repair_tile(pattern, tables, &noise, dt_get_perthread(repair, padded_size),
                            in, luma, out, width, height, left, top, phx, phy);
    }
    else
      dt_print(DT_DEBUG_ALWAYS, "[demosaic] not able to allocate FDDM repair buffers");
    dt_free_align(repair);
  }
  dt_free_align(luma);
  dt_free_align(tables);
  return TRUE;
}

/*
    Color denoising: Wiener shrinkage on edge-avoiding a-trous wavelets (Condat 2010,
    Dammertz et al. 2010) of the color relative to L, on a pyramid that starts at half
    resolution. Each scale is shrunk twice, the second time with the gains of the first
    result. The noise of the photosites is carried through the weights of the separation
    to every scale. vkdt also undoes the clipping of shadows at black here, which our raw
    data doesn't have, and it interpolates the result without looking at L. Dark pixels
    beside bright ones can have wild color ratios, which then show on the bright ones.
*/
#define FDDM_DN_SCALES 10        // at most this many
#define FDDM_DN_EXACT 4          // the noise of coarser ones is extrapolated
#define FDDM_DN_MIN 32           // smallest side of a scale
#define FDDM_DN_PAD 4            // largest reach of a filter within a scale
#define FDDM_DN_LAMBDA 3.0f      // Wiener lambda of the first pass, in noise deviations
#define FDDM_DN_LAMBDA2 5.0f     // and of the second one
#define FDDM_DN_PROTECT 32.0f    // keep color where luminance detail exceeds sqrt(32) deviations,
#define FDDM_DN_PROTECT_MAX 0.5f // at most halfway as neutral detail gets false color otherwise
#define FDDM_DN_EDGE_L 6.0f      // deviations of L that stop the blur
#define FDDM_DN_EDGE_L_MIN 0.2f  // but at least this fraction of L
#define FDDM_DN_EDGE_C 5.0f      // deviations of the color that stop the blur

static const float _fddm_b3[5] = { 1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f };

// variance of the wavelet details at one scale, per unit variance of the photosites of each color
typedef struct _fddm_scale_noise_t
{
  float L[3];
  float Llp[3];     // low passed luminance
  float C[2][3];    // S / 2 and T / 2
  float CLlp[2][3]; // their covariance with the low passed luminance
} _fddm_scale_noise_t;

// planes: L, S / (2L), T / (2L)
typedef struct _fddm_image_t
{
  float *data;
  int width;
  int height;
} _fddm_image_t;

static inline float *_fddm_row(const _fddm_image_t *const m, const int plane, const int y)
{
  return m->data + ((size_t)m->height * plane + y) * m->width;
}

static gboolean _fddm_image_alloc(_fddm_image_t *const m, const int width, const int height)
{
  m->width = width;
  m->height = height;
  m->data = dt_alloc_align_float((size_t)3 * width * height);
  return m->data != NULL;
}

#define FDDM_TAPS (2 * FDDM_RZ + 1)
#define FDDM_LAGS (4 * FDDM_RZ + 1)
#define FDDM_KR 61               // radius of the coarsest exact kernel

static void _fddm_scale_noise(const _fddm_pattern_t *const p,
                              const _fddm_tables_t *const t,
                              const _fddm_noise_t *const n,
                              const int phx,
                              const int phy,
                              _fddm_scale_noise_t scales[FDDM_DN_SCALES])
{
  enum { R = FDDM_RZ, N = FDDM_TAPS, NL = FDDM_LAGS, KR = FDDM_KR, NP = FDDM_DN_EXACT };
  const gboolean is_xtrans = p->nf > 2;
  memset(scales, 0, sizeof(_fddm_scale_noise_t) * FDDM_DN_SCALES);

  // what each carrier sees of a photosite, for all positions in the pattern
  float zr[36][N][N][FDDM_MAXK];
  float zi[36][N][N][FDDM_MAXK];
  float leak[FDDM_MAXK] = { 0.0f };
  for(int a = 0; a < 36; a++) for(int j = 0; j < N; j++) for(int i = 0; i < N; i++)
  {
    const int px = (a % 6 + phx) % 6;
    const int py = (a / 6 + phy) % 6;
    const int qx = (px + i - R + 6) % 6;
    const int qy = (py + j - R + 6) % 6;
    const float g = t->gz[abs(i - R)] * t->gz[abs(j - R)];
    float num[2] = { 0.0f };
    float den[2] = { 0.0f };
    for(int k = 0; k < p->nk; k++)
    {
      const int fx = p->ffreq[p->kplane[k]] * (p->ksign[k] < 0 ? 5 : 1);
      float o[2];
      _fddm_osc(fx * qx + p->kfy[k] * qy, o);
      zr[a][j][i][k] = g * (o[0] * p->kinv[k][0] - o[1] * p->kinv[k][1]);
      zi[a][j][i][k] = is_xtrans ? g * (o[0] * p->kinv[k][1] + o[1] * p->kinv[k][0]) : 0.0f;
      num[p->kgroup[k]] += p->kgain[k] * zr[a][j][i][k];
      den[p->kgroup[k]] += p->kgain[k];
    }
    // the flat field correction works on the uncorrected color
    float D[3];
    _fddm_offsets(p->lum, num[0] / den[0], num[1] / den[1], D);
    const float own = D[p->color[py][px]] - (i == R && j == R ? 1.0f : 0.0f);
    const int c = p->color[qy][qx];
    const float var = MAX(n->gauss[c] + n->poisson[c] * 0.1f, 1e-12f);
    for(int k = 0; k < p->nk; k++)
    {
      for(int l = 0; l < 3; l++)
      {
        zr[a][j][i][k] -= (D[l] - own) * t->re[py][k][l][px];
        if(is_xtrans) zi[a][j][i][k] -= (D[l] - own) * t->im[py][k][l][px];
      }
      // S has a single copy on Bayer
      const float e = is_xtrans ? zi[a][j][i][k] : k < 2 ? zr[a][j][i][k] : 0.0f;
      leak[k] += var * e * e;
    }
  }

  // weights of a photosite in L, S, T, the low passed L, and its sums with S and T
  float w[6][36][N][N];
  for(int a = 0; a < 36; a++) for(int j = 0; j < N; j++) for(int i = 0; i < N; i++)
  {
    const int px = (a % 6 + phx) % 6;
    const int py = (a / 6 + phy) % 6;
    float num[2] = { 0.0f };
    float den[2] = { 0.0f };
    for(int k = 0; k < p->nk; k++)
    {
      const float gain = p->kgain[k] / MAX(leak[k], 1e-30f);
      num[p->kgroup[k]] += gain * zr[a][j][i][k];
      den[p->kgroup[k]] += gain;
    }
    const float S = num[0] / den[0];
    const float T = num[1] / den[1];
    float D[3];
    _fddm_offsets(p->lum, S, T, D);
    const float L = (i == R && j == R ? 1.0f : 0.0f) - D[p->color[py][px]];
    float lp = t->gz[abs(i - R)] * t->gz[abs(j - R)];
    for(int c = 0; c < 3; c++) lp -= t->dc[py][c][px] * (L + D[c]);
    w[0][a][j][i] = L;
    w[1][a][j][i] = S;
    w[2][a][j][i] = T;
    w[3][a][j][i] = lp;
    w[4][a][j][i] = lp + S;
    w[5][a][j][i] = lp + T;
  }

  // kernels of the pyramid along one axis: the 2x2 box, then blurs with growing holes
  float kernel[NP + 1][2 * KR + 1] = { { 0.0f } };
  kernel[0][KR] = kernel[0][KR + 1] = 0.5f;
  for(int k = 1; k <= NP; k++)
    for(int x = -KR; x <= KR; x++)
      for(int i = -2; i <= 2; i++)
        if(abs(x - i * (1 << k)) <= KR)
          kernel[k][KR + x] += _fddm_b3[i + 2] * kernel[k - 1][KR + x - i * (1 << k)];

  // and their correlations. the box makes them depend on the parity of the first tap
  float corr[NP][4][2][NL] = { { { { 0.0f } } } };
  for(int s = 0; s < NP; s++) for(int k = 0; k < 4; k++) for(int l = 0; l < NL; l++)
    for(int x = MAX(-KR, -KR - (l - 2 * R)); x <= MIN(KR, KR - (l - 2 * R)); x++)
      corr[s][k][x & 1][l] += kernel[s + (k >> 1)][KR + x] * kernel[s + (k & 1)][KR + x + l - 2 * R];

  float var[6][NP][3] = { { { 0.0f } } };
  for(int ch = 0; ch < 6; ch++)
    for(int ly = 0; ly < NL; ly++) for(int lx = 0; lx < NL; lx++) for(int par = 0; par < 4; par++)
    {
      const int dx = lx - 2 * R;
      const int dy = ly - 2 * R;
      float cov[3] = { 0.0f };
      for(int k = 0; k < 9; k++)
      {
        const int ax = 2 * (k % 3) + (par & 1);
        const int ay = 2 * (k / 3) + (par >> 1);
        const int a = 6 * ay + ax;
        const int b = 6 * ((ay + dy + 12) % 6) + (ax + dx + 12) % 6;
        for(int j = MAX(0, dy); j < MIN(N, N + dy); j++)
          for(int i = MAX(0, dx); i < MIN(N, N + dx); i++)
            cov[p->color[(ay + phy + j - R + 6) % 6][(ax + phx + i - R + 6) % 6]]
              += w[ch][a][j][i] * w[ch][b][j - dy][i - dx] / 9.0f;
      }
      for(int s = 0; s < NP; s++)
      {
        float f = 0.0f;
        for(int k = 0; k < 4; k++)
          f += (k == 0 || k == 3 ? 1.0f : -1.0f) * corr[s][k][par & 1][lx] * corr[s][k][par >> 1][ly];
        for(int c = 0; c < 3; c++) var[ch][s][c] += f * cov[c];
      }
    }

  for(int s = 0; s < FDDM_DN_SCALES; s++)
  {
    const int k = MIN(s, NP - 1);
    const float f = 1.0f / (float)(1 << (2 * (s - k)));
    for(int c = 0; c < 3; c++)
    {
      scales[s].L[c] = f * var[0][k][c];
      scales[s].Llp[c] = f * var[3][k][c];
      for(int i = 0; i < 2; i++)
      {
        scales[s].C[i][c] = 0.25f * f * var[1 + i][k][c];
        scales[s].CLlp[i][c] = 0.25f * f * (var[4 + i][k][c] - var[3][k][c] - var[1 + i][k][c]);
      }
    }
  }
}

// noise variance of L and both color ratios, for a row of local means
static inline void _fddm_row_noise(const _fddm_pattern_t *const p,
                                   const _fddm_noise_t *const n,
                                   const _fddm_scale_noise_t *const s,
                                   const float *const restrict L,
                                   const float *const restrict S,
                                   const float *const restrict D,
                                   float *const restrict vL,
                                   float *const restrict vS,
                                   float *const restrict vD,
                                   const int width)
{
  const float lr = p->lum[0];
  const float lg = p->lum[1];
  const float lb = p->lum[2];
  const _fddm_noise_t nn = *n;
  const _fddm_scale_noise_t ns = *s;
  DT_OMP_SIMD()
  for(int x = 0; x < width; x++)
  {
    const float Lp = MAX(L[x], 0.0f);
    const float Lf = MAX(L[x], nn.floor);
    const float r = S[x] + 1.0f + D[x];
    const float b = S[x] + 1.0f - D[x];
    const float g = (1.0f - lr * r - lb * b) / lg;
    const float vr = nn.gauss[0] + nn.poisson[0] * MAX(Lp + Lf * (r - 1.0f), 0.0f);
    const float vg = nn.gauss[1] + nn.poisson[1] * MAX(Lp + Lf * (g - 1.0f), 0.0f);
    const float vb = nn.gauss[2] + nn.poisson[2] * MAX(Lp + Lf * (b - 1.0f), 0.0f);
    const float vlp = ns.Llp[0] * vr + ns.Llp[1] * vg + ns.Llp[2] * vb;
    const float s2 = ns.C[0][0] * vr + ns.C[0][1] * vg + ns.C[0][2] * vb;
    const float d2 = ns.C[1][0] * vr + ns.C[1][1] * vg + ns.C[1][2] * vb;
    const float sl = ns.CLlp[0][0] * vr + ns.CLlp[0][1] * vg + ns.CLlp[0][2] * vb;
    const float dl = ns.CLlp[1][0] * vr + ns.CLlp[1][1] * vg + ns.CLlp[1][2] * vb;
    vL[x] = ns.L[0] * vr + ns.L[1] * vg + ns.L[2] * vb;
    vS[x] = MAX(s2 + S[x] * S[x] * vlp - 2.0f * S[x] * sl, 0.0f) / (Lf * Lf);
    vD[x] = MAX(d2 + D[x] * D[x] * vlp - 2.0f * D[x] * dl, 0.0f) / (Lf * Lf);
  }
}

static inline void _fddm_pad_row(float *const restrict row, const int width)
{
  for(int i = 1; i <= FDDM_DN_PAD; i++)
  {
    row[-i] = row[_fddm_mirror(-i, width)];
    row[width - 1 + i] = row[_fddm_mirror(width - 1 + i, width)];
  }
}

// edge-avoiding blur
static gboolean _fddm_dn_blur(const _fddm_pattern_t *const p,
                              const _fddm_noise_t *const n,
                              const _fddm_scale_noise_t *const s,
                              const _fddm_image_t *const in,
                              const _fddm_image_t *const out,
                              const int step)
{
  const int width = in->width;
  const int height = in->height;
  size_t padded;
  float b3[5];
  memcpy(b3, _fddm_b3, sizeof(b3));
  float *const buffer = dt_alloc_perthread_float(15 * (width + 2 * FDDM_DN_PAD) + 7 * width, &padded);
  if(!buffer) return FALSE;

  DT_OMP_FOR()
  for(int y = 0; y < height; y++)
  {
    const size_t stride = width + 2 * FDDM_DN_PAD;
    float *const restrict src = dt_get_perthread(buffer, padded);
    float *const restrict kL = src + 15 * stride;
    float *const restrict kS = kL + width;
    float *const restrict kD = kS + width;
    float *const restrict aL = kD + width;
    float *const restrict aS = aL + width;
    float *const restrict aD = aS + width;
    float *const restrict wsum = aD + width;
    for(int j = 0; j < 5; j++) for(int k = 0; k < 3; k++)
    {
      float *const row = src + (3 * j + k) * stride + FDDM_DN_PAD;
      memcpy(row, _fddm_row(in, k, _fddm_mirror(y + (j - 2) * step, height)), sizeof(float) * width);
      _fddm_pad_row(row, width);
    }
    const float *const restrict cL = _fddm_row(in, 0, y);
    const float *const restrict cS = _fddm_row(in, 1, y);
    const float *const restrict cD = _fddm_row(in, 2, y);
    _fddm_row_noise(p, n, s, cL, cS, cD, kL, kS, kD, width);
    // gaussians as powers of two
    const float Lf = n->floor;
    DT_OMP_SIMD()
    for(int x = 0; x < width; x++)
    {
      const float e = FDDM_DN_EDGE_L_MIN * MAX(cL[x], 1e-4f);
      kL[x] = 0.5f * 1.442695f / MAX(FDDM_DN_EDGE_L * FDDM_DN_EDGE_L * kL[x], e * e);
      kS[x] = 0.5f * 1.442695f / MAX(FDDM_DN_EDGE_C * FDDM_DN_EDGE_C * kS[x], 1e-12f);
      kD[x] = 0.5f * 1.442695f / MAX(FDDM_DN_EDGE_C * FDDM_DN_EDGE_C * kD[x], 1e-12f);
    }
    memset(aL, 0, sizeof(float) * 4 * width);
    for(int j = 0; j < 5; j++) for(int i = 0; i < 5; i++)
    {
      const float *const restrict vL = src + 3 * j * stride + FDDM_DN_PAD + (i - 2) * step;
      const float *const restrict vS = vL + stride;
      const float *const restrict vD = vS + stride;
      const float b = b3[i] * b3[j];
      DT_OMP_SIMD()
      for(int x = 0; x < width; x++)
      {
        const float dL = vL[x] - cL[x];
        const float dS = vS[x] - cS[x];
        const float dD = vD[x] - cD[x];
        const float e = kL[x] * dL * dL + kS[x] * dS * dS + kD[x] * dD * dD;
        const float w = b * dt_fast_mexp2f(MIN(e, 126.0f));
        // average the colors, not their ratios, which would turn gray at low signal
        const float wl = w * MAX(vL[x], Lf);
        aL[x] += w * vL[x];
        aS[x] += wl * vS[x];
        aD[x] += wl * vD[x];
        wsum[x] += w;
      }
    }
    float *const restrict oL = _fddm_row(out, 0, y);
    float *const restrict oS = _fddm_row(out, 1, y);
    float *const restrict oD = _fddm_row(out, 2, y);
    DT_OMP_SIMD()
    for(int x = 0; x < width; x++)
    {
      const float l = MAX(aL[x], Lf * wsum[x]);
      oL[x] = aL[x] / wsum[x];
      oS[x] = aS[x] / l;
      oD[x] = aD[x] / l;
    }
  }
  dt_free_align(buffer);
  return TRUE;
}

// a row of a color plane at twice the resolution, Catmull-Rom interpolated. tmp holds a coarse row
// plus its padding
static inline void _fddm_upsample_row(const _fddm_image_t *const in,
                                      const int plane,
                                      const int y,
                                      float *const restrict tmp,
                                      float *const restrict out,
                                      const int width)
{
  float w[2][4];
  int first[2];
  for(int i = 0; i < 2; i++)
  {
    const float x = 0.5f * i;
    const float f = floorf(x);
    const float t = x - f;
    first[i] = (int)f - 1;
    w[i][0] = ((-0.5f * t + 1.0f) * t - 0.5f) * t;
    w[i][1] = (1.5f * t - 2.5f) * t * t + 1.0f;
    w[i][2] = ((-1.5f * t + 2.0f) * t + 0.5f) * t;
    w[i][3] = (0.5f * t - 0.5f) * t * t;
  }
  const int cw = in->width;
  float *const restrict row = tmp + FDDM_DN_PAD;
  const float *r[4];
  for(int i = 0; i < 4; i++)
    r[i] = _fddm_row(in, plane, CLAMP(y / 2 + first[y & 1] + i, 0, in->height - 1));
  const float *const wy = w[y & 1];
  DT_OMP_SIMD()
  for(int x = 0; x < cw; x++)
    row[x] = wy[0] * r[0][x] + wy[1] * r[1][x] + wy[2] * r[2][x] + wy[3] * r[3][x];
  for(int i = 1; i <= FDDM_DN_PAD; i++)
  {
    row[-i] = row[0];
    row[cw - 1 + i] = row[cw - 1];
  }
  for(int x = 0; x < width; x++)
  {
    const float *const v = row + x / 2 + first[x & 1];
    const float *const wx = w[x & 1];
    out[x] = wx[0] * v[0] + wx[1] * v[1] + wx[2] * v[2] + wx[3] * v[3];
  }
}

// shrink the color details c0 - c1 of a scale and add what changed on the coarser ones. replaces
// c1 by the change, or by the denoised color on the finest scale. pilot is a temporary image
static gboolean _fddm_dn_shrink(const _fddm_pattern_t *const p,
                                const _fddm_noise_t *const n,
                                const _fddm_scale_noise_t *const s,
                                const _fddm_image_t *const c0,
                                const _fddm_image_t *const c1,
                                const _fddm_image_t *const coarse,
                                const _fddm_image_t *const pilot,
                                const gboolean finest)
{
  const int width = c0->width;
  const int height = c0->height;
  size_t padded;
  float *const buffer = dt_alloc_perthread_float(9 * (width + 2 * FDDM_DN_PAD), &padded);
  if(!buffer) return FALSE;

  for(int pass = 0; pass < 2; pass++)
  {
    // first pass: pilot = energy of the shrunk color, and of the luminance detail
    const float lambda = pass ? FDDM_DN_LAMBDA2 : FDDM_DN_LAMBDA;
    DT_OMP_FOR()
    for(int y = 0; y < height; y++)
    {
      const size_t stride = width + 2 * FDDM_DN_PAD;
      float *const restrict tmp = dt_get_perthread(buffer, padded);
      float *const restrict vL = tmp + 3 * stride;
      float *const restrict v[2] = { vL + stride, vL + 2 * stride };
      float *const restrict change = vL + 3 * stride;
      float *const restrict keep = vL + 4 * stride;

      // mean energy over 5x5 pixels
      for(int k = 0; k < 3; k++)
      {
        float *const restrict sum = tmp + k * stride + FDDM_DN_PAD;
        memset(sum, 0, sizeof(float) * width);
        for(int j = -2; j <= 2; j++)
        {
          const int q = _fddm_mirror(y + j, height);
          const float *const restrict e = _fddm_row(pilot, k, q);
          const float *const restrict a = _fddm_row(c0, k, q);
          const float *const restrict b = _fddm_row(c1, k, q);
          if(pass)
            for(int x = 0; x < width; x++) sum[x] += e[x];
          else
            for(int x = 0; x < width; x++) sum[x] += (a[x] - b[x]) * (a[x] - b[x]);
        }
        _fddm_pad_row(sum, width);
      }
      _fddm_row_noise(p, n, s, _fddm_row(c1, 0, y), _fddm_row(c1, 1, y), _fddm_row(c1, 2, y),
                      vL, v[0], v[1], width);

      const float *const restrict sL = tmp + FDDM_DN_PAD;
      const float *const restrict aL = _fddm_row(c0, 0, y);
      const float *const restrict bL = _fddm_row(c1, 0, y);
      for(int x = 0; x < width; x++)
      {
        const float m2 = (sL[x - 2] + sL[x - 1] + sL[x] + sL[x + 1] + sL[x + 2]) / 25.0f;
        const float s0 = MAX(m2 - vL[x], 0.0f);
        const float d = s0 / MAX(s0 + vL[x], 1e-20f) * (aL[x] - bL[x]);
        keep[x] = 1.0f - FDDM_DN_PROTECT_MAX * (1.0f - expf(-d * d / MAX(FDDM_DN_PROTECT * vL[x], 1e-20f)));
      }
      for(int k = 0; k < 2; k++)
      {
        const float *const restrict sum = tmp + (k + 1) * stride + FDDM_DN_PAD;
        const float *const restrict a = _fddm_row(c0, k + 1, y);
        float *const restrict b = _fddm_row(c1, k + 1, y);
        float *const restrict e = _fddm_row(pilot, k + 1, y);
        const float *const restrict var = v[k];
        if(pass && coarse)
        {
          if(coarse->width != width || coarse->height != height)
            _fddm_upsample_row(coarse, k + 1, y, vL, change, width);
          else
            memcpy(change, _fddm_row(coarse, k + 1, y), sizeof(float) * width);
        }
        else
          memset(change, 0, sizeof(float) * width);
        DT_OMP_SIMD()
        for(int x = 0; x < width; x++)
        {
          const float m2 = (sum[x - 2] + sum[x - 1] + sum[x] + sum[x + 1] + sum[x + 2]) / 25.0f;
          const float s2 = pass ? m2 : MAX(m2 - var[x], 0.0f);
          const float gain = s2 / MAX(s2 + lambda * lambda * var[x], 1e-20f);
          const float loss = (1.0f - gain) * keep[x];
          const float d = a[x] - b[x];
          if(pass)
            b[x] = change[x] - loss * d + (finest ? a[x] : 0.0f);
          else
            e[x] = (1.0f - loss) * (1.0f - loss) * d * d;
        }
      }
      if(!pass)
      {
        float *const restrict e = _fddm_row(pilot, 0, y);
        for(int x = 0; x < width; x++) e[x] = (aL[x] - bL[x]) * (aL[x] - bL[x]);
      }
    }
  }
  dt_free_align(buffer);
  return TRUE;
}

// denoise the color of the whole image in place. strength blends from the input to the result
static void fddm_denoise(float *const restrict out,
                         const int width,
                         const int height,
                         const uint32_t filters,
                         const uint8_t (*const xtrans)[6],
                         const float noise_a,
                         const float noise_b,
                         const float wb[3],
                         const float strength)
{
  const _fddm_pattern_t *const pattern = filters == 9u ? &_fddm_xtrans : &_fddm_bayer;
  int phx = 0;
  int phy = 0;
  if((noise_a <= 0.0f && noise_b <= 0.0f)
     || !_fddm_find_phase(pattern, filters, xtrans, &phx, &phy))
    return;

  _fddm_noise_t noise;
  _fddm_noise_init(&noise, pattern, noise_a, noise_b, wb);
  const float lr = pattern->lum[0];
  const float lg = pattern->lum[1];
  const float lb = pattern->lum[2];
  const float Lf = noise.floor;

  // blurred[i] is the input of scale i + 1, which drops every other pixel from the third scale on
  _fddm_image_t input[FDDM_DN_SCALES] = { { NULL } };
  _fddm_image_t blurred[FDDM_DN_SCALES] = { { NULL } };
  _fddm_image_t pilot = { NULL };
  _fddm_scale_noise_t *const scales = dt_alloc_aligned(sizeof(_fddm_scale_noise_t) * FDDM_DN_SCALES);
  _fddm_tables_t *const tables = dt_alloc_aligned(sizeof(_fddm_tables_t));
  const int hw = (width + 1) / 2;
  const int hh = (height + 1) / 2;
  gboolean ok = scales && tables && _fddm_image_alloc(&input[0], hw, hh);
  if(!ok) goto cleanup;

  _fddm_init_tables(pattern, tables);
  _fddm_scale_noise(pattern, tables, &noise, phx, phy, scales);

  DT_OMP_FOR()
  for(int y = 0; y < hh; y++)
  {
    float *const restrict oL = _fddm_row(&input[0], 0, y);
    float *const restrict oS = _fddm_row(&input[0], 1, y);
    float *const restrict oD = _fddm_row(&input[0], 2, y);
    for(int x = 0; x < hw; x++)
    {
      float sum[3] = { 0.0f };
      int count = 0;
      for(int j = 2 * y; j < MIN(2 * y + 2, height); j++) for(int i = 2 * x; i < MIN(2 * x + 2, width); i++)
      {
        for_three_channels(c) sum[c] += out[4 * ((size_t)width * j + i) + c];
        count++;
      }
      const float L = (lr * sum[0] + lg * sum[1] + lb * sum[2]) / count;
      oL[x] = L;
      oS[x] = (0.5f * (sum[0] + sum[2]) / count - L) / MAX(L, Lf);
      oD[x] = 0.5f * (sum[0] - sum[2]) / count / MAX(L, Lf);
    }
  }

  int count = 0;
  while(ok && count < FDDM_DN_SCALES)
  {
    const _fddm_image_t *const in = &input[count];
    _fddm_image_t *const blur = &blurred[count];
    ok = _fddm_image_alloc(blur, in->width, in->height)
      && _fddm_dn_blur(pattern, &noise, &scales[count], in, blur, count ? 2 : 1);
    count++;
    if(!ok || count == FDDM_DN_SCALES) break;

    if(count == 1)
    {
      if(MIN(hw, hh) < FDDM_DN_MIN) break;
      input[1] = *blur;
      continue;
    }
    const int w = (in->width + 1) / 2;
    const int h = (in->height + 1) / 2;
    if(MIN(w, h) < FDDM_DN_MIN) break;
    _fddm_image_t *const next = &input[count];
    ok = _fddm_image_alloc(next, w, h);
    if(!ok) break;
    DT_OMP_FOR(collapse(2))
    for(int k = 0; k < 3; k++)
      for(int y = 0; y < h; y++)
      {
        const float *const restrict from = _fddm_row(blur, k, 2 * y);
        float *const restrict to = _fddm_row(next, k, y);
        for(int x = 0; x < w; x++) to[x] = from[2 * x];
      }
  }

  ok = ok && _fddm_image_alloc(&pilot, hw, hh);
  for(int s = count - 1; ok && s >= 0; s--)
  {
    pilot.width = input[s].width;
    pilot.height = input[s].height;
    // the second scale's input is the first one's blur, which only gets replaced after that
    ok = _fddm_dn_shrink(pattern, &noise, &scales[s], &input[s], &blurred[s],
                         s + 1 < count ? &blurred[s + 1] : NULL, &pilot, s == 0);
    if(s + 1 < count)
    {
      dt_free_align(blurred[s + 1].data);
      blurred[s + 1].data = NULL;
    }
    if(s > 1)
    {
      dt_free_align(input[s].data);
      input[s].data = NULL;
    }
  }
  if(!ok) goto cleanup;

  // no color can be negative
  DT_OMP_FOR()
  for(int y = 0; y < hh; y++)
  {
    float *const restrict S = _fddm_row(&blurred[0], 1, y);
    float *const restrict D = _fddm_row(&blurred[0], 2, y);
    DT_OMP_SIMD()
    for(int x = 0; x < hw; x++)
    {
      const float dr = S[x] + D[x];
      const float db = S[x] - D[x];
      const float dg = -(lr * dr + lb * db) / lg;
      const float k = 1.0f / MAX(1.0f, -MIN(dr, MIN(dg, db)));
      S[x] *= k;
      D[x] *= k;
    }
  }

  DT_OMP_FOR()
  for(int y = 0; y < height; y++)
  {
    // bilinear, with less weight for neighbors that are darker or brighter than the pixel
    const int y0 = CLAMP((y - 1) >> 1, 0, hh - 1);
    const int y1 = MIN((y + 1) >> 1, hh - 1);
    const float wy = y & 1 ? 0.75f : 0.25f;
    const float *const restrict L0 = _fddm_row(&input[0], 0, y0);
    const float *const restrict L1 = _fddm_row(&input[0], 0, y1);
    const float *const restrict S0 = _fddm_row(&blurred[0], 1, y0);
    const float *const restrict S1 = _fddm_row(&blurred[0], 1, y1);
    const float *const restrict D0 = _fddm_row(&blurred[0], 2, y0);
    const float *const restrict D1 = _fddm_row(&blurred[0], 2, y1);
    float *const restrict o = out + (size_t)4 * width * y;
    for(int x = 0; x < width; x++)
    {
      const float L = lr * o[4 * x] + lg * o[4 * x + 1] + lb * o[4 * x + 2];
      const float Lp = MAX(L, 0.0f);
      const int x0 = MAX((x - 1) >> 1, 0);
      const int x1 = MIN((x + 1) >> 1, hw - 1);
      const float wx = x & 1 ? 0.75f : 0.25f;
      const float l[4] = { L0[x0], L0[x1], L1[x0], L1[x1] };
      const float w[4] = { wy * wx, wy * (1.0f - wx), (1.0f - wy) * wx, (1.0f - wy) * (1.0f - wx) };
      const float cs[4] = { S0[x0], S0[x1], S1[x0], S1[x1] };
      const float cd[4] = { D0[x0], D0[x1], D1[x0], D1[x1] };
      const float slack = _fddm_noise_limit(&noise, Lp);
      float sumw = 0.0f;
      float sums = 0.0f;
      float sumd = 0.0f;
      for(int k = 0; k < 4; k++)
      {
        const float q = MAX(l[k], 0.0f);
        const float v = w[k] * (MIN(q, Lp) + slack) / (MAX(q, Lp) + slack);
        sumw += v;
        sums += v * cs[k];
        sumd += v * cd[k];
      }
      const float n1 = 1.0f / MAX(L, Lf);
      const float s0 = (0.5f * (o[4 * x] + o[4 * x + 2]) - L) * n1;
      const float d0 = 0.5f * (o[4 * x] - o[4 * x + 2]) * n1;
      const float s = s0 + strength * (sums / sumw - s0);
      const float d = d0 + strength * (sumd / sumw - d0);
      const float r = s + 1.0f + d;
      const float b = s + 1.0f - d;
      o[4 * x] = Lp * r;
      o[4 * x + 1] = Lp * (1.0f - lr * r - lb * b) / lg;
      o[4 * x + 2] = Lp * b;
    }
  }

cleanup:
  if(!ok) dt_print(DT_DEBUG_ALWAYS, "[demosaic] not able to allocate FDDM denoising buffers");
  for(int s = 0; s < FDDM_DN_SCALES; s++)
  {
    // input[1] is blurred[0]
    if(s != 1) dt_free_align(input[s].data);
    dt_free_align(blurred[s].data);
  }
  dt_free_align(pilot.data);
  dt_free_align(tables);
  dt_free_align(scales);
}

// graphics memory for the planes of a band, also taken into account by the tiling
#define FDDM_CL_MEMORY (512 * DT_MEGA)

#ifdef HAVE_OPENCL
#define FDDM_CL_PX 12                // padding of a band, multiples of 6 to keep the pattern in phase
#define FDDM_CL_PY 30
#define FDDM_CL_EXT 16
#define FDDM_CL_REACH 16             // rows around a band that the fringes and the repair need
#define FDDM_CL_DN_BAND (64 * DT_MEGA) // for a copy of the rows that get their denoised color

// the following have to match the structs in demosaic_fddm.cl
typedef struct _fddm_cl_tables_t
{
  int color[6][FDDM_CL_EXT];
  float osc[6][FDDM_CL_EXT];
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
  float gleak[FDDM_RE + 1];
  float kgain[6];
  float lum[3];
} _fddm_cl_tables_t;

typedef struct _fddm_cl_lines_t
{
  int n[FDDM_LD];
  float taps[FDDM_LD][FDDM_LTAPS][4];     // dx, dy, weight
  float norm[FDDM_LD][6][6][4];
} _fddm_cl_lines_t;

typedef struct _fddm_cl_noise_t
{
  float gauss[3];
  float poisson[3];
  float wb;
  float a;
  float b;
  float floor;
} _fddm_cl_noise_t;

typedef struct _fddm_cl_denoise_t
{
  _fddm_cl_noise_t noise;
  float lum[3];
  _fddm_scale_noise_t scales[FDDM_DN_SCALES];
} _fddm_cl_denoise_t;

static void _fddm_cl_noise(_fddm_cl_noise_t *const c, const _fddm_noise_t *const n)
{
  c->wb = n->wb;
  c->a = n->a;
  c->b = n->b;
  c->floor = n->floor;
  for_three_channels(i)
  {
    c->gauss[i] = n->gauss[i];
    c->poisson[i] = n->poisson[i];
  }
}

static cl_mem _fddm_cl_tables(const int devid, const _fddm_pattern_t *const p)
{
  _fddm_tables_t *const t = dt_alloc_aligned(sizeof(_fddm_tables_t));
  _fddm_cl_tables_t *const c = calloc(1, sizeof(_fddm_cl_tables_t));
  cl_mem mem = NULL;
  if(t && c)
  {
    _fddm_init_tables(p, t);
    for(int y = 0; y < 6; y++)
    {
      for(int x = 0; x < FDDM_CL_EXT; x++) c->color[y][x] = t->color[y][x];
      for(int k = 0; k < p->nk; k++)
      {
        for(int d = -FDDM_RZ; d <= FDDM_RZ; d++)
        {
          float osc[2];
          _fddm_osc(p->kfy[k] * ((y + d + 6) % 6), osc);
          c->column[y][k][d + FDDM_RZ][0] = t->gz[abs(d)] * (osc[0] * p->kinv[k][0] - osc[1] * p->kinv[k][1]);
          c->column[y][k][d + FDDM_RZ][1] = t->gz[abs(d)] * (osc[0] * p->kinv[k][1] + osc[1] * p->kinv[k][0]);
        }
        for(int i = 0; i < 3; i++)
        {
          memcpy(c->re[y][k][i], t->re[y][k][i], sizeof(c->re[y][k][i]));
          memcpy(c->im[y][k][i], t->im[y][k][i], sizeof(c->im[y][k][i]));
        }
      }
      for(int i = 0; i < 3; i++)
      {
        memcpy(c->dc[y][i], t->dc[y][i], sizeof(c->dc[y][i]));
        memcpy(c->guide[y][i], t->guide[y][i], sizeof(c->guide[y][i]));
      }
    }
    for(int f = 0; f < p->nf; f++) memcpy(c->osc[f], t->osc[f], sizeof(c->osc[f]));
    memcpy(c->slope, t->slope, sizeof(c->slope));
    memcpy(c->gz, t->gz, sizeof(c->gz));
    memcpy(c->gguide, _fddm_gauss_guide, sizeof(c->gguide));
    memcpy(c->gslope, _fddm_gauss_slope, sizeof(c->gslope));
    memcpy(c->gleak, p->gs, sizeof(c->gleak));
    memcpy(c->kgain, p->kgain, sizeof(c->kgain));
    memcpy(c->lum, p->lum, sizeof(c->lum));
    const int rl = MIN(t->rz, FDDM_RW);
    float ls = t->gz[0];
    for(int i = 1; i <= rl; i++) ls += 2.0f * t->gz[i];
    for(int i = 0; i <= rl; i++) c->glp[i] = t->gz[i] / ls;
    mem = dt_opencl_copy_host_to_device_constant(devid, sizeof(_fddm_cl_tables_t), c);
  }
  dt_free_align(t);
  free(c);
  return mem;
}

static cl_mem _fddm_cl_lines(const int devid, const _fddm_pattern_t *const p)
{
  _fddm_lines_t *const l = dt_alloc_aligned(sizeof(_fddm_lines_t));
  _fddm_cl_lines_t *const c = calloc(1, sizeof(_fddm_cl_lines_t));
  cl_mem mem = NULL;
  if(l && c)
  {
    _fddm_init_lines(p, l);
    for(int d = 0; d < FDDM_LD; d++)
    {
      c->n[d] = l->n[d];
      for(int k = 0; k < l->n[d]; k++)
      {
        c->taps[d][k][0] = l->dx[d][k];
        c->taps[d][k][1] = l->dy[d][k];
        c->taps[d][k][2] = l->w[d][k];
      }
      for(int y = 0; y < 6; y++)
        for(int x = 0; x < 6; x++)
          for(int i = 0; i < 3; i++) c->norm[d][y][x][i] = l->norm[d][y][x][i];
    }
    mem = dt_opencl_copy_host_to_device_constant(devid, sizeof(_fddm_cl_lines_t), c);
  }
  dt_free_align(l);
  free(c);
  return mem;
}

// runs a kernel on the plane coordinates x0 <= x < x1, y0 <= y < y1
#define FDDM_CL_RUN(kernel, x0, y0, x1, y1, ...) \
  { \
    const cl_int4 area = { { (x0), (y0), (x1), (y1) } }; \
    err = dt_opencl_enqueue_kernel_2d_args(devid, kernel, area.s[2] - area.s[0], area.s[3] - area.s[1], __VA_ARGS__); \
    if(err != CL_SUCCESS) goto error; \
  }

// the same as fddm_demosaic(), followed by clipping negative values if clip is set
static cl_int process_fddm_cl(const dt_iop_module_t *self,
                              const dt_dev_pixelpipe_iop_t *piece,
                              cl_mem dev_in,
                              cl_mem dev_out,
                              const uint8_t (*const xtrans)[6],
                              const int width,
                              const int height,
                              const uint32_t filters,
                              const float noise_a,
                              const float noise_b,
                              const float wb[3],
                              const gboolean clip)
{
  const dt_iop_demosaic_global_data_t *gd = self->global_data;
  const int devid = piece->pipe->devid;
  const gboolean is_xtrans = filters == 9u;
  const _fddm_pattern_t *const pattern = is_xtrans ? &_fddm_xtrans : &_fddm_bayer;

  int phx = 0;
  int phy = 0;
  if(!_fddm_find_phase(pattern, filters, xtrans, &phx, &phy)) return DT_OPENCL_PROCESS_CL;

  const float lowest = clip ? 0.0f : -FLT_MAX;
  const gboolean do_repair = noise_a > 0.0f || noise_b > 0.0f;
  cl_mem mosaic = NULL;
  cl_mem rows = NULL;
  cl_mem carriers = NULL;
  cl_mem lowpass = NULL;
  cl_mem guide = NULL;
  cl_mem slopes = NULL;
  cl_mem luma = NULL;
  cl_mem rgb = NULL;
  cl_mem noise = NULL;
  cl_mem lines = is_xtrans ? _fddm_cl_lines(devid, pattern) : NULL;
  cl_mem tables = _fddm_cl_tables(devid, pattern);

  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
  if(!tables || (is_xtrans && !lines)) goto error;
  if(do_repair)
  {
    _fddm_noise_t n;
    _fddm_noise_init(&n, pattern, noise_a, noise_b, wb);
    _fddm_cl_noise_t c;
    _fddm_cl_noise(&c, &n);
    noise = dt_opencl_copy_host_to_device_constant(devid, sizeof(c), &c);
    if(!noise) goto error;
  }

  // floats per pixel, see ROWS() and CARRIERS() in the kernels
  const int nrows = pattern->nf + 3;
  const int ncarriers = pattern->nk + (is_xtrans ? pattern->nk : 2);
  const int pw = ROUNDUP(width + 2 * FDDM_CL_PX, 2);
  const size_t row_bytes = sizeof(float) * pw * (nrows + ncarriers + 9);
  const int max_band = (int)(FDDM_CL_MEMORY / row_bytes) - 2 * FDDM_CL_PY;
  const int band = MIN(MAX(max_band, 48) / 6 * 6, ROUNDUP(height, 6));
  const size_t plane = sizeof(float) * pw * (band + 2 * FDDM_CL_PY);

  mosaic = dt_opencl_alloc_device_buffer(devid, plane);
  rows = dt_opencl_alloc_device_buffer(devid, plane * nrows);
  carriers = dt_opencl_alloc_device_buffer(devid, plane * ncarriers);
  lowpass = dt_opencl_alloc_device_buffer(devid, plane);
  guide = dt_opencl_alloc_device_buffer(devid, plane);
  slopes = dt_opencl_alloc_device_buffer(devid, plane);
  luma = dt_opencl_alloc_device_buffer(devid, plane);
  rgb = dt_opencl_alloc_device_buffer(devid, plane * 4);
  if(!mosaic || !rows || !carriers || !lowpass || !guide || !slopes || !luma || !rgb) goto error;

  const int x0 = FDDM_CL_PX;
  const int x1 = x0 + width;
  for(int top = 0; top < height; top += band)
  {
    const int bottom = MIN(top + band, height);
    const int row0 = top - FDDM_CL_PY; // image row of the first plane row
    // rows that get separated, corrected and written, in plane coordinates
    const int s0 = MAX(top - FDDM_CL_REACH, 0) - row0;
    const int s1 = MIN(bottom + FDDM_CL_REACH, height) - row0;
    const int f0 = MAX(top - FDDM_RZ - 1, 0) - row0;
    const int f1 = MIN(bottom + FDDM_RZ + 1, height) - row0;
    const int y0 = top - row0;
    const int y1 = bottom - row0;

    FDDM_CL_RUN(gd->kernel_fddm_mosaic, 0, s0 - FDDM_BORDER, pw, s1 + FDDM_BORDER,
                CLARG(dev_in), CLARG(mosaic), CLARG(area), CLARG(pw), CLARG(width), CLARG(height), CLARG(row0));
    FDDM_CL_RUN(gd->kernel_fddm_rows[is_xtrans], x0 - FDDM_RE, s0 - FDDM_BORDER, x1 + FDDM_RE, s1 + FDDM_BORDER,
                CLARG(mosaic), CLARG(rows), CLARG(tables), CLARG(area), CLARG(pw), CLARG(phx), CLARG(phy));
    FDDM_CL_RUN(gd->kernel_fddm_columns[is_xtrans], x0 - FDDM_RE, s0 - FDDM_RE, x1 + FDDM_RE, s1 + FDDM_RE,
                CLARG(mosaic), CLARG(rows), CLARG(carriers), CLARG(lowpass), CLARG(guide), CLARG(tables),
                CLARG(area), CLARG(pw), CLARG(phx), CLARG(phy));
    FDDM_CL_RUN(gd->kernel_fddm_slopes, x0 / 2, s0 / 2, x1 / 2 + 1, s1 / 2 + 1,
                CLARG(mosaic), CLARG(guide), CLARG(slopes), CLARG(tables), CLARG(area), CLARG(pw),
                CLARG(phx), CLARG(phy));
    FDDM_CL_RUN(gd->kernel_fddm_leak[is_xtrans], x0, s0 - FDDM_RE, x1, s1 + FDDM_RE,
                CLARG(carriers), CLARG(guide), CLARG(rows), CLARG(tables), CLARG(area), CLARG(pw));
    FDDM_CL_RUN(gd->kernel_fddm_combine[is_xtrans], x0, s0, x1, s1,
                CLARG(mosaic), CLARG(carriers), CLARG(rows), CLARG(lowpass), CLARG(guide), CLARG(slopes),
                CLARG(rgb), CLARG(tables), CLARG(area), CLARG(pw), CLARG(phx), CLARG(phy));

    if(is_xtrans)
    {
      const int one = 1;
      const int lr = FDDM_LR;
      FDDM_CL_RUN(gd->kernel_fddm_luma, 0, f0 - FDDM_LA, pw, f1 + FDDM_LA,
                  CLARG(rgb), CLARG(luma), CLARG(tables), CLARG(area), CLARG(pw),
                  CLARG(width), CLARG(height), CLARG(row0));
      FDDM_CL_RUN(gd->kernel_fddm_edge_blur, x0 - lr, f0 - lr - FDDM_LG1, x1 + lr, f1 + lr + FDDM_LG1,
                  CLARG(luma), CLARG(lowpass), CLARG(area), CLARG(pw), CLARG(one));
      FDDM_CL_RUN(gd->kernel_fddm_edge_blur, x0 - lr, f0 - lr, x1 + lr, f1 + lr,
                  CLARG(lowpass), CLARG(guide), CLARG(area), CLARG(pw), CLARG(pw));
      FDDM_CL_RUN(gd->kernel_fddm_tensor, x0, f0 - FDDM_LG2, x1, f1 + FDDM_LG2,
                  CLARG(guide), CLARG(rows), CLARG(area), CLARG(pw));
      FDDM_CL_RUN(gd->kernel_fddm_residual, x0 - lr, f0 - lr, x1 + lr, f1 + lr,
                  CLARG(luma), CLARG(carriers), CLARG(lines), CLARG(area), CLARG(pw));
      FDDM_CL_RUN(gd->kernel_fddm_fringes, x0, f0, x1, f1,
                  CLARG(rows), CLARG(carriers), CLARG(rgb), CLARG(tables), CLARG(lines), CLARG(area),
                  CLARG(pw), CLARG(phx), CLARG(phy));
    }

    if(do_repair)
    {
      const int w0 = MAX(top - FDDM_RZ, 0) - row0;
      const int w1 = MIN(bottom + FDDM_RZ, height) - row0;
      FDDM_CL_RUN(gd->kernel_fddm_luma, 0, f0, pw, f1,
                  CLARG(rgb), CLARG(luma), CLARG(tables), CLARG(area), CLARG(pw),
                  CLARG(width), CLARG(height), CLARG(row0));
      FDDM_CL_RUN(gd->kernel_fddm_envelope, x0, w0, x1, w1,
                  CLARG(mosaic), CLARG(guide), CLARG(area), CLARG(pw), CLARG(width), CLARG(height), CLARG(row0));
      FDDM_CL_RUN(gd->kernel_fddm_window, x0, w0, x1, w1,
                  CLARG(luma), CLARG(lowpass), CLARG(tables), CLARG(area), CLARG(pw), CLARG(width));
      FDDM_CL_RUN(gd->kernel_fddm_repair, x0, y0, x1, y1,
                  CLARG(mosaic), CLARG(guide), CLARG(luma), CLARG(lowpass), CLARG(rgb), CLARG(dev_out),
                  CLARG(tables), CLARG(noise), CLARG(area), CLARG(pw), CLARG(width), CLARG(height),
                  CLARG(row0), CLARG(phx), CLARG(phy), CLARG(lowest));
    }
    else
      FDDM_CL_RUN(gd->kernel_fddm_output, x0, y0, x1, y1,
                  CLARG(rgb), CLARG(dev_out), CLARG(area), CLARG(pw), CLARG(row0), CLARG(lowest));
  }

error:
  dt_opencl_release_mem_object(mosaic);
  dt_opencl_release_mem_object(rows);
  dt_opencl_release_mem_object(carriers);
  dt_opencl_release_mem_object(lowpass);
  dt_opencl_release_mem_object(guide);
  dt_opencl_release_mem_object(slopes);
  dt_opencl_release_mem_object(luma);
  dt_opencl_release_mem_object(rgb);
  dt_opencl_release_mem_object(noise);
  dt_opencl_release_mem_object(lines);
  dt_opencl_release_mem_object(tables);
  if(err != CL_SUCCESS)
    dt_print(DT_DEBUG_OPENCL, "[opencl_demosaic] FDDM problem '%s'", cl_errstr(err));
  return err;
}

// graphics memory fddm_denoise_cl() needs on top of the image: 4 images at half resolution, 2 for
// each of the coarser scales, and a band of the output
static size_t _fddm_denoise_cl_memory(const int width, const int height)
{
  const size_t half = (size_t)3 * sizeof(float) * ((width + 1) / 2) * ((height + 1) / 2);
  return 4 * half + 3 * half / 4 + FDDM_CL_DN_BAND;
}

// the same as fddm_denoise() on an image, followed by clipping negative values
static cl_int fddm_denoise_cl(const dt_iop_module_t *self,
                              const dt_dev_pixelpipe_iop_t *piece,
                              cl_mem image,
                              const uint8_t (*const xtrans)[6],
                              const int width,
                              const int height,
                              const uint32_t filters,
                              const float noise_a,
                              const float noise_b,
                              const float wb[3],
                              const float strength)
{
  const dt_iop_demosaic_global_data_t *gd = self->global_data;
  const int devid = piece->pipe->devid;
  const _fddm_pattern_t *const pattern = filters == 9u ? &_fddm_xtrans : &_fddm_bayer;

  int phx = 0;
  int phy = 0;
  if(!_fddm_find_phase(pattern, filters, xtrans, &phx, &phy)) return DT_OPENCL_PROCESS_CL;

  cl_mem input[FDDM_DN_SCALES] = { NULL };
  cl_mem blurred[FDDM_DN_SCALES] = { NULL };
  cl_mem pilot = NULL;
  cl_mem band = NULL;
  cl_mem params = NULL;
  int ws[FDDM_DN_SCALES] = { (width + 1) / 2 };
  int hs[FDDM_DN_SCALES] = { (height + 1) / 2 };
  const size_t pixel = 3 * sizeof(float);

  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
  _fddm_tables_t *const tables = dt_alloc_aligned(sizeof(_fddm_tables_t));
  if(!tables) goto error;

  _fddm_noise_t noise;
  _fddm_cl_denoise_t c;
  _fddm_noise_init(&noise, pattern, noise_a, noise_b, wb);
  _fddm_init_tables(pattern, tables);
  _fddm_scale_noise(pattern, tables, &noise, phx, phy, c.scales);
  _fddm_cl_noise(&c.noise, &noise);
  memcpy(c.lum, pattern->lum, sizeof(c.lum));
  params = dt_opencl_copy_host_to_device_constant(devid, sizeof(c), &c);
  input[0] = dt_opencl_alloc_device_buffer(devid, pixel * ws[0] * hs[0]);
  if(!params || !input[0]) goto error;

  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_fddm_dn_half, ws[0], hs[0],
          CLARG(image), CLARG(input[0]), CLARG(params), CLARG(width), CLARG(height), CLARG(ws[0]), CLARG(hs[0]));
  if(err != CL_SUCCESS) goto error;

  // the scales are those of fddm_denoise()
  int count = 0;
  while(count < FDDM_DN_SCALES)
  {
    const int s = count++;
    const int step = s ? 2 : 1;
    err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
    blurred[s] = dt_opencl_alloc_device_buffer(devid, pixel * ws[s] * hs[s]);
    if(!blurred[s]) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_fddm_dn_blur, ws[s], hs[s],
            CLARG(input[s]), CLARG(blurred[s]), CLARG(params), CLARG(s), CLARG(step), CLARG(ws[s]), CLARG(hs[s]));
    if(err != CL_SUCCESS) goto error;
    if(count == FDDM_DN_SCALES) break;

    const int w = s ? (ws[s] + 1) / 2 : ws[s];
    const int h = s ? (hs[s] + 1) / 2 : hs[s];
    if(MIN(w, h) < FDDM_DN_MIN) break;
    ws[count] = w;
    hs[count] = h;
    if(s == 0)
    {
      input[1] = blurred[0];
      continue;
    }
    err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
    input[count] = dt_opencl_alloc_device_buffer(devid, pixel * w * h);
    if(!input[count]) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_fddm_dn_decimate, w, h,
            CLARG(blurred[s]), CLARG(input[count]), CLARG(ws[s]), CLARG(w), CLARG(h));
    if(err != CL_SUCCESS) goto error;
  }

  err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
  pilot = dt_opencl_alloc_device_buffer(devid, pixel * ws[0] * hs[0]);
  if(!pilot) goto error;
  for(int s = count - 1; s >= 0; s--)
  {
    const gboolean coarser = s + 1 < count;
    const int cw = coarser ? ws[s + 1] : 0;
    const int ch = coarser ? hs[s + 1] : 0;
    // not read without a coarser scale
    cl_mem coarse = coarser ? blurred[s + 1] : input[s];
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_fddm_dn_pilot, ws[s], hs[s],
            CLARG(input[s]), CLARG(blurred[s]), CLARG(pilot), CLARG(params), CLARG(s), CLARG(ws[s]), CLARG(hs[s]));
    if(err != CL_SUCCESS) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_fddm_dn_shrink, ws[s], hs[s],
            CLARG(input[s]), CLARG(blurred[s]), CLARG(coarse), CLARG(pilot), CLARG(params), CLARG(s),
            CLARG(cw), CLARG(ch), CLARG(ws[s]), CLARG(hs[s]));
    if(err != CL_SUCCESS) goto error;
  }

  // a kernel can't read and write the same image
  err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
  const size_t row_bytes = (size_t)4 * sizeof(float) * width;
  const int max_rows = CLAMP((int)(FDDM_CL_DN_BAND / row_bytes), 1, height);
  band = dt_opencl_alloc_device_buffer(devid, row_bytes * max_rows);
  if(!band) goto error;
  for(int top = 0; top < height; top += max_rows)
  {
    const int rows = MIN(max_rows, height - top);
    const size_t origin[] = { 0, top, 0 };
    const size_t region[] = { width, rows, 1 };
    err = dt_opencl_enqueue_copy_image_to_buffer(devid, image, band, origin, region, 0);
    if(err != CL_SUCCESS) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_fddm_dn_apply, width, rows,
            CLARG(band), CLARG(image), CLARG(input[0]), CLARG(blurred[0]), CLARG(params), CLARG(strength),
            CLARG(ws[0]), CLARG(hs[0]), CLARG(top), CLARG(width), CLARG(rows));
    if(err != CL_SUCCESS) goto error;
  }

error:
  for(int s = 0; s < FDDM_DN_SCALES; s++)
  {
    // input[1] is blurred[0]
    if(s != 1) dt_opencl_release_mem_object(input[s]);
    dt_opencl_release_mem_object(blurred[s]);
  }
  dt_opencl_release_mem_object(pilot);
  dt_opencl_release_mem_object(band);
  dt_opencl_release_mem_object(params);
  dt_free_align(tables);
  if(err != CL_SUCCESS)
    dt_print(DT_DEBUG_OPENCL, "[opencl_demosaic] FDDM denoising problem '%s'", cl_errstr(err));
  return err;
}

#undef FDDM_CL_RUN
#undef FDDM_CL_PX
#undef FDDM_CL_PY
#undef FDDM_CL_EXT
#undef FDDM_CL_REACH
#undef FDDM_CL_DN_BAND
#endif

#undef FDDM_DN_SCALES
#undef FDDM_DN_EXACT
#undef FDDM_DN_MIN
#undef FDDM_DN_PAD
#undef FDDM_DN_LAMBDA
#undef FDDM_DN_LAMBDA2
#undef FDDM_DN_PROTECT
#undef FDDM_DN_PROTECT_MAX
#undef FDDM_DN_EDGE_L
#undef FDDM_DN_EDGE_L_MIN
#undef FDDM_DN_EDGE_C
#undef FDDM_TAPS
#undef FDDM_LAGS
#undef FDDM_KR
#undef FDDM_LR
#undef FDDM_LA
#undef FDDM_LS
#undef FDDM_LD
#undef FDDM_LTAPS
#undef FDDM_LG1
#undef FDDM_LG2
#undef FDDM_LMIN
#undef FDDM_LMAX
#undef FDDM_FT
#undef FDDM_FA
#undef FDDM_FS
#undef FDDM_TS
#undef FDDM_RZ
#undef FDDM_RE
#undef FDDM_RG
#undef FDDM_RW
#undef FDDM_BORDER
#undef FDDM_STRIDE
#undef FDDM_PLANE
#undef FDDM_NBLOCK
#undef FDDM_MAXK
#undef FDDM_MAXF
#undef FDDM_ROW
#undef FDDM_CHROMA
#undef FDDM_SLOPE_FLOOR
#undef FDDM_LEAK_GRADIENT

#undef w4

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
