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

#include "bauhaus/bauhaus.h"
#include "common/iop_profile.h"
#include "common/math.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/tiling.h"
#include "gui/gtk.h"
#include "iop/iop_api.h"

#include <gtk/gtk.h>
#include <stdlib.h>

DT_MODULE_INTROSPECTION(1, dt_iop_glow_params_t)

typedef enum dt_iop_glow_style_t
{
  DT_GLOW_STREAK = 0,   // $DESCRIPTION: "streak"
  DT_GLOW_MOTION = 1,   // $DESCRIPTION: "motion"
  DT_GLOW_HALATION = 2, // $DESCRIPTION: "halation"
  DT_GLOW_BLOOM = 3,    // $DESCRIPTION: "bloom"
} dt_iop_glow_style_t;

typedef struct dt_iop_glow_params_t
{
  dt_iop_glow_style_t style; // $DEFAULT: DT_GLOW_STREAK $DESCRIPTION: "style"
  float amount;    // $MIN: 0.0 $MAX: 4.0 $DEFAULT: 1.0 $DESCRIPTION: "amount"
  float threshold; // $MIN: -4.0 $MAX: 10.0 $DEFAULT: 3.0 $DESCRIPTION: "threshold"
  float spread;    // $MIN: 0.01 $MAX: 1.0 $DEFAULT: 0.25 $DESCRIPTION: "spread"
  float warmth;    // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "warmth"
  float direction; // $MIN: -180.0 $MAX: 180.0 $DEFAULT: 35.0 $DESCRIPTION: "direction"
  float softness;  // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.3 $DESCRIPTION: "softness"
} dt_iop_glow_params_t;

typedef dt_iop_glow_params_t dt_iop_glow_data_t;

typedef struct dt_iop_glow_gui_data_t
{
  GtkWidget *style, *amount, *threshold, *spread, *warmth, *direction, *softness;
} dt_iop_glow_gui_data_t;

typedef struct dt_iop_glow_global_data_t
{
  int kernel_glow_extract;
  int kernel_glow_rotate;
  int kernel_glow_blur_columns_t;
  int kernel_glow_trail;
  int kernel_glow_unrotate;
  int kernel_glow_accumulate;
  int kernel_glow_add;
} dt_iop_glow_global_data_t;

// the glow is computed on a downscaled copy whose long edge is about this
// size: it is low-frequency by nature, and this keeps long streaks cheap
#define GLOW_WORK_SIZE 1024.f

// default spread and softness, used to keep the glow's brightness roughly
// independent of its size (see _glow_gain())
#define GLOW_SPREAD_REF 0.25f
#define GLOW_SOFTNESS_REF 0.3f

const char *name()
{
  return _("glow");
}

const char *aliases()
{
  return _("streak|light rays|halation|bloom|flare");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self,
                                _("spread the light of bright sources into streaks,\n"
                                  "motion trails, halation or bloom"),
                                _("creative"),
                                _("linear, RGB, scene-referred"),
                                _("linear, RGB"),
                                _("linear, RGB, scene-referred"));
}

int flags()
{
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING;
}

int default_group()
{
  return IOP_GROUP_EFFECTS | IOP_GROUP_EFFECT;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

void commit_params(dt_iop_module_t *self,
                   dt_iop_params_t *p1,
                   dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  memcpy(piece->data, p1, self->params_size);
}

// geometry of the glow at the current pipe scale, all lengths in
// full-resolution pixels of this scale
typedef struct _glow_geometry_t
{
  float diag;       // diagonal of the whole image, not of the roi
  float length;     // e-folding length of a streak or trail
  float sigma_perp; // width of a streak across its direction
  float sigma_iso;  // radius of halation and bloom
  int factor;       // downscale factor of the work buffer
} _glow_geometry_t;

static _glow_geometry_t _glow_geometry(const dt_iop_glow_data_t *d,
                                       const dt_dev_pixelpipe_iop_t *piece,
                                       const float scale)
{
  // sizes are relative to the whole image, so preview, zoomed darkroom
  // and export render the same glow
  const float full_w = fmaxf((float)piece->buf_in.width * scale, 1.f);
  const float full_h = fmaxf((float)piece->buf_in.height * scale, 1.f);
  _glow_geometry_t g;
  g.diag = sqrtf(full_w * full_w + full_h * full_h);
  g.length = 0.5f * d->spread * g.diag;
  g.sigma_perp = (0.001f + 0.02f * d->softness) * g.diag;
  g.sigma_iso = (d->style == DT_GLOW_HALATION ? 0.05f : 0.15f) * d->spread * g.diag;
  g.factor = MAX(1, (int)ceilf(fmaxf(full_w, full_h) / GLOW_WORK_SIZE));
  return g;
}

static int _glow_extent(const dt_iop_glow_data_t *d, const _glow_geometry_t *g)
{
  // distance from a source beyond which its glow is negligible: 3 e-folding
  // lengths leave 5% of a streak, 3 sigmas leave 1% of a gaussian
  float extent;
  if(d->style == DT_GLOW_STREAK || d->style == DT_GLOW_MOTION)
    extent = 3.f * g->length + 3.f * g->sigma_perp;
  else if(d->style == DT_GLOW_BLOOM)
    extent = 6.f * g->sigma_iso; // the widest of the three bloom gaussians
  else
    extent = 3.f * g->sigma_iso;
  return (int)ceilf(extent);
}

void modify_roi_in(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *roi_out,
                   dt_iop_roi_t *roi_in)
{
  *roi_in = *roi_out;
  const dt_iop_glow_data_t *d = piece->data;
  if(!d) return;

  // lights outside the visible area still throw their glow into it
  const _glow_geometry_t g = _glow_geometry(d, piece, roi_out->scale);
  const int pad = _glow_extent(d, &g);
  const int img_w = (int)roundf((float)piece->buf_in.width * roi_out->scale);
  const int img_h = (int)roundf((float)piece->buf_in.height * roi_out->scale);
  const int x0 = MAX(roi_out->x - pad, 0);
  const int y0 = MAX(roi_out->y - pad, 0);
  const int x1 = MAX(MIN(roi_out->x + roi_out->width + pad, img_w), roi_out->x + roi_out->width);
  const int y1 = MAX(MIN(roi_out->y + roi_out->height + pad, img_h), roi_out->y + roi_out->height);
  roi_in->x = x0;
  roi_in->y = y0;
  roi_in->width = x1 - x0;
  roi_in->height = y1 - y0;
}

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  // input, output and the small work buffers
  tiling->factor = 2.25f;
  tiling->factor_cl = 2.25f;
  tiling->maxbuf = 1.0f;
  tiling->overhead = 0;
  tiling->overlap = 0;
  tiling->align = 1;
}

static void _luminance_coeffs(const dt_dev_pixelpipe_iop_t *piece, dt_aligned_pixel_t lum)
{
  const dt_iop_order_iccprofile_info_t *const wp = dt_ioppr_get_pipe_work_profile_info(piece->pipe);
  if(wp)
  {
    lum[0] = wp->matrix_in[1][0];
    lum[1] = wp->matrix_in[1][1];
    lum[2] = wp->matrix_in[1][2];
  }
  else
  {
    // linear Rec2020, darktable's default work profile
    lum[0] = 0.2627f;
    lum[1] = 0.6780f;
    lum[2] = 0.0593f;
  }
  lum[3] = 0.f;
}

// fraction of a pixel's light that feeds the glow: everything above the
// threshold, with a quadratic knee below it so sources fade in smoothly
static inline float _glow_weight(const float lum, const float threshold, const float knee)
{
  const float soft = CLAMPF(lum - threshold + knee, 0.f, 2.f * knee);
  const float above = fmaxf(soft * soft / (4.f * knee), lum - threshold);
  return lum > 1e-6f ? fmaxf(above, 0.f) / lum : 0.f;
}

// the brightest part of the image, box-downscaled by factor into work.
// Thresholding at full resolution keeps a small light from being averaged
// below the threshold by its dark surroundings.
static void _glow_extract(const float *const restrict in,
                          float *const restrict work,
                          const int width,
                          const int height,
                          const int ww,
                          const int wh,
                          const int factor,
                          const float threshold,
                          const dt_aligned_pixel_t lum)
{
  const float knee = 0.5f * threshold;
  DT_OMP_FOR(collapse(2))
  for(int j = 0; j < wh; j++)
    for(int i = 0; i < ww; i++)
    {
      dt_aligned_pixel_t acc = { 0.f, 0.f, 0.f, 0.f };
      int count = 0;
      for(int y = j * factor; y < MIN((j + 1) * factor, height); y++)
        for(int x = i * factor; x < MIN((i + 1) * factor, width); x++)
        {
          const float *const px = in + 4 * ((size_t)y * width + x);
          const float r = fmaxf(px[0], 0.f), g = fmaxf(px[1], 0.f), b = fmaxf(px[2], 0.f);
          const float w = _glow_weight(lum[0] * r + lum[1] * g + lum[2] * b, threshold, knee);
          acc[0] += w * r;
          acc[1] += w * g;
          acc[2] += w * b;
          count++;
        }
      float *const o = work + 4 * ((size_t)j * ww + i);
      const float norm = count ? 1.f / count : 0.f;
      o[0] = acc[0] * norm;
      o[1] = acc[1] * norm;
      o[2] = acc[2] * norm;
      o[3] = 0.f;
    }
}

static inline void _bilinear_zero(const float *const restrict buf,
                                  const int w,
                                  const int h,
                                  const float x,
                                  const float y,
                                  float *const restrict out)
{
  out[0] = out[1] = out[2] = 0.f;
  const int x0 = (int)floorf(x);
  const int y0 = (int)floorf(y);
  const float fx = x - x0;
  const float fy = y - y0;
  for(int dy = 0; dy < 2; dy++)
    for(int dx = 0; dx < 2; dx++)
    {
      const int xx = x0 + dx;
      const int yy = y0 + dy;
      if(xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
      const float wgt = (dx ? fx : 1.f - fx) * (dy ? fy : 1.f - fy);
      const float *const p = buf + 4 * ((size_t)yy * w + xx);
      out[0] += wgt * p[0];
      out[1] += wgt * p[1];
      out[2] += wgt * p[2];
    }
}

// three box blurs along one axis approximate a gaussian of sigma. Used
// instead of dt_gaussian, whose recursive filter has tails heavy enough at
// these radii to give a round light a diamond-shaped halo.
static inline int _box_radius(const float sigma)
{
  return (int)floorf(0.5f * sqrtf(4.f * sigma * sigma + 1.f) - 0.5f);
}

static void _blur_axis(float *const restrict buf,
                       const int w,
                       const int h,
                       const float sigma,
                       const gboolean vertical)
{
  const int radius = _box_radius(sigma);
  if(radius < 1) return;
  const float norm = 1.f / (2 * radius + 1);
  const int lines = vertical ? w : h;
  const int n = vertical ? h : w;
  const size_t step = vertical ? (size_t)4 * w : 4;

  DT_OMP_FOR()
  for(int l = 0; l < lines; l++)
  {
    float *const restrict line = dt_alloc_align_float((size_t)4 * n);
    if(!line) continue;
    float *const restrict base = buf + (vertical ? (size_t)4 * l : (size_t)4 * l * w);
    for(int pass = 0; pass < 3; pass++)
    {
      for(int t = 0; t < n; t++)
        for(int c = 0; c < 3; c++) line[4 * t + c] = base[t * step + c];

      float sum[3] = { 0.f, 0.f, 0.f };
      for(int t = 0; t <= MIN(radius, n - 1); t++)
        for(int c = 0; c < 3; c++) sum[c] += line[4 * t + c];

      for(int t = 0; t < n; t++)
      {
        for(int c = 0; c < 3; c++) base[t * step + c] = sum[c] * norm;
        const int t_out = t - radius;
        const int t_in = t + radius + 1;
        for(int c = 0; c < 3; c++)
        {
          if(t_out >= 0) sum[c] -= line[4 * t_out + c];
          if(t_in < n) sum[c] += line[4 * t_in + c];
        }
      }
    }
    dt_free_align(line);
  }
}

// streak and motion: rotate the work buffer so the direction runs along its
// rows, smear the rows with an exponential (recursive, so the cost does not
// depend on the length), blur the columns for the width, rotate back
static void _glow_line(float *const restrict work,
                       const int ww,
                       const int wh,
                       const float angle,
                       const float length,
                       const float sigma_perp,
                       const gboolean two_sided)
{
  const float c = cosf(angle);
  const float s = sinf(angle);
  const int rw = (int)ceilf(ww * fabsf(c) + wh * fabsf(s)) + 2;
  const int rh = (int)ceilf(ww * fabsf(s) + wh * fabsf(c)) + 2;
  const float cx = 0.5f * (ww - 1);
  const float cy = 0.5f * (wh - 1);
  const float rcx = 0.5f * (rw - 1);
  const float rcy = 0.5f * (rh - 1);

  float *const restrict rot = dt_alloc_align_float((size_t)4 * rw * rh);
  if(!rot) return;

  // the u axis of the rotated buffer points along (cos, -sin) in the image,
  // so the direction turns counterclockwise as the angle grows
  DT_OMP_FOR(collapse(2))
  for(int v = 0; v < rh; v++)
    for(int u = 0; u < rw; u++)
    {
      const float du = u - rcx;
      const float dv = v - rcy;
      float *const o = rot + 4 * ((size_t)v * rw + u);
      _bilinear_zero(work, ww, wh, cx + du * c + dv * s, cy - du * s + dv * c, o);
      o[3] = 0.f;
    }

  // forward pass: y[n] = (1-a) x[n] + a y[n-1], a trail towards +u whose
  // weights sum to 1. The streak adds the backward pass and removes the
  // doubly counted center, then renormalizes the 1 + a total.
  const float a = expf(-1.f / fmaxf(length, 1e-3f));
  const float b = 1.f - a;
  DT_OMP_FOR()
  for(int v = 0; v < rh; v++)
  {
    float *const restrict row = rot + (size_t)4 * v * rw;
    if(two_sided)
    {
      float *const restrict back = dt_alloc_align_float((size_t)4 * rw);
      if(!back) continue;
      float acc[3] = { 0.f, 0.f, 0.f };
      for(int u = rw - 1; u >= 0; u--)
        for(int k = 0; k < 3; k++)
        {
          acc[k] = b * row[4 * u + k] + a * acc[k];
          back[4 * u + k] = acc[k];
        }
      acc[0] = acc[1] = acc[2] = 0.f;
      const float norm = 1.f / (1.f + a);
      for(int u = 0; u < rw; u++)
        for(int k = 0; k < 3; k++)
        {
          const float x = row[4 * u + k];
          acc[k] = b * x + a * acc[k];
          row[4 * u + k] = (acc[k] + back[4 * u + k] - b * x) * norm;
        }
      dt_free_align(back);
    }
    else
    {
      float acc[3] = { 0.f, 0.f, 0.f };
      for(int u = 0; u < rw; u++)
        for(int k = 0; k < 3; k++)
        {
          acc[k] = b * row[4 * u + k] + a * acc[k];
          row[4 * u + k] = acc[k];
        }
    }
  }

  _blur_axis(rot, rw, rh, sigma_perp, TRUE);

  DT_OMP_FOR(collapse(2))
  for(int y = 0; y < wh; y++)
    for(int x = 0; x < ww; x++)
    {
      const float dx = x - cx;
      const float dy = y - cy;
      float *const o = work + 4 * ((size_t)y * ww + x);
      _bilinear_zero(rot, rw, rh, rcx + dx * c - dy * s, rcy + dx * s + dy * c, o);
      o[3] = 0.f;
    }

  dt_free_align(rot);
}

static void _gaussian(const float *const restrict in,
                      float *const restrict out,
                      const int w,
                      const int h,
                      const float sigma)
{
  memcpy(out, in, sizeof(float) * 4 * w * h);
  _blur_axis(out, w, h, sigma, FALSE);
  _blur_axis(out, w, h, sigma, TRUE);
}

// halation: light scattered back through the film base reaches the red
// layer most, so red spreads widest and strongest. Bloom: a mix of three
// gaussians, a tight core with a long tail.
static void _glow_iso(float *const restrict work,
                      const int ww,
                      const int wh,
                      const float sigma,
                      const dt_iop_glow_style_t style)
{
  const size_t npix = (size_t)ww * wh;
  float *const restrict src = dt_alloc_align_float(4 * npix);
  float *const restrict tmp = dt_alloc_align_float(4 * npix);
  if(!src || !tmp)
  {
    dt_free_align(src);
    dt_free_align(tmp);
    return;
  }
  memcpy(src, work, sizeof(float) * 4 * npix);
  memset(work, 0, sizeof(float) * 4 * npix);

  if(style == DT_GLOW_HALATION)
  {
    static const float scale[3] = { 1.f, 0.6f, 0.35f };
    static const float weight[3] = { 1.f, 0.45f, 0.1f };
    for(int ch = 0; ch < 3; ch++)
    {
      _gaussian(src, tmp, ww, wh, sigma * scale[ch]);
      DT_OMP_FOR_SIMD(aligned(work, tmp : 64))
      for(size_t k = 0; k < npix; k++) work[4 * k + ch] = weight[ch] * tmp[4 * k + ch];
    }
  }
  else
  {
    static const float scale[3] = { 0.25f, 0.75f, 2.f };
    static const float weight[3] = { 0.5f, 0.3f, 0.2f };
    for(int n = 0; n < 3; n++)
    {
      _gaussian(src, tmp, ww, wh, sigma * scale[n]);
      DT_OMP_FOR_SIMD(aligned(work, tmp : 64))
      for(size_t k = 0; k < 4 * npix; k++) work[k] += weight[n] * tmp[k];
    }
  }

  dt_free_align(src);
  dt_free_align(tmp);
}

static void _glow_spread(float *const restrict work,
                         const int ww,
                         const int wh,
                         const dt_iop_glow_data_t *d,
                         const _glow_geometry_t *g)
{
  const float f = (float)g->factor;
  if(d->style == DT_GLOW_STREAK || d->style == DT_GLOW_MOTION)
    _glow_line(work, ww, wh, d->direction * (M_PI_F / 180.f), g->length / f,
               g->sigma_perp / f, d->style == DT_GLOW_STREAK);
  else
    _glow_iso(work, ww, wh, g->sigma_iso / f, d->style);
}

// multiplier applied to the spread light. The kernels conserve energy, so a
// longer or wider glow is dimmer; the square roots give that back in part,
// keeping the glow visible across the slider ranges without letting large
// bright areas explode. The constants put the default look at amount 100%.
static float _glow_gain(const dt_iop_glow_data_t *d)
{
  const float spread = sqrtf(d->spread / GLOW_SPREAD_REF);
  switch(d->style)
  {
    case DT_GLOW_STREAK:
      return d->amount * 8.f * spread
             * sqrtf((0.001f + 0.02f * d->softness) / (0.001f + 0.02f * GLOW_SOFTNESS_REF));
    case DT_GLOW_MOTION:
      return d->amount * 4.f * spread
             * sqrtf((0.001f + 0.02f * d->softness) / (0.001f + 0.02f * GLOW_SOFTNESS_REF));
    case DT_GLOW_HALATION:
      return d->amount * 1.f * spread * spread;
    case DT_GLOW_BLOOM:
    default:
      return d->amount * 2.f * spread * spread;
  }
}

// gain and warmth combined into one RGB multiplier. Warmth tilts red
// against blue and keeps the luminance of the glow.
static void _glow_tint(const dt_iop_glow_data_t *d,
                       const dt_aligned_pixel_t lum,
                       dt_aligned_pixel_t tint)
{
  const float r = exp2f(0.6f * d->warmth);
  const float b = exp2f(-0.6f * d->warmth);
  const float y = lum[0] * r + lum[1] + lum[2] * b;
  const float gain = _glow_gain(d) / fmaxf(y, 1e-6f);
  tint[0] = r * gain;
  tint[1] = gain;
  tint[2] = b * gain;
  tint[3] = 0.f;
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const restrict ivoid,
             void *const restrict ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  if(!dt_iop_have_required_input_format(4, self, piece->colors, ivoid, ovoid, roi_in, roi_out))
    return;

  const dt_iop_glow_data_t *d = piece->data;
  const float *const restrict in = DT_IS_ALIGNED(ivoid);
  float *const restrict out = DT_IS_ALIGNED(ovoid);

  const _glow_geometry_t g = _glow_geometry(d, piece, roi_in->scale);
  const int ww = (roi_in->width + g.factor - 1) / g.factor;
  const int wh = (roi_in->height + g.factor - 1) / g.factor;
  const int ox = roi_out->x - roi_in->x;
  const int oy = roi_out->y - roi_in->y;

  float *const restrict work = dt_alloc_align_float((size_t)4 * ww * wh);
  if(!work)
  {
    dt_iop_copy_image_roi(out, in, 4, roi_in, roi_out);
    return;
  }

  dt_aligned_pixel_t lum, tint;
  _luminance_coeffs(piece, lum);
  _glow_tint(d, lum, tint);
  _glow_extract(in, work, roi_in->width, roi_in->height, ww, wh, g.factor,
                0.18f * exp2f(d->threshold), lum);
  _glow_spread(work, ww, wh, d, &g);

  // bilinear upscale, clamped to the edge as the OpenCL sampler does
  const float inv = 1.f / g.factor;
  DT_OMP_FOR(collapse(2))
  for(int j = 0; j < roi_out->height; j++)
    for(int i = 0; i < roi_out->width; i++)
    {
      const float wx = CLAMPF((i + ox + 0.5f) * inv - 0.5f, 0.f, ww - 1.f);
      const float wy = CLAMPF((j + oy + 0.5f) * inv - 0.5f, 0.f, wh - 1.f);
      dt_aligned_pixel_t glow;
      _bilinear_zero(work, ww, wh, wx, wy, glow);
      const float *const px = in + 4 * ((size_t)(j + oy) * roi_in->width + i + ox);
      float *const o = out + 4 * ((size_t)j * roi_out->width + i);
      for_three_channels(c) o[c] = px[c] + tint[c] * glow[c];
      o[3] = px[3];
    }

  dt_free_align(work);
}

#ifdef HAVE_OPENCL
// three box blurs along each axis of the w x h buffer in, into out, as
// _gaussian() does. tmp1, tmp2 and tmp3 are scratch of the same size.
static cl_int _gaussian_cl(const int devid,
                           const dt_iop_glow_global_data_t *gd,
                           cl_mem in,
                           cl_mem out,
                           cl_mem tmp1,
                           cl_mem tmp2,
                           cl_mem tmp3,
                           const int w,
                           const int h,
                           const float sigma)
{
  const int radius = MAX(_box_radius(sigma), 0);
  const float norm = 1.f / (2 * radius + 1);
  cl_int err = dt_opencl_enqueue_kernel_1d_args(devid, gd->kernel_glow_blur_columns_t, w,
                                                CLARG(in), CLARG(tmp1), CLARG(tmp2), CLARG(tmp3),
                                                CLARG(w), CLARG(h), CLARG(radius), CLARG(norm));
  if(err != CL_SUCCESS) return err;
  return dt_opencl_enqueue_kernel_1d_args(devid, gd->kernel_glow_blur_columns_t, h,
                                          CLARG(tmp3), CLARG(tmp1), CLARG(tmp2), CLARG(out),
                                          CLARG(h), CLARG(w), CLARG(radius), CLARG(norm));
}

// the device version of _glow_spread(), from dev_glow into dev_res
static cl_int _glow_spread_cl(const int devid,
                              const dt_iop_glow_global_data_t *gd,
                              cl_mem dev_glow,
                              cl_mem dev_res,
                              const int ww,
                              const int wh,
                              const dt_iop_glow_data_t *d,
                              const _glow_geometry_t *g)
{
  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  const float f = (float)g->factor;
  cl_mem tmp[4] = { NULL, NULL, NULL, NULL };

  if(d->style == DT_GLOW_STREAK || d->style == DT_GLOW_MOTION)
  {
    // as _glow_line(), with the trail and the perpendicular blur swapped:
    // both are linear and run along different axes, so they commute, and
    // blurring first leaves the buffer u-major for a coalesced trail
    const float angle = d->direction * (M_PI_F / 180.f);
    const float c = cosf(angle);
    const float s = sinf(angle);
    const int rw = (int)ceilf(ww * fabsf(c) + wh * fabsf(s)) + 2;
    const int rh = (int)ceilf(ww * fabsf(s) + wh * fabsf(c)) + 2;
    const float a = expf(-1.f / fmaxf(g->length / f, 1e-3f));
    const int two_sided = d->style == DT_GLOW_STREAK;
    const int radius = MAX(_box_radius(g->sigma_perp / f), 0);
    const float norm = 1.f / (2 * radius + 1);

    for(int k = 0; k < 4; k++)
    {
      tmp[k] = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * rw * rh);
      if(!tmp[k]) goto error;
    }

    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_glow_rotate, rw, rh,
                                           CLARG(dev_glow), CLARG(tmp[0]), CLARG(ww), CLARG(wh),
                                           CLARG(rw), CLARG(rh), CLARG(c), CLARG(s));
    if(err != CL_SUCCESS) goto error;
    err = dt_opencl_enqueue_kernel_1d_args(devid, gd->kernel_glow_blur_columns_t, rw,
                                           CLARG(tmp[0]), CLARG(tmp[1]), CLARG(tmp[2]), CLARG(tmp[3]),
                                           CLARG(rw), CLARG(rh), CLARG(radius), CLARG(norm));
    if(err != CL_SUCCESS) goto error;
    err = dt_opencl_enqueue_kernel_1d_args(devid, gd->kernel_glow_trail, rh,
                                           CLARG(tmp[3]), CLARG(tmp[0]), CLARG(rw), CLARG(rh),
                                           CLARG(a), CLARG(two_sided));
    if(err != CL_SUCCESS) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_glow_unrotate, ww, wh,
                                           CLARG(tmp[3]), CLARG(dev_res), CLARG(ww), CLARG(wh),
                                           CLARG(rw), CLARG(rh), CLARG(c), CLARG(s));
  }
  else
  {
    // as _glow_iso()
    static const float hal_scale[3] = { 1.f, 0.6f, 0.35f };
    static const float hal_weight[3] = { 1.f, 0.45f, 0.1f };
    static const float bloom_scale[3] = { 0.25f, 0.75f, 2.f };
    static const float bloom_weight[3] = { 0.5f, 0.3f, 0.2f };
    const gboolean halation = d->style == DT_GLOW_HALATION;
    const int npix = ww * wh;

    for(int k = 0; k < 4; k++)
    {
      tmp[k] = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * npix);
      if(!tmp[k]) goto error;
    }

    for(int n = 0; n < 3; n++)
    {
      const float sigma = g->sigma_iso / f * (halation ? hal_scale[n] : bloom_scale[n]);
      dt_aligned_pixel_t weight = { 0.f, 0.f, 0.f, 0.f };
      if(halation)
        weight[n] = hal_weight[n];
      else
        weight[0] = weight[1] = weight[2] = weight[3] = bloom_weight[n];
      const int first = n == 0;

      err = _gaussian_cl(devid, gd, dev_glow, tmp[3], tmp[0], tmp[1], tmp[2], ww, wh, sigma);
      if(err != CL_SUCCESS) goto error;
      err = dt_opencl_enqueue_kernel_1d_args(devid, gd->kernel_glow_accumulate, npix,
                                             CLARG(dev_res), CLARG(tmp[3]), CLARG(npix),
                                             CLARG(weight), CLARG(first));
      if(err != CL_SUCCESS) goto error;
    }
  }

error:
  for(int k = 0; k < 4; k++) dt_opencl_release_mem_object(tmp[k]);
  return err;
}

int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  const dt_iop_glow_data_t *d = piece->data;
  const dt_iop_glow_global_data_t *const gd = self->global_data;
  const int devid = piece->pipe->devid;
  cl_int err = DT_OPENCL_DEFAULT_ERROR;

  const _glow_geometry_t g = _glow_geometry(d, piece, roi_in->scale);
  const int ww = (roi_in->width + g.factor - 1) / g.factor;
  const int wh = (roi_in->height + g.factor - 1) / g.factor;
  const int width = roi_in->width;
  const int height = roi_in->height;
  const int owidth = roi_out->width;
  const int oheight = roi_out->height;
  const int ox = roi_out->x - roi_in->x;
  const int oy = roi_out->y - roi_in->y;
  const int factor = g.factor;
  const float threshold = 0.18f * exp2f(d->threshold);
  const float knee = 0.5f * threshold;

  dt_aligned_pixel_t lum, tint;
  _luminance_coeffs(piece, lum);
  _glow_tint(d, lum, tint);

  cl_mem dev_glow = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * ww * wh);
  cl_mem dev_res = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * ww * wh);
  if(!dev_glow || !dev_res) goto cleanup;

  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_glow_extract, ww, wh,
                                         CLARG(dev_in), CLARG(dev_glow),
                                         CLARG(width), CLARG(height), CLARG(ww), CLARG(wh),
                                         CLARG(factor), CLARG(threshold), CLARG(knee),
                                         CLARG(lum[0]), CLARG(lum[1]), CLARG(lum[2]));
  if(err != CL_SUCCESS) goto cleanup;

  err = _glow_spread_cl(devid, gd, dev_glow, dev_res, ww, wh, d, &g);
  if(err != CL_SUCCESS) goto cleanup;

  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_glow_add, owidth, oheight,
                                         CLARG(dev_in), CLARG(dev_res), CLARG(dev_out),
                                         CLARG(owidth), CLARG(oheight), CLARG(ox), CLARG(oy),
                                         CLARG(ww), CLARG(wh), CLARG(factor),
                                         CLARG(tint[0]), CLARG(tint[1]), CLARG(tint[2]));

cleanup:
  dt_opencl_release_mem_object(dev_glow);
  dt_opencl_release_mem_object(dev_res);
  return err;
}

void init_global(dt_iop_module_so_t *self)
{
  const int program = 201; // glow.cl, fork-local id
  dt_iop_glow_global_data_t *gd = malloc(sizeof(dt_iop_glow_global_data_t));
  self->data = gd;
  gd->kernel_glow_extract = dt_opencl_create_kernel(program, "glow_extract");
  gd->kernel_glow_rotate = dt_opencl_create_kernel(program, "glow_rotate");
  gd->kernel_glow_blur_columns_t = dt_opencl_create_kernel(program, "glow_blur_columns_t");
  gd->kernel_glow_trail = dt_opencl_create_kernel(program, "glow_trail");
  gd->kernel_glow_unrotate = dt_opencl_create_kernel(program, "glow_unrotate");
  gd->kernel_glow_accumulate = dt_opencl_create_kernel(program, "glow_accumulate");
  gd->kernel_glow_add = dt_opencl_create_kernel(program, "glow_add");
}

void cleanup_global(dt_iop_module_so_t *self)
{
  const dt_iop_glow_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_glow_extract);
  dt_opencl_free_kernel(gd->kernel_glow_rotate);
  dt_opencl_free_kernel(gd->kernel_glow_blur_columns_t);
  dt_opencl_free_kernel(gd->kernel_glow_trail);
  dt_opencl_free_kernel(gd->kernel_glow_unrotate);
  dt_opencl_free_kernel(gd->kernel_glow_accumulate);
  dt_opencl_free_kernel(gd->kernel_glow_add);
  free(self->data);
  self->data = NULL;
}
#endif

void gui_changed(dt_iop_module_t *self, GtkWidget *w, void *previous)
{
  const dt_iop_glow_params_t *p = self->params;
  const dt_iop_glow_gui_data_t *g = self->gui_data;

  if(!w || w == g->style)
  {
    const gboolean line = p->style == DT_GLOW_STREAK || p->style == DT_GLOW_MOTION;
    gtk_widget_set_visible(g->direction, line);
    gtk_widget_set_visible(g->softness, line);
  }
}

void gui_update(dt_iop_module_t *self)
{
  gui_changed(self, NULL, NULL);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_glow_gui_data_t *g = IOP_GUI_ALLOC(glow);

  self->widget = dt_gui_vbox();
  g->style = dt_bauhaus_combobox_from_params(self, "style");

  g->amount = dt_bauhaus_slider_from_params(self, "amount");
  dt_bauhaus_slider_set_factor(g->amount, 100.f);
  dt_bauhaus_slider_set_format(g->amount, "%");
  dt_bauhaus_slider_set_digits(g->amount, 0);
  dt_bauhaus_slider_set_soft_max(g->amount, 2.f);

  g->threshold = dt_bauhaus_slider_from_params(self, "threshold");
  dt_bauhaus_slider_set_format(g->threshold, _(" EV"));
  dt_bauhaus_slider_set_soft_range(g->threshold, 0.f, 6.f);

  g->spread = dt_bauhaus_slider_from_params(self, "spread");
  dt_bauhaus_slider_set_factor(g->spread, 100.f);
  dt_bauhaus_slider_set_format(g->spread, "%");
  dt_bauhaus_slider_set_digits(g->spread, 0);

  g->warmth = dt_bauhaus_slider_from_params(self, "warmth");
  dt_bauhaus_slider_set_factor(g->warmth, 100.f);
  dt_bauhaus_slider_set_format(g->warmth, "%");
  dt_bauhaus_slider_set_digits(g->warmth, 0);
  dt_bauhaus_slider_set_stop(g->warmth, 0.f, 0.3f, 0.5f, 0.9f);
  dt_bauhaus_slider_set_stop(g->warmth, 0.5f, 0.8f, 0.8f, 0.8f);
  dt_bauhaus_slider_set_stop(g->warmth, 1.f, 0.9f, 0.7f, 0.3f);

  g->direction = dt_bauhaus_slider_from_params(self, "direction");
  dt_bauhaus_slider_set_format(g->direction, "°");
  dt_bauhaus_slider_set_digits(g->direction, 0);

  g->softness = dt_bauhaus_slider_from_params(self, "softness");
  dt_bauhaus_slider_set_factor(g->softness, 100.f);
  dt_bauhaus_slider_set_format(g->softness, "%");
  dt_bauhaus_slider_set_digits(g->softness, 0);

  gtk_widget_set_tooltip_text(g->style, _("shape of the glow:\n"
                                          "streak: rays through each light in both directions\n"
                                          "motion: trails leaving each light in one direction\n"
                                          "halation: red-orange halo, as from light scattered in film\n"
                                          "bloom: soft round glow around the lights"));
  gtk_widget_set_tooltip_text(g->amount, _("strength of the glow added to the image"));
  gtk_widget_set_tooltip_text(g->threshold, _("brightness above which light feeds the glow,\n"
                                              "in EV above middle gray"));
  gtk_widget_set_tooltip_text(g->spread, _("size of the glow, relative to the image diagonal"));
  gtk_widget_set_tooltip_text(g->warmth, _("tint the glow towards amber (positive) or blue (negative)"));
  gtk_widget_set_tooltip_text(g->direction, _("angle of the streaks or trails, counterclockwise from horizontal"));
  gtk_widget_set_tooltip_text(g->softness, _("width of the streaks or trails"));
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
