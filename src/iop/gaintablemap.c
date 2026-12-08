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

/* Applies the DNG ProfileGainTableMap: a smooth grid of gain curves over the
   frame, indexed by a weighted sum of each pixel's linear ProPhoto RGB. Apple
   ProRAW stores its local tone mapping this way, and without it the shadows
   of a high-contrast or night frame stay where the sensor put them.

   The lookup follows rawler's ProfileRender (dnglab, LGPL-2.1,
   rawler/src/dng/profile_render/{gain_table_map,mod}.rs), whose render is
   within about 0.2 EV of the phone's own JPEG on ProRAW. The module sits
   before every geometry module, so the map is addressed in raw coordinates
   as dng_opcode.c's GainMap is. */

#include "bauhaus/bauhaus.h"
#include "common/colorspaces.h"
#include "common/colorspaces_inline_conversions.h"
#include "common/dng_opcode.h"
#include "common/image_cache.h"
#include "common/math.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "gui/gtk.h"
#include "iop/iop_api.h"
#include <gtk/gtk.h>
#include <stdlib.h>

DT_MODULE_INTROSPECTION(1, dt_iop_gaintablemap_params_t)

typedef struct dt_iop_gaintablemap_params_t
{
  int dummy;
} dt_iop_gaintablemap_params_t;

typedef struct dt_iop_gaintablemap_data_t
{
  dt_imgid_t imgid;
  dt_dng_gain_table_map_t *gtm;  // a copy, so a reload cannot free it under the pipe
  // camera RGB balanced for the as-shot illuminant -> linear ProPhoto RGB
  dt_colormatrix_t cam_to_prophoto;
  dt_aligned_pixel_t as_shot;    // as-shot white balance, green = 1
  float key_scale;               // 2^BaselineExposure, see process()
} dt_iop_gaintablemap_data_t;

typedef struct dt_iop_gaintablemap_gui_data_t
{
  GtkWidget *info;
} dt_iop_gaintablemap_gui_data_t;

typedef struct dt_iop_gaintablemap_global_data_t
{
  int kernel_gaintablemap;
} dt_iop_gaintablemap_global_data_t;

const char *name()
{
  return _("embedded tone map");
}

const char *aliases()
{
  return _("gain table map|ProRAW|local tone mapping|dng");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self,
                                _("apply the local tone mapping the camera stored in the DNG"),
                                _("corrective"),
                                _("linear, RGB, scene-referred"),
                                _("linear, RGB"),
                                _("linear, RGB, scene-referred"));
}

int flags()
{
  return IOP_FLAGS_ONE_INSTANCE | IOP_FLAGS_ALLOW_TILING;
}

int default_group()
{
  return IOP_GROUP_TONE | IOP_GROUP_TECHNICAL;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

static gboolean _has_map(const dt_imgid_t imgid)
{
  const dt_image_t *img = dt_image_cache_get(imgid, 'r');
  const gboolean has = img && img->dng_gain_table_map;
  dt_image_cache_read_release(img);
  return has;
}

/* The map is indexed by linear ProPhoto RGB rendered at the file's own white
   balance, so a white balance change in darktable must not move it. Undo
   the pipe's coefficients, balance for the as-shot illuminant and convert
   with the camera matrix, which expects data balanced so that its white is
   (1,1,1). That treats the as-shot balance like D65's, a von Kries step in
   camera space rather than the DNG SDK's full adaptation; the input weights
   lean on the maximum and on green, so the difference stays small. */
static void _camera_to_prophoto(const dt_image_t *img, dt_colormatrix_t out)
{
  double cam_to_rgb[3][4];
  if(!dt_colorspaces_conversion_matrices_rgb(img->adobe_XYZ_to_CAM, NULL, cam_to_rgb,
                                             img->d65_color_matrix, NULL))
  {
    dt_print(DT_DEBUG_PIPE, "[gaintablemap] no camera matrix, keying on camera RGB");
    for(int i = 0; i < 3; i++)
      for(int j = 0; j < 4; j++) out[i][j] = (i == j) ? 1.0f : 0.0f;
    return;
  }

  // linear Rec.709 -> ProPhoto, through XYZ D50, one column at a time
  dt_colormatrix_t rec709_to_prophoto;
  for(int j = 0; j < 3; j++)
  {
    const dt_aligned_pixel_t rgb = { j == 0, j == 1, j == 2, 0.0f };
    dt_aligned_pixel_t xyz, pro;
    dt_Rec709_to_XYZ_D50(rgb, xyz);
    dt_XYZ_to_prophotorgb(xyz, pro);
    for(int i = 0; i < 3; i++) rec709_to_prophoto[i][j] = pro[i];
  }

  for(int i = 0; i < 3; i++)
  {
    for(int j = 0; j < 3; j++)
    {
      double sum = 0.0;
      for(int k = 0; k < 3; k++) sum += rec709_to_prophoto[i][k] * cam_to_rgb[k][j];
      out[i][j] = sum;
    }
    out[i][3] = 0.0f;
  }
}

void commit_params(dt_iop_module_t *self,
                   dt_iop_params_t *params,
                   dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_gaintablemap_data_t *d = piece->data;
  const dt_imgid_t imgid = pipe->image.id;

  if(!d->gtm || d->imgid != imgid)
  {
    g_free(d->gtm);
    d->gtm = NULL;
    d->imgid = imgid;

    const dt_image_t *img = dt_image_cache_get(imgid, 'r');
    if(img && img->dng_gain_table_map)
    {
      const size_t size = dt_dng_gain_table_map_size(img->dng_gain_table_map);
      d->gtm = g_malloc(size);
      memcpy(d->gtm, img->dng_gain_table_map, size);
      _camera_to_prophoto(img, d->cam_to_prophoto);
      const gboolean valid_wb = isfinite(img->wb_coeffs[0]) && isfinite(img->wb_coeffs[2])
                                && img->wb_coeffs[1] > 0.0f;
      for_three_channels(c)
        d->as_shot[c] = valid_wb ? img->wb_coeffs[c] / img->wb_coeffs[1] : 1.0f;
      d->key_scale = exp2f(img->dng_baseline_exposure);
    }
    dt_image_cache_read_release(img);
  }

  if(!d->gtm) piece->enabled = FALSE;
}

void init_pipe(dt_iop_module_t *self,
               dt_dev_pixelpipe_t *pipe,
               dt_dev_pixelpipe_iop_t *piece)
{
  piece->data = calloc(1, sizeof(dt_iop_gaintablemap_data_t));
}

void cleanup_pipe(dt_iop_module_t *self,
                  dt_dev_pixelpipe_t *pipe,
                  dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_gaintablemap_data_t *d = piece->data;
  if(d) g_free(d->gtm);
  free(piece->data);
  piece->data = NULL;
}

/* The pipe's data is camera RGB with its own white balance applied; fold
   undoing it into the matrix that gives the map's key */
static void _key_matrix(const dt_iop_gaintablemap_data_t *d,
                        const dt_dev_pixelpipe_iop_t *piece,
                        dt_colormatrix_t key)
{
  const dt_iop_buffer_dsc_t *dsc = &piece->dsc_in;
  dt_aligned_pixel_t balance = { 1.0f, 1.0f, 1.0f, 0.0f };
  if(dsc->temperature.enabled && dsc->temperature.coeffs[1] > 0.0f)
    for_three_channels(c)
    {
      const float applied = dsc->temperature.coeffs[c] / dsc->temperature.coeffs[1];
      balance[c] = applied > 0.0f ? d->as_shot[c] / applied : 1.0f;
    }

  for(int i = 0; i < 3; i++)
  {
    for(int j = 0; j < 3; j++) key[i][j] = d->cam_to_prophoto[i][j] * balance[j];
    key[i][3] = 0.0f;
  }
}

typedef struct _geometry_t
{
  float x0, y0, step, raw_w, raw_h;
} _geometry_t;

/* raw coordinates of the buffer, as demosaic derives them for its GainMap:
   every module between it and this one keeps the geometry */
static _geometry_t _geometry(const dt_dev_pixelpipe_iop_t *piece,
                             const dt_iop_roi_t *roi)
{
  const dt_image_t *img = &piece->pipe->image;
  return (_geometry_t){ .x0 = (float)img->crop_x + roi->x / roi->scale,
                        .y0 = (float)img->crop_y + roi->y / roi->scale,
                        .step = 1.0f / roi->scale,
                        .raw_w = (float)img->width,
                        .raw_h = (float)img->height };
}

/* Keep in step with gaintablemap.cl. The key is the pixel at the file's own
   exposure: rawler clips it to white, then scales it by a positive
   BaselineExposure and its input weights by a negative one, which comes to
   the same as scaling it by 2^BaselineExposure either way. Apple's weights
   carry the inverse, so its key ends up near the unscaled raw value. */
static inline float _gain(const dt_dng_gain_table_map_t *gtm,
                          const dt_colormatrix_t key,
                          const float key_scale,
                          const float *const pixel,
                          const float x_map,
                          const float y_map)
{
  dt_aligned_pixel_t rgb;
  for_three_channels(c)
    rgb[c] = CLAMPF(key[c][0] * pixel[0] + key[c][1] * pixel[1] + key[c][2] * pixel[2],
                    0.0f, 1.0f) * key_scale;

  const float *w = gtm->input_weights;
  float weight = w[0] * rgb[0] + w[1] * rgb[1] + w[2] * rgb[2]
               + w[3] * fminf(rgb[0], fminf(rgb[1], rgb[2]))
               + w[4] * fmaxf(rgb[0], fmaxf(rgb[1], rgb[2]));
  weight = CLAMPF(weight, 0.0f, 1.0f);
  if(gtm->gamma != 1.0f) weight = powf(weight, gtm->gamma);

  const int pv = gtm->points_v, ph = gtm->points_h, pn = gtm->points_n;
  const float scaled = weight * pn;
  const int n0 = MIN((int)scaled, pn - 1);
  const int n1 = MIN(n0 + 1, pn - 1);
  const float nf = scaled - n0;

  const int x0 = MIN((int)x_map, ph - 1), x1 = MIN(x0 + 1, ph - 1);
  const int y0 = MIN((int)y_map, pv - 1), y1 = MIN(y0 + 1, pv - 1);
  const float xf = x_map - x0, yf = y_map - y0;

  const float *g = gtm->gains;
#define ENTRY(Y, X) \
  (g[((size_t)(Y) * ph + (X)) * pn + n0] * (1.0f - nf) + g[((size_t)(Y) * ph + (X)) * pn + n1] * nf)
  const float top = ENTRY(y0, x0) * (1.0f - xf) + ENTRY(y0, x1) * xf;
  const float bottom = ENTRY(y1, x0) * (1.0f - xf) + ENTRY(y1, x1) * xf;
#undef ENTRY
  return top * (1.0f - yf) + bottom * yf;
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const ivoid,
             void *const ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  const dt_iop_gaintablemap_data_t *d = piece->data;
  const dt_dng_gain_table_map_t *gtm = d->gtm;
  const float *const restrict in = (const float *)ivoid;
  float *const restrict out = (float *)ovoid;
  const int width = roi_out->width;
  const int height = roi_out->height;

  dt_colormatrix_t key;
  _key_matrix(d, piece, key);
  const _geometry_t geo = _geometry(piece, roi_out);
  const float key_scale = d->key_scale;

  dt_print_pipe(DT_DEBUG_PIPE, "gain table map", piece->pipe, self, DT_DEVICE_CPU,
                roi_in, roi_out, "%ux%ux%u map, raw origin=%.1f,%.1f step=%.3f",
                gtm->points_v, gtm->points_h, gtm->points_n, geo.x0, geo.y0, geo.step);

  DT_OMP_FOR()
  for(int row = 0; row < height; row++)
  {
    // pixel centered, as dt_dng_gain_map_apply()
    const float rel_y = (geo.y0 + (row + 0.5f) * geo.step) / geo.raw_h;
    const float y_map = CLAMPF((rel_y - gtm->origin_v) / gtm->spacing_v,
                               0.0f, (float)(gtm->points_v - 1));
    for(int col = 0; col < width; col++)
    {
      const size_t k = 4 * ((size_t)row * width + col);
      const float rel_x = (geo.x0 + (col + 0.5f) * geo.step) / geo.raw_w;
      const float x_map = CLAMPF((rel_x - gtm->origin_h) / gtm->spacing_h,
                                 0.0f, (float)(gtm->points_h - 1));
      const float gain = _gain(gtm, key, key_scale, in + k, x_map, y_map);
      for_three_channels(c) out[k + c] = in[k + c] * gain;
      out[k + 3] = in[k + 3];
    }
  }
}

#ifdef HAVE_OPENCL
int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  const dt_iop_gaintablemap_data_t *d = piece->data;
  const dt_iop_gaintablemap_global_data_t *gd = self->global_data;
  const dt_dng_gain_table_map_t *gtm = d->gtm;
  const int devid = piece->pipe->devid;
  const int width = roi_out->width;
  const int height = roi_out->height;

  dt_colormatrix_t key;
  _key_matrix(d, piece, key);
  const _geometry_t geo = _geometry(piece, roi_out);

  // rows of three, as the kernel reads them
  float key3[9];
  for(int i = 0; i < 3; i++)
    for(int j = 0; j < 3; j++) key3[3 * i + j] = key[i][j];
  float params[13] = { gtm->spacing_v, gtm->spacing_h, gtm->origin_v, gtm->origin_h,
                       gtm->input_weights[0], gtm->input_weights[1], gtm->input_weights[2],
                       gtm->input_weights[3], gtm->input_weights[4], gtm->gamma,
                       d->key_scale, 0.0f, 0.0f };

  const size_t ngains = (size_t)gtm->points_v * gtm->points_h * gtm->points_n;
  int err = DT_OPENCL_SYSMEM_ALLOCATION;
  cl_mem dev_gains = dt_opencl_copy_host_to_device_constant(devid, ngains * sizeof(float),
                                                            (void *)gtm->gains);
  cl_mem dev_key = dt_opencl_copy_host_to_device_constant(devid, sizeof(key3), key3);
  cl_mem dev_params = dt_opencl_copy_host_to_device_constant(devid, sizeof(params), params);
  if(!dev_gains || !dev_key || !dev_params) goto cleanup;

  const int pv = gtm->points_v, ph = gtm->points_h, pn = gtm->points_n;
  err = dt_opencl_enqueue_kernel_2d_args
    (devid, gd->kernel_gaintablemap, width, height,
     CLARG(dev_in), CLARG(dev_out), CLARG(width), CLARG(height),
     CLARG(dev_gains), CLARG(dev_key), CLARG(dev_params),
     CLARG(pv), CLARG(ph), CLARG(pn),
     CLARG(geo.x0), CLARG(geo.y0), CLARG(geo.step), CLARG(geo.raw_w), CLARG(geo.raw_h));

cleanup:
  dt_opencl_release_mem_object(dev_gains);
  dt_opencl_release_mem_object(dev_key);
  dt_opencl_release_mem_object(dev_params);
  return err;
}
#endif

void init_global(dt_iop_module_so_t *self)
{
  const int program = 202; // gaintablemap.cl, from programs.conf
  dt_iop_gaintablemap_global_data_t *gd = malloc(sizeof(dt_iop_gaintablemap_global_data_t));
  self->data = gd;
  gd->kernel_gaintablemap = dt_opencl_create_kernel(program, "gaintablemap");
}

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_iop_gaintablemap_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_gaintablemap);
  free(self->data);
  self->data = NULL;
}

void reload_defaults(dt_iop_module_t *self)
{
  // on by default wherever the file carries a map, as the camera's own
  // render would have it
  const gboolean has_map = _has_map(self->dev->image_storage.id);
  self->default_enabled = has_map;
  self->hide_enable_button = !has_map;
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_gaintablemap_gui_data_t *g = self->gui_data;

  gchar *text = NULL;
  const dt_image_t *img = dt_image_cache_get(self->dev->image_storage.id, 'r');
  const dt_dng_gain_table_map_t *gtm = img ? img->dng_gain_table_map : NULL;
  if(gtm)
    text = g_strdup_printf(_("the camera's local tone map,\n"
                             "%u x %u points with %u gains each"),
                           gtm->points_h, gtm->points_v, gtm->points_n);
  else
    text = g_strdup(_("this image has no embedded tone map"));
  dt_image_cache_read_release(img);

  gtk_label_set_text(GTK_LABEL(g->info), text);
  g_free(text);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_gaintablemap_gui_data_t *g = IOP_GUI_ALLOC(gaintablemap);
  g->info = dt_ui_label_new("");
  gtk_label_set_line_wrap(GTK_LABEL(g->info), TRUE);
  self->widget = dt_gui_vbox(g->info);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
