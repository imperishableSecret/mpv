/*
 * This file is part of mpv.
 *
 * mpv is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * mpv is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with mpv.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "vf_nvvfx.h"

// Return the first reason to bypass, before loading the SDK or touching
// any device memory. Dimensions here are visible, not allocation sizes.
const char *mp_nvvfx_check_input(const struct mp_image *img,
                                 const struct nvvfx_opts *opts)
{
    const struct mp_image_params *par = &img->params;
    int scale = opts->scale;
    if (scale < 1 || scale > 4)
        return "invalid scale";
    if (img->w <= 0 || img->h <= 0 || img->w % 2 || img->h % 2 ||
        (img->fields & MP_IMGFIELD_INTERLACED))
        return "requires progressive video with even dimensions";
    if (MPMAX(img->w, img->h) > 3840 / scale ||
        MPMIN(img->w, img->h) > 2160 / scale)
        return "output exceeds 3840x2160";

    bool cuda = img->imgfmt == IMGFMT_CUDA;
    bool vulkan = HAVE_VULKAN && img->imgfmt == IMGFMT_VULKAN;
    if ((!cuda && !vulkan) || !img->hwctx || !img->planes[0])
        return "requires hardware decoding";
    const AVHWFramesContext *fc = (void *)img->hwctx->data;
    if (!fc || !fc->device_ctx || fc->width < img->w || fc->height < img->h ||
        fc->format != (cuda ? AV_PIX_FMT_CUDA : AV_PIX_FMT_VULKAN))
        return "invalid hardware frames context";
    if (par->hw_subfmt != IMGFMT_NV12 &&
        !(vulkan && par->hw_subfmt == IMGFMT_P010))
        return "requires NV12 or Vulkan P010";
    enum AVPixelFormat sw = par->hw_subfmt == IMGFMT_P010 ? AV_PIX_FMT_P010
                                                          : AV_PIX_FMT_NV12;
    if (fc->sw_format != sw)
        return "inconsistent hardware surface format";
    if (cuda && (!img->planes[1] || img->stride[0] < img->w ||
                 img->stride[1] < img->w))
        return "invalid NV12 plane layout";
    if (par->chroma_location != PL_CHROMA_LEFT &&
        par->chroma_location != PL_CHROMA_CENTER &&
        !(vulkan && par->chroma_location == PL_CHROMA_TOP_LEFT))
        return "unsupported chroma location";

    // Dynamic metadata can describe regions in the original image or
    // transforms that must happen before converting YUV to RGB.
    if (img->dovi || img->enhancement_layer || par->repr.dovi)
        return "Dolby Vision or enhancement layer";
    for (int i = 0; i < img->num_ff_side_data; i++) {
        switch (img->ff_side_data[i].type) {
        case AV_FRAME_DATA_DOVI_RPU_BUFFER:
        case AV_FRAME_DATA_DOVI_METADATA:
        case AV_FRAME_DATA_DYNAMIC_HDR_PLUS:
        case AV_FRAME_DATA_DYNAMIC_HDR_VIVID:
            return "dynamic HDR metadata";
        }
    }

    if (pl_color_space_is_hdr(&par->color)) {
        if (!opts->hdr)
            return "HDR processing is disabled";
        if (par->hw_subfmt != IMGFMT_P010 ||
            par->repr.sys != PL_COLOR_SYSTEM_BT_2020_NC ||
            par->color.primaries != PL_COLOR_PRIM_BT_2020 ||
            (par->color.transfer != PL_COLOR_TRC_PQ &&
             par->color.transfer != PL_COLOR_TRC_HLG))
            return "requires BT.2020 P010 with PQ or HLG";
    } else if (par->repr.sys != PL_COLOR_SYSTEM_BT_601 &&
               par->repr.sys != PL_COLOR_SYSTEM_BT_709)
    {
        return "unsupported SDR matrix";
    }
    return NULL;
}

void mp_nvvfx_output_params(struct mp_image_params *par,
                            struct pl_bit_encoding bits, int scale)
{
    if (par->hw_subfmt == IMGFMT_RGB0 || par->hw_subfmt == IMGFMT_X2BGR10) {
        par->repr = pl_color_repr_rgb;
        par->repr.bits = bits;
        par->chroma_location = PL_CHROMA_CENTER;
    }
    par->crop.x0 *= scale;
    par->crop.y0 *= scale;
    par->crop.x1 *= scale;
    par->crop.y1 *= scale;
}
