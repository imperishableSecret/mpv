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

#include "test_utils.h"
#include "video/filter/vf_nvvfx.h"

// Dummy references are only used to test eligibility. No driver is loaded.
static AVHWDeviceContext device;
static AVHWFramesContext frames;
static AVBufferRef ref = {.data = (uint8_t *)&frames};
static uint8_t plane;

static struct mp_image input(void)
{
    frames = (AVHWFramesContext){
        .format = AV_PIX_FMT_CUDA, .sw_format = AV_PIX_FMT_NV12,
        .width = 3840, .height = 2160, .device_ctx = &device,
    };
    return (struct mp_image){
        .w = 1920, .h = 1080,
        .imgfmt = IMGFMT_CUDA,
        .params = {
            .hw_subfmt = IMGFMT_NV12,
            .chroma_location = PL_CHROMA_LEFT,
            .repr.sys = PL_COLOR_SYSTEM_BT_709,
            .color.transfer = PL_COLOR_TRC_BT_1886,
        },
        .hwctx = &ref,
        .planes = {&plane, &plane},
        .stride = {1920, 1920},
    };
}

static void check_input(void)
{
    struct nvvfx_opts opts = {.scale = 2};
    struct mp_image img = input();
    assert_false(mp_nvvfx_check_input(&img, &opts));
    frames.height = 1078;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    frames.height = 2160;
    img.w = 1922;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    img = input();
    img.w = 1080;
    img.h = 1920;
    assert_false(mp_nvvfx_check_input(&img, &opts));
    img.w = 1079;
    assert_true(mp_nvvfx_check_input(&img, &opts));

    img = input();
    img.fields = MP_IMGFIELD_INTERLACED;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    img = input();
    img.stride[1] = -1920;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    img = input();
    img.planes[1] = NULL;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    img = input();
    img.hwctx = NULL;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    img = input();
    img.imgfmt = IMGFMT_NV12;
    assert_true(mp_nvvfx_check_input(&img, &opts));

    img = input();
    img.params.hw_subfmt = IMGFMT_P010;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    img.imgfmt = IMGFMT_VULKAN;
    frames.format = AV_PIX_FMT_VULKAN;
    frames.sw_format = AV_PIX_FMT_P010;
    img.planes[1] = NULL;
    img.params.chroma_location = PL_CHROMA_TOP_LEFT;
    assert_int_equal(!mp_nvvfx_check_input(&img, &opts), HAVE_VULKAN);
    img.params.repr.sys = PL_COLOR_SYSTEM_BT_2020_NC;
    img.params.color.primaries = PL_COLOR_PRIM_BT_2020;
    img.params.color.transfer = PL_COLOR_TRC_PQ;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    opts.hdr = true;
    assert_int_equal(!mp_nvvfx_check_input(&img, &opts), HAVE_VULKAN);
    img.params.color.transfer = PL_COLOR_TRC_HLG;
    assert_int_equal(!mp_nvvfx_check_input(&img, &opts), HAVE_VULKAN);
    img.w = 3840;
    img.h = 2160;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    opts.scale = 1;
    assert_int_equal(!mp_nvvfx_check_input(&img, &opts), HAVE_VULKAN);
    img.dovi = &ref;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    img.dovi = NULL;
    img.ff_side_data = &(struct mp_ff_side_data){
        .type = AV_FRAME_DATA_DYNAMIC_HDR_PLUS,
    };
    img.num_ff_side_data = 1;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    img.ff_side_data->type = AV_FRAME_DATA_DOVI_RPU_BUFFER;
    assert_true(mp_nvvfx_check_input(&img, &opts));
    img.num_ff_side_data = 0;
    frames.sw_format = AV_PIX_FMT_NV12;
    img.params.hw_subfmt = IMGFMT_NV12;
    assert_true(mp_nvvfx_check_input(&img, &opts));
}

static void check_output(void)
{
    struct mp_image_params par = {
        .hw_subfmt = IMGFMT_X2BGR10,
        .repr = {.sys = PL_COLOR_SYSTEM_BT_2020_NC,
                 .levels = PL_COLOR_LEVELS_LIMITED},
        .color = {.transfer = PL_COLOR_TRC_PQ,
                  .primaries = PL_COLOR_PRIM_BT_2020,
                  .hdr = {.max_luma = 1000, .max_cll = 900, .max_fall = 400}},
        .crop = {12, 20, 1908, 1060},
    };
    struct pl_bit_encoding bits = {.color_depth = 10, .sample_depth = 10};
    mp_nvvfx_output_params(&par, bits, 2);
    assert_int_equal(par.crop.x0, 24);
    assert_int_equal(par.crop.y0, 40);
    assert_int_equal(par.crop.x1, 3816);
    assert_int_equal(par.crop.y1, 2120);
    assert_int_equal(par.repr.sys, PL_COLOR_SYSTEM_RGB);
    assert_int_equal(par.repr.levels, PL_COLOR_LEVELS_FULL);
    assert_int_equal(par.repr.bits.color_depth, 10);
    assert_int_equal(par.color.transfer, PL_COLOR_TRC_PQ);
    assert_int_equal(par.color.primaries, PL_COLOR_PRIM_BT_2020);
    assert_int_equal(par.color.hdr.max_luma, 1000);
    assert_int_equal(par.color.hdr.max_cll, 900);
    assert_int_equal(par.color.hdr.max_fall, 400);
}

int main(void)
{
    check_input();
    check_output();
    return 0;
}
