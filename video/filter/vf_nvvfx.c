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

#include <dlfcn.h>
#include <string.h>

#include "filters/user_filters.h"
#include "osdep/timer.h"
#include "vf_nvvfx.h"

static bool load_api(struct mp_filter *f)
{
    struct nvvfx_priv *p = f->priv;
    struct nvvfx_api *a = &p->api;

    if (cuda_load_functions(&p->cu, f) < 0)
        return false;

    a->lib = dlopen("libVideoFX.so", RTLD_NOW | RTLD_LOCAL);
    if (!a->lib) {
        MP_ERR(f, "Cannot load NVIDIA VFX: %s\n", dlerror());
        return false;
    }

#define LOAD(name) do {                                      \
        a->name = dlsym(a->lib, #name);                      \
        if (!a->name) {                                      \
            MP_ERR(f, "Missing VFX symbol: %s\n", #name);    \
            return false;                                    \
        }                                                    \
    } while (0)

    LOAD(NvVFX_GetVersion);
    LOAD(NvVFX_CreateEffect);
    LOAD(NvVFX_DestroyEffect);
    LOAD(NvVFX_SetU32);
    LOAD(NvVFX_SetF32);
    LOAD(NvVFX_SetImage);
    LOAD(NvVFX_SetCudaStream);
    LOAD(NvVFX_Load);
    LOAD(NvVFX_Run);
    LOAD(NvCV_GetErrorStringFromCode);
    LOAD(NvCVImage_Create);
#if HAVE_VULKAN
    LOAD(NvCVImage_Init);
    LOAD(NvCVImage_Dealloc);
#endif
    LOAD(NvCVImage_Destroy);
    LOAD(NvCVImage_TransferFromYUV);
    LOAD(NvCVImage_TransferToYUV);
#undef LOAD

    unsigned version = 0;
    if (a->NvVFX_GetVersion(&version) || (version >> 16) != 0x0103) {
        MP_ERR(f, "Expected VFX SDK 1.3.x, got 0x%08x\n", version);
        return false;
    }
    return true;
}

bool mp_nvvfx_check_cuda(struct mp_filter *f, CUresult status,
                         const char *call)
{
    struct nvvfx_priv *p = f->priv;
    if (status == CUDA_SUCCESS)
        return true;
    const char *msg = NULL;
    p->cu->cuGetErrorString(status, &msg);
    MP_ERR(f, "%s failed (%d): %s\n", call, status, msg ? msg : "unknown");
    return false;
}

static AVCUDADeviceContext *cuda_device(AVBufferRef *frames)
{
    AVHWFramesContext *ctx = (void *)frames->data;
    return ctx->device_ctx->hwctx;
}

static void release_effect(struct mp_filter *f)
{
    struct nvvfx_priv *p = f->priv;
#if HAVE_VULKAN
    if (p->vk)
        mp_nvvfx_vk_destroy(f);
#endif
    if (!p->pool)
        return;

    CUcontext prev;
    CUcontext ctx = cuda_device(p->pool)->cuda_ctx;
    if (CUDA(cuCtxPushCurrent(ctx))) {
        if (p->fx)
            p->api.NvVFX_DestroyEffect(p->fx);
        if (p->input)
            p->api.NvCVImage_Destroy(p->input);
        if (p->output)
            p->api.NvCVImage_Destroy(p->output);
        CUDA(cuCtxPopCurrent(&prev));
    }
    p->fx = NULL;
    p->input = p->output = NULL;
    av_buffer_unref(&p->pool);
}

bool mp_nvvfx_create_effect(struct mp_filter *f, CUstream stream)
{
    struct nvvfx_priv *p = f->priv;
    VFX(NvVFX_CreateEffect("VideoSuperRes", &p->fx));
    VFX(NvVFX_SetCudaStream(p->fx, "CudaStream", stream));
    VFX(NvVFX_SetU32(p->fx, "QualityLevel", p->opts->quality));
    VFX(NvVFX_SetF32(p->fx, "Strength", p->opts->strength));
    return true;
}

static bool init_effect(struct mp_filter *f, int w, int h, CUstream stream)
{
    struct nvvfx_priv *p = f->priv;
    int scale = p->opts->scale;
    if (!mp_nvvfx_create_effect(f, stream))
        return false;
    VFX(NvCVImage_Create(w, h, NVCV_RGBA, NVCV_U8, 0, NVCV_CUDA, 1, &p->input));
    VFX(NvCVImage_Create(w * scale, h * scale, NVCV_RGBA, NVCV_U8, 0,
                         NVCV_CUDA, 1, &p->output));
    VFX(NvVFX_SetImage(p->fx, "SrcImage0", p->input));
    VFX(NvVFX_SetImage(p->fx, "DstImage0", p->output));
    VFX(NvVFX_Load(p->fx));
    MP_VERBOSE(f, "NVIDIA VSR %dx%d -> %dx%d, quality %d, strength %.2f\n",
               w, h, w * scale, h * scale, p->opts->quality, p->opts->strength);
    return true;
}

static bool run_effect(struct mp_filter *f, struct mp_image *src,
                       struct mp_image *dst, CUstream stream)
{
    struct nvvfx_priv *p = f->priv;
    if (!p->fx && !init_effect(f, src->w, src->h, stream))
        return false;

    unsigned cs = 0;
    if (src->params.repr.sys == PL_COLOR_SYSTEM_BT_709)
        cs |= NVCV_709;
    if (src->params.repr.levels == PL_COLOR_LEVELS_FULL)
        cs |= NVCV_FULL_RANGE;
    if (src->params.chroma_location == PL_CHROMA_CENTER)
        cs |= NVCV_CHROMA_MPEG1;

    // NVDEC may pad the luma plane. Use both plane addresses and pitches.
    VFX(NvCVImage_TransferFromYUV(src->planes[0], 1, src->stride[0],
                                  src->planes[1], src->planes[1] + 1, 2,
                                  src->stride[1], NVCV_YUV420, NVCV_U8, cs,
                                  NVCV_CUDA, p->input, NULL, 1, stream, NULL));
    VFX(NvVFX_Run(p->fx, 1));
    VFX(NvCVImage_TransferToYUV(p->output, NULL, dst->planes[0], 1,
                                dst->stride[0], dst->planes[1],
                                dst->planes[1] + 1, 2, dst->stride[1],
                                NVCV_YUV420, NVCV_U8, cs, NVCV_CUDA,
                                1, stream, NULL));
    return true;
}
#undef VFX

static struct mp_image *upscale_cuda(struct mp_filter *f, struct mp_image *src)
{
    struct nvvfx_priv *p = f->priv;
    AVHWFramesContext *in = (void *)src->hwctx->data;
    int scale = p->opts->scale;
    int w = src->w * scale;
    int h = src->h * scale;

    if (p->pool) {
        AVHWFramesContext *out = (void *)p->pool->data;
        if (out->device_ctx != in->device_ctx || out->width != w ||
            out->height != h)
        {
            release_effect(f);
        }
    }
    if (!mp_update_av_hw_frames_pool(&p->pool, in->device_ref, IMGFMT_CUDA,
                                     IMGFMT_NV12, w, h, false))
        return NULL;

    AVFrame *av = av_frame_alloc();
    struct mp_image *dst = NULL;
    if (av && av_hwframe_get_buffer(p->pool, av, 0) >= 0)
        dst = mp_image_from_av_frame(av);
    av_frame_free(&av);
    if (!dst)
        return NULL;

    AVCUDADeviceContext *dev = cuda_device(src->hwctx);
    CUcontext prev;
    bool ok = CUDA(cuCtxPushCurrent(dev->cuda_ctx));
    if (ok) {
        ok = run_effect(f, src, dst, dev->stream);
        // Complete reads before releasing the decoder surface, even on errors.
        ok &= CUDA(cuStreamSynchronize(dev->stream));
        ok &= CUDA(cuCtxPopCurrent(&prev));
    }
    if (!ok)
        mp_image_unrefp(&dst);
    return dst;
}

static struct mp_image *upscale(struct mp_filter *f, struct mp_image *src)
{
    struct nvvfx_priv *p = f->priv;
    int scale = p->opts->scale;
    if (!p->api.lib && !load_api(f))
        return NULL;

    struct mp_image *dst;
#if HAVE_VULKAN
    if (src->imgfmt == IMGFMT_VULKAN) {
        if (p->pool)
            release_effect(f);
        dst = mp_nvvfx_vk_process(f, src);
    } else
#endif
    {
        if (p->vk)
            release_effect(f);
        dst = upscale_cuda(f, src);
    }
    if (!dst)
        return NULL;

    struct pl_bit_encoding bits = dst->params.repr.bits;
    mp_image_copy_attributes(dst, src);
    mp_nvvfx_output_params(&dst->params, bits, scale);
    return dst;
}

static bool command(struct mp_filter *f, struct mp_filter_command *cmd)
{
    struct nvvfx_priv *p = f->priv;
    if (cmd->type == MP_FILTER_COMMAND_IS_ACTIVE) {
        cmd->is_active = p->fx && !p->bypass && !p->disabled && !p->warned;
        return true;
    }
    if (cmd->type != MP_FILTER_COMMAND_TEXT || strcmp(cmd->cmd, "bypass") ||
        p->disabled)
        return false;
    if (!strcmp(cmd->arg, "toggle")) {
        p->bypass = !p->bypass;
    } else if (!strcmp(cmd->arg, "yes")) {
        p->bypass = true;
    } else if (!strcmp(cmd->arg, "no")) {
        p->bypass = false;
    } else {
        return false;
    }
    return true;
}

static void process(struct mp_filter *f)
{
    struct nvvfx_priv *p = f->priv;
    if (!mp_pin_can_transfer_data(f->ppins[1], f->ppins[0]))
        return;

    struct mp_frame frame = mp_pin_out_read(f->ppins[0]);
    if (frame.type != MP_FRAME_VIDEO || p->disabled || p->bypass)
        goto done;

    struct mp_image *src = frame.data;
    const char *reason = mp_nvvfx_check_input(src, p->opts);
    if (reason) {
        if (!p->warned)
            MP_VERBOSE(f, "Bypassing VSR: %s.\n", reason);
        p->warned = true;
        release_effect(f);
        goto done;
    }

    p->warned = false;
    bool trace = mp_msg_test(f->log, MSGL_TRACE);
    int64_t start = trace ? mp_time_ns() : 0;
    struct mp_image *dst = upscale(f, src);
    if (!dst) {
        release_effect(f);
        MP_ERR(f, "Disabling VSR. Passing through original frames.\n");
        p->disabled = true;
        goto done;
    }
    if (trace) {
        MP_TRACE(f, "VSR %s %.3f ms\n",
                 p->vk && !p->opts->benchmark ? "submit" : "time",
                 MP_TIME_NS_TO_MS(mp_time_ns() - start));
    }
    mp_frame_unref(&frame);
    frame = (struct mp_frame){MP_FRAME_VIDEO, dst};

done:
    mp_pin_in_write(f->ppins[1], frame);
}

static void destroy(struct mp_filter *f)
{
    struct nvvfx_priv *p = f->priv;
    release_effect(f);
    if (p->api.lib)
        dlclose(p->api.lib);
    cuda_free_functions(&p->cu);
}

static const struct mp_filter_info filter = {
    .name = "nvvfx",
    .process = process,
    .command = command,
    .destroy = destroy,
    .priv_size = sizeof(struct nvvfx_priv),
};

static struct mp_filter *create(struct mp_filter *parent, void *options)
{
    struct mp_filter *f = mp_filter_create(parent, &filter);
    if (!f) {
        talloc_free(options);
        return NULL;
    }
    struct nvvfx_priv *p = f->priv;
    p->opts = talloc_steal(p, options);
    mp_filter_add_pin(f, MP_PIN_IN, "in");
    mp_filter_add_pin(f, MP_PIN_OUT, "out");
    return f;
}

#define OPT_BASE_STRUCT struct nvvfx_opts
const struct mp_user_filter_entry vf_nvvfx = {
    .desc = {
        .name = "nvvfx",
        .description = "NVIDIA Video Super Resolution on CUDA or Vulkan frames",
        .priv_size = sizeof(struct nvvfx_opts),
        .priv_defaults = &(const struct nvvfx_opts){
            .scale = 2, .quality = 3, .strength = 1,
        },
        .options = (const m_option_t[]){
            {"scale", OPT_INT(scale), M_RANGE(1, 4)},
            {"quality", OPT_CHOICE(quality, {"bicubic", 0}, {"low", 1},
                                   {"medium", 2}, {"high", 3}, {"ultra", 4})},
            {"strength", OPT_FLOAT(strength), M_RANGE(0, 1)},
            {"benchmark", OPT_BOOL(benchmark)},
            {"hdr", OPT_BOOL(hdr)},
            {0}
        },
    },
    .create = create,
};
