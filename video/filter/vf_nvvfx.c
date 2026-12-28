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
#include <stdint.h>

#include "common/common.h"
#include "common/msg.h"
#include "filters/filter_internal.h"
#include "filters/user_filters.h"
#include "osdep/timer.h"
#include "video/mp_image.h"
#include "video/mp_image_pool.h"

#define FFNV_LOG_FUNC(ctx, ...) MP_ERR((struct mp_filter *)ctx, __VA_ARGS__)
#define FFNV_DEBUG_LOG_FUNC(ctx, ...) \
    MP_DBG((struct mp_filter *)ctx, __VA_ARGS__)
#include <ffnvcodec/dynlink_loader.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>

// Linux Video Effects SDK 1.3. Keep SDK-owned images and effects opaque.
// The runtime is optional even on builds that enable the filter.
struct image;
struct effect;
enum {
    NVCV_RGBA = 6, NVCV_YUV420 = 10, NVCV_U8 = 1, NVCV_CUDA = 1,
    NVCV_709 = 1, NVCV_FULL_RANGE = 4, NVCV_CHROMA_MPEG1 = 8,
};

struct api {
    void *lib;
    int (*NvVFX_GetVersion)(unsigned *);
    int (*NvVFX_CreateEffect)(const char *, struct effect **);
    void (*NvVFX_DestroyEffect)(struct effect *);
    int (*NvVFX_SetU32)(struct effect *, const char *, unsigned);
    int (*NvVFX_SetF32)(struct effect *, const char *, float);
    int (*NvVFX_SetImage)(struct effect *, const char *, struct image *);
    int (*NvVFX_SetCudaStream)(struct effect *, const char *, CUstream);
    int (*NvVFX_Load)(struct effect *);
    int (*NvVFX_Run)(struct effect *, int);
    const char *(*NvCV_GetErrorStringFromCode)(int);
    int (*NvCVImage_Create)(unsigned, unsigned, int, int, unsigned, unsigned,
                            unsigned, struct image **);
    void (*NvCVImage_Destroy)(struct image *);
    int (*NvCVImage_TransferFromYUV)(const void *, int, int, const void *,
                                     const void *, int, int, int, int, unsigned,
                                     unsigned, struct image *, const void *,
                                     float, CUstream, struct image *);
    int (*NvCVImage_TransferToYUV)(const struct image *, const void *,
                                   const void *, int, int, const void *,
                                   const void *, int, int, int, int, unsigned,
                                   unsigned, float, CUstream, struct image *);
};

struct opts {
    int scale, quality;
    float strength;
};

struct priv {
    struct opts *opts;
    struct api api;
    CudaFunctions *cu;
    AVBufferRef *pool;
    struct effect *fx;
    struct image *input, *output;
    bool disabled, warned;
};

static bool load_api(struct mp_filter *f)
{
    struct priv *p = f->priv;
    struct api *a = &p->api;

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

static bool check_cuda(struct mp_filter *f, CUresult status)
{
    struct priv *p = f->priv;
    if (status == CUDA_SUCCESS)
        return true;
    const char *msg = NULL;
    p->cu->cuGetErrorString(status, &msg);
    MP_ERR(f, "CUDA error %d: %s\n", status, msg ? msg : "unknown");
    return false;
}

static AVCUDADeviceContext *cuda_device(AVBufferRef *frames)
{
    AVHWFramesContext *ctx = (void *)frames->data;
    return ctx->device_ctx->hwctx;
}

static void release_effect(struct mp_filter *f)
{
    struct priv *p = f->priv;
    if (!p->pool)
        return;

    CUcontext prev;
    CUcontext ctx = cuda_device(p->pool)->cuda_ctx;
    if (check_cuda(f, p->cu->cuCtxPushCurrent(ctx))) {
        if (p->fx)
            p->api.NvVFX_DestroyEffect(p->fx);
        if (p->input)
            p->api.NvCVImage_Destroy(p->input);
        if (p->output)
            p->api.NvCVImage_Destroy(p->output);
        check_cuda(f, p->cu->cuCtxPopCurrent(&prev));
    }
    p->fx = NULL;
    p->input = p->output = NULL;
    av_buffer_unref(&p->pool);
}

#define VFX(call) do {                                                    \
        int status = p->api.call;                                         \
        if (status) {                                                     \
            MP_ERR(f, "%s failed (%d): %s\n", #call, status,              \
                   p->api.NvCV_GetErrorStringFromCode(status));           \
            return false;                                                 \
        }                                                                 \
    } while (0)

static bool init_effect(struct mp_filter *f, int w, int h, CUstream stream)
{
    struct priv *p = f->priv;
    int scale = p->opts->scale;

    VFX(NvVFX_CreateEffect("VideoSuperRes", &p->fx));
    VFX(NvVFX_SetCudaStream(p->fx, "CudaStream", stream));
    VFX(NvVFX_SetU32(p->fx, "QualityLevel", p->opts->quality));
    VFX(NvVFX_SetF32(p->fx, "Strength", p->opts->strength));
    VFX(NvCVImage_Create(w, h, NVCV_RGBA, NVCV_U8, 0, NVCV_CUDA, 1, &p->input));
    VFX(NvCVImage_Create(w * scale, h * scale, NVCV_RGBA, NVCV_U8, 0,
                         NVCV_CUDA, 1, &p->output));
    VFX(NvVFX_SetImage(p->fx, "SrcImage0", p->input));
    VFX(NvVFX_SetImage(p->fx, "DstImage0", p->output));
    VFX(NvVFX_Load(p->fx));
    MP_INFO(f, "NVIDIA VSR %dx%d -> %dx%d, quality %d, strength %.2f\n",
            w, h, w * scale, h * scale, p->opts->quality, p->opts->strength);
    return true;
}

static bool run_effect(struct mp_filter *f, struct mp_image *src,
                       struct mp_image *dst, CUstream stream)
{
    struct priv *p = f->priv;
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

static struct mp_image *upscale(struct mp_filter *f, struct mp_image *src)
{
    struct priv *p = f->priv;
    AVHWFramesContext *in = (void *)src->hwctx->data;
    int scale = p->opts->scale;
    int w = src->w * scale;
    int h = src->h * scale;

    if (!p->api.lib && !load_api(f))
        return NULL;

    if (p->pool) {
        AVHWFramesContext *out = (void *)p->pool->data;
        if (out->device_ctx != in->device_ctx || out->width != w ||
            out->height != h)
            release_effect(f);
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

    mp_image_copy_attributes(dst, src);
    dst->params.crop.x0 *= scale;
    dst->params.crop.y0 *= scale;
    dst->params.crop.x1 *= scale;
    dst->params.crop.y1 *= scale;

    AVCUDADeviceContext *dev = cuda_device(src->hwctx);
    CUcontext prev;
    bool ok = check_cuda(f, p->cu->cuCtxPushCurrent(dev->cuda_ctx));
    if (ok) {
        ok = run_effect(f, src, dst, dev->stream);
        // Complete reads before releasing the decoder surface, even on errors.
        ok &= check_cuda(f, p->cu->cuStreamSynchronize(dev->stream));
        ok &= check_cuda(f, p->cu->cuCtxPopCurrent(&prev));
    }
    if (!ok)
        mp_image_unrefp(&dst);
    return dst;
}

static bool supported(struct mp_image *img, int scale)
{
    struct mp_image_params *par = &img->params;
    // Avoid scaling 4K sources to 8K or larger by accident.
    int longer = MPMAX(img->w, img->h);
    int shorter = MPMIN(img->w, img->h);
    return longer <= 3840 / scale && shorter <= 2160 / scale &&
           img->imgfmt == IMGFMT_CUDA && par->hw_subfmt == IMGFMT_NV12 &&
           img->hwctx && img->planes[0] && img->planes[1] &&
           !(img->fields & MP_IMGFIELD_INTERLACED) &&
           !(img->w % 2 || img->h % 2) &&
           !pl_color_space_is_hdr(&par->color) &&
           (par->repr.sys == PL_COLOR_SYSTEM_BT_601 ||
            par->repr.sys == PL_COLOR_SYSTEM_BT_709) &&
           (par->chroma_location == PL_CHROMA_LEFT ||
            par->chroma_location == PL_CHROMA_CENTER);
}

static void process(struct mp_filter *f)
{
    struct priv *p = f->priv;
    if (!mp_pin_can_transfer_data(f->ppins[1], f->ppins[0]))
        return;

    struct mp_frame frame = mp_pin_out_read(f->ppins[0]);
    if (frame.type == MP_FRAME_VIDEO && !p->disabled) {
        struct mp_image *src = frame.data;
        if (!supported(src, p->opts->scale)) {
            if (!p->warned)
                MP_WARN(f, "Bypassing VSR. Requires progressive NVDEC NV12 "
                           "SDR (BT.601/709) and output up to 3840x2160.\n");
            release_effect(f);
            p->warned = true;
        } else {
            p->warned = false;
            int64_t start = mp_time_ns();
            struct mp_image *dst = upscale(f, src);
            if (dst) {
                MP_TRACE(f, "VSR time %.3f ms\n",
                         MP_TIME_NS_TO_MS(mp_time_ns() - start));
                mp_image_unrefp(&src);
                frame.data = dst;
            } else {
                release_effect(f);
                MP_ERR(f, "Disabling VSR. Passing through original frames.\n");
                p->disabled = true;
            }
        }
    }
    mp_pin_in_write(f->ppins[1], frame);
}

static void destroy(struct mp_filter *f)
{
    struct priv *p = f->priv;
    release_effect(f);
    if (p->api.lib)
        dlclose(p->api.lib);
    cuda_free_functions(&p->cu);
}

static const struct mp_filter_info filter = {
    .name = "nvvfx",
    .process = process,
    .destroy = destroy,
    .priv_size = sizeof(struct priv),
};

static struct mp_filter *create(struct mp_filter *parent, void *options)
{
    struct mp_filter *f = mp_filter_create(parent, &filter);
    if (!f) {
        talloc_free(options);
        return NULL;
    }
    struct priv *p = f->priv;
    p->opts = talloc_steal(p, options);
    mp_filter_add_pin(f, MP_PIN_IN, "in");
    mp_filter_add_pin(f, MP_PIN_OUT, "out");
    return f;
}

#define OPT_BASE_STRUCT struct opts
const struct mp_user_filter_entry vf_nvvfx = {
    .desc = {
        .name = "nvvfx",
        .description = "NVIDIA Video Super Resolution on CUDA frames",
        .priv_size = sizeof(struct opts),
        .priv_defaults = &(const struct opts){
            .scale = 2, .quality = 3, .strength = 1,
        },
        .options = (const m_option_t[]){
            {"scale", OPT_INT(scale), M_RANGE(1, 4)},
            {"quality", OPT_CHOICE(quality, {"bicubic", 0}, {"low", 1},
                                   {"medium", 2}, {"high", 3}, {"ultra", 4})},
            {"strength", OPT_FLOAT(strength), M_RANGE(0, 1)},
            {0}
        },
    },
    .create = create,
};
