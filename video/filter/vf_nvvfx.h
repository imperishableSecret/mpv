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

#pragma once

#include <stdint.h>

#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>

#include "config.h"
#include "common/common.h"
#include "common/msg.h"
#include "filters/filter_internal.h"
#include "video/mp_image.h"
#include "video/mp_image_pool.h"

#define FFNV_LOG_FUNC(ctx, ...) MP_ERR((struct mp_filter *)ctx, __VA_ARGS__)
#define FFNV_DEBUG_LOG_FUNC(ctx, ...) \
    MP_DBG((struct mp_filter *)ctx, __VA_ARGS__)
#include <ffnvcodec/dynlink_loader.h>
#include <libavutil/hwcontext_cuda.h>

// Linux Video Effects SDK 1.3. Keep SDK-owned images and effects opaque.
// The runtime is optional even on builds that enable the filter.
struct nvcv_image;
struct nvvfx_effect;
enum {
    NVCV_RGBA = 6, NVCV_YUV420 = 10, NVCV_RGB10A2 = 13,
    NVCV_U8 = 1, NVCV_P32 = 11,
    NVCV_CPU = 0, NVCV_CUDA = 1,
    NVVFX_IMAGE_ENCODING_RGB10A2 = 1,
    NVCV_709 = 1, NVCV_FULL_RANGE = 4, NVCV_CHROMA_MPEG1 = 8,
};

struct nvvfx_api {
    void *lib;
    int (*NvVFX_GetVersion)(unsigned *);
    int (*NvVFX_CreateEffect)(const char *, struct nvvfx_effect **);
    void (*NvVFX_DestroyEffect)(struct nvvfx_effect *);
    int (*NvVFX_SetU32)(struct nvvfx_effect *, const char *, unsigned);
    int (*NvVFX_SetF32)(struct nvvfx_effect *, const char *, float);
    int (*NvVFX_SetImage)(struct nvvfx_effect *, const char *,
                          struct nvcv_image *);
    int (*NvVFX_SetCudaStream)(struct nvvfx_effect *, const char *, CUstream);
    int (*NvVFX_Load)(struct nvvfx_effect *);
    int (*NvVFX_Run)(struct nvvfx_effect *, int);
    const char *(*NvCV_GetErrorStringFromCode)(int);
    int (*NvCVImage_Create)(unsigned, unsigned, int, int, unsigned, unsigned,
                            unsigned, struct nvcv_image **);
    int (*NvCVImage_Init)(struct nvcv_image *, unsigned, unsigned, int, void *,
                          int, int, unsigned, unsigned);
    void (*NvCVImage_Dealloc)(struct nvcv_image *);
    void (*NvCVImage_Destroy)(struct nvcv_image *);
    int (*NvCVImage_TransferFromYUV)(const void *, int, int, const void *,
                                     const void *, int, int, int, int, unsigned,
                                     unsigned, struct nvcv_image *,
                                     const void *, float, CUstream,
                                     struct nvcv_image *);
    int (*NvCVImage_TransferToYUV)(const struct nvcv_image *, const void *,
                                   const void *, int, int, const void *,
                                   const void *, int, int, int, int, unsigned,
                                   unsigned, float, CUstream,
                                   struct nvcv_image *);
};

struct nvvfx_opts {
    int scale, quality;
    float strength;
    bool benchmark, hdr;
};

struct nvvfx_priv {
    struct nvvfx_opts *opts;
    struct nvvfx_api api;
    CudaFunctions *cu;
    AVBufferRef *pool;
    struct nvvfx_effect *fx;
    struct nvcv_image *input, *output;
    bool disabled, warned, bypass;
    struct vk_vsr *vk;
};

#define VFX(call) do {                                                    \
        int status = p->api.call;                                         \
        if (status) {                                                     \
            const char *err = p->api.NvCV_GetErrorStringFromCode(status); \
            MP_ERR(f, "%s failed (%d): %s\n", #call, status,              \
                   err ? err : "unknown");                                \
            return false;                                                 \
        }                                                                 \
    } while (0)

#define CUDA(call) mp_nvvfx_check_cuda(f, p->cu->call, #call)

bool mp_nvvfx_check_cuda(struct mp_filter *f, CUresult status,
                         const char *call);
const char *mp_nvvfx_check_input(const struct mp_image *img,
                                const struct nvvfx_opts *opts);
void mp_nvvfx_output_params(struct mp_image_params *params,
                            struct pl_bit_encoding bits, int scale);
bool mp_nvvfx_create_effect(struct mp_filter *f, CUstream stream);
void mp_nvvfx_vk_destroy(struct mp_filter *f);
struct mp_image *mp_nvvfx_vk_process(struct mp_filter *f, struct mp_image *src);
