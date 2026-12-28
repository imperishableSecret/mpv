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

#include "config.h"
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
    int (*NvCVImage_Init)(struct image *, unsigned, unsigned, int, void *,
                          int, int, unsigned, unsigned);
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
    bool benchmark;
};

struct priv {
    struct opts *opts;
    struct api api;
    CudaFunctions *cu;
    AVBufferRef *pool;
    struct effect *fx;
    struct image *input, *output;
    bool disabled, warned;
    struct vk_vsr *vk;
};

#define VFX(call) do {                                                    \
        int status = p->api.call;                                         \
        if (status) {                                                     \
            MP_ERR(f, "%s failed (%d): %s\n", #call, status,              \
                   p->api.NvCV_GetErrorStringFromCode(status));           \
            return false;                                                 \
        }                                                                 \
    } while (0)

bool nvvfx_cuda_ok(struct mp_filter *f, CUresult status);
bool nvvfx_create_effect(struct mp_filter *f, CUstream stream);
void nvvfx_vk_destroy(struct mp_filter *f);
struct mp_image *nvvfx_vk_process(struct mp_filter *f, struct mp_image *src);
