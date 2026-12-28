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

#include <limits.h>
#include <unistd.h>

#include <libavutil/hwcontext_vulkan.h>
#include <libplacebo/dispatch.h>
#include <libplacebo/shaders/colorspace.h>
#include <libplacebo/shaders/custom.h>
#include <libplacebo/vulkan.h>
#include <libplacebo/utils/libav.h>

#include "video/hwdec.h"
#include "vf_nvvfx.h"

struct sync_point {
    VkSemaphore vk;
    CUexternalSemaphore cu;
};

// VFX expects pitched linear memory. Keep just two such allocations and
// let FFmpeg manage the lifetime and tiling of frames held by the VO.
struct surface {
    VkImage image;
    VkDeviceMemory mem;
    struct sync_point to_cuda, to_vk;
    pl_tex tex;
    CUexternalMemory memory;
    CUdeviceptr ptr;
    struct nvcv_image *desc;
};

struct vk_vsr {
    pl_vulkan vk;
    pl_dispatch dp;
    CUcontext ctx;
    CUstream stream;
    int w, h;
    bool ten_bit;
    AVBufferRef *frames;
    struct surface input, output;
};

#define VK_OK(call) do {                                            \
        VkResult r = (call);                                        \
        if (r != VK_SUCCESS) {                                      \
            MP_ERR(f, "Vulkan error %d: %s\n", r, #call);           \
            return false;                                           \
        }                                                           \
    } while (0)

static bool init_device(struct mp_filter *f, struct mp_image *src)
{
    struct nvvfx_priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    AVHWFramesContext *fc = (void *)src->hwctx->data;
    struct mp_stream_info *info = mp_filter_find_stream_info(f);
    if (!info || !info->hwdec_devs)
        return false;

    // Only mpv's Vulkan hwdec driver puts pl_vulkan in user_opaque.
    struct mp_hwdec_ctx *hw = hwdec_devices_get_by_imgfmt_and_type(
        info->hwdec_devs, IMGFMT_VULKAN, AV_HWDEVICE_TYPE_VULKAN);
    if (!hw || !hw->driver_name || strcmp(hw->driver_name, "vulkan") ||
        !hw->av_device_ref ||
        hw->av_device_ref->data != fc->device_ref->data)
        return false;
    v->vk = fc->device_ctx->user_opaque;
    if (!v->vk || !v->vk->gpu->limits.thread_safe ||
        !(v->vk->gpu->export_caps.tex & PL_HANDLE_FD) ||
        !(v->vk->gpu->export_caps.sync & PL_HANDLE_FD) ||
        !p->cu->cuDeviceGetUuid ||
        !p->cu->cuImportExternalMemory ||
        !p->cu->cuExternalMemoryGetMappedBuffer ||
        !p->cu->cuDestroyExternalMemory || !p->cu->cuImportExternalSemaphore ||
        !p->cu->cuDestroyExternalSemaphore ||
        !p->cu->cuWaitExternalSemaphoresAsync ||
        !p->cu->cuSignalExternalSemaphoresAsync)
        return false;

    int count;
    if (!CUDA(cuInit(0)) || !CUDA(cuDeviceGetCount(&count)))
        return false;
    for (int i = 0; i < count; i++) {
        CUdevice dev;
        CUuuid id;
        if (!CUDA(cuDeviceGet(&dev, i)) || !CUDA(cuDeviceGetUuid(&id, dev)))
            return false;
        if (!memcmp(id.bytes, v->vk->gpu->uuid, sizeof(id.bytes))) {
            CUcontext tmp;
            if (!CUDA(cuCtxCreate(&v->ctx, 0, dev)) ||
                !CUDA(cuCtxPopCurrent(&tmp)))
                return false;
            break;
        }
    }
    if (!v->ctx) {
        MP_ERR(f, "Vulkan device has no matching CUDA UUID.\n");
        return false;
    }

    v->ten_bit = src->params.hw_subfmt == IMGFMT_P010;
    v->w = src->w;
    v->h = src->h;
    v->dp = pl_dispatch_create(v->vk->gpu->log, v->vk->gpu);
    return v->dp && mp_update_av_hw_frames_pool(&v->frames, fc->device_ref,
        IMGFMT_VULKAN, v->ten_bit ? IMGFMT_X2BGR10 : IMGFMT_RGB0,
        v->w * p->opts->scale, v->h * p->opts->scale, false);
}

static bool make_sync(struct mp_filter *f, struct sync_point *point)
{
    struct nvvfx_priv *p = f->priv;
    pl_vulkan vk = p->vk->vk;
    union pl_handle handle;
    point->vk = pl_vulkan_sem_create(vk->gpu, pl_vulkan_sem_params(
        .type = VK_SEMAPHORE_TYPE_BINARY, .export_handle = PL_HANDLE_FD,
        .out_handle = &handle));
    if (!point->vk)
        return false;
    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC sem = {
        .type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD,
        .handle.fd = handle.fd,
    };
    if (!CUDA(cuImportExternalSemaphore(&point->cu, &sem))) {
        close(handle.fd);
        return false;
    }

    return true;
}

static bool make_surface(struct mp_filter *f, struct surface *s, int w, int h)
{
    struct nvvfx_priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    pl_vulkan vk = v->vk;
    VkDevice d = vk->device;
    uint32_t families[] = {vk->queue_graphics.index, vk->queue_compute.index,
                           vk->queue_transfer.index};
    int nq = 1;
    for (int i = 1; i < 3; i++) {
        if (families[i] != families[0] && families[i] != families[nq - 1])
            families[nq++] = families[i];
    }

    const VkExternalMemoryHandleTypeFlagBits type =
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkExternalMemoryImageCreateInfo external = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .handleTypes = type,
    };
    VkImageCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = &external,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = v->ten_bit ? VK_FORMAT_A2B10G10R10_UNORM_PACK32
                             : VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_LINEAR,
        .usage = s == &v->input ? VK_IMAGE_USAGE_STORAGE_BIT
                                : VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = nq > 1 ? VK_SHARING_MODE_CONCURRENT
                              : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = nq, .pQueueFamilyIndices = families,
    };
    VkPhysicalDeviceExternalImageFormatInfo ext_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
        .handleType = type,
    };
    VkPhysicalDeviceImageFormatInfo2 info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        .pNext = &ext_info, .format = ci.format, .type = ci.imageType,
        .tiling = ci.tiling, .usage = ci.usage,
    };
    VkExternalImageFormatProperties ext_props = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
    };
    VkImageFormatProperties2 format = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
        .pNext = &ext_props,
    };
    VK_OK(vkGetPhysicalDeviceImageFormatProperties2(vk->phys_device, &info,
                                                   &format));
    if (!(ext_props.externalMemoryProperties.externalMemoryFeatures &
          VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT))
        return false;
    VK_OK(vkCreateImage(d, &ci, NULL, &s->image));

    VkMemoryRequirements req;
    VkPhysicalDeviceMemoryProperties props;
    vkGetImageMemoryRequirements(d, s->image, &req);
    vkGetPhysicalDeviceMemoryProperties(vk->phys_device, &props);
    unsigned idx;
    for (idx = 0; idx < props.memoryTypeCount; idx++) {
        if ((req.memoryTypeBits & (1u << idx)) &&
            (props.memoryTypes[idx].propertyFlags &
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            break;
    }
    if (idx == props.memoryTypeCount)
        return false;
    VkMemoryDedicatedAllocateInfo dedicated = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .image = s->image,
    };
    VkExportMemoryAllocateInfo export = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .pNext = &dedicated, .handleTypes = type,
    };
    VkMemoryAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &export, .allocationSize = req.size, .memoryTypeIndex = idx,
    };
    VK_OK(vkAllocateMemory(d, &alloc, NULL, &s->mem));
    VK_OK(vkBindImageMemory(d, s->image, s->mem, 0));

    VkImageSubresource sub = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT};
    VkSubresourceLayout layout;
    vkGetImageSubresourceLayout(d, s->image, &sub, &layout);
    MP_VERBOSE(f, "Shared %dx%d pitch %"PRIu64" memory type %u flags %#x\n",
               w, h, layout.rowPitch, idx,
               props.memoryTypes[idx].propertyFlags);
    if (layout.rowPitch > INT_MAX || layout.rowPitch < w * 4 ||
        layout.offset > req.size ||
        layout.rowPitch > (req.size - layout.offset) / h)
        return false;
    PFN_vkGetMemoryFdKHR get_fd =
        (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(d, "vkGetMemoryFdKHR");
    if (!get_fd)
        return false;
    VkMemoryGetFdInfoKHR fdinfo = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = s->mem, .handleType = type,
    };
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC mem = {
        .type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
        .size = req.size,
        .flags = 1, // CUDA_EXTERNAL_MEMORY_DEDICATED (absent in ffnvcodec)
    };
    VK_OK(get_fd(d, &fdinfo, &mem.handle.fd));
    if (!CUDA(cuImportExternalMemory(&s->memory, &mem))) {
        close(mem.handle.fd);
        return false;
    }
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC buf = {.size = req.size};
    if (!CUDA(cuExternalMemoryGetMappedBuffer(&s->ptr, s->memory, &buf)))
        return false;
    // Let the SDK allocate its opaque descriptor. Dealloc only frees the
    // initial pixel storage. Init attaches our borrowed device buffer.
    VFX(NvCVImage_Create(1, 1, NVCV_RGBA, NVCV_U8, 0, NVCV_CPU, 1, &s->desc));
    p->api.NvCVImage_Dealloc(s->desc);
    VFX(NvCVImage_Init(s->desc, w, h, layout.rowPitch,
                       (void *)(s->ptr + layout.offset),
                       v->ten_bit ? NVCV_RGB10A2 : NVCV_RGBA,
                       v->ten_bit ? NVCV_P32 : NVCV_U8, 0, NVCV_CUDA));

    if (!make_sync(f, &s->to_cuda) || !make_sync(f, &s->to_vk))
        return false;

    s->tex = pl_vulkan_wrap(vk->gpu, pl_vulkan_wrap_params(
        .image = s->image, .width = w, .height = h,
        .format = ci.format, .usage = ci.usage));
    if (!s->tex || (s == &v->input ? !s->tex->params.storable
                                   : !s->tex->params.blit_src))
        return false;
    pl_vulkan_release_ex(vk->gpu, pl_vulkan_release_params(
        .tex = s->tex,
        .layout = VK_IMAGE_LAYOUT_UNDEFINED,
        .qf = VK_QUEUE_FAMILY_IGNORED));
    return true;
}

static bool hold_for_cuda(struct vk_vsr *v, struct surface *s)
{
    return pl_vulkan_hold_ex(v->vk->gpu, pl_vulkan_hold_params(
        .tex = s->tex, .layout = VK_IMAGE_LAYOUT_GENERAL,
        .qf = VK_QUEUE_FAMILY_EXTERNAL, .semaphore = {.sem = s->to_cuda.vk}));
}

static void release_to_vk(struct vk_vsr *v, struct surface *s)
{
    pl_vulkan_release_ex(v->vk->gpu, pl_vulkan_release_params(
        .tex = s->tex, .layout = VK_IMAGE_LAYOUT_GENERAL,
        .qf = VK_QUEUE_FAMILY_EXTERNAL, .semaphore = {.sem = s->to_vk.vk}));
}

static bool convert(struct mp_filter *f, struct mp_image *src)
{
    struct nvvfx_priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    pl_gpu gpu = v->vk->gpu;
    AVFrame *av = mp_image_to_av_frame(src);
    if (!av)
        return false;
    struct pl_frame frame = {0};
    bool ok = pl_map_avframe_ex(gpu, &frame, pl_avframe_params(.frame = av));
    av_frame_free(&av);
    if (!ok)
        return false;
    if (frame.num_planes != 2 || !frame.acquire || !frame.release ||
        !frame.planes[0].texture || !frame.planes[1].texture ||
        !(frame.planes[1].texture->params.format->caps & PL_FMT_CAP_LINEAR) ||
        !frame.acquire(gpu, &frame))
    {
        pl_unmap_avframe(gpu, &frame);
        return false;
    }

    pl_dispatch_reset_frame(v->dp);
    pl_shader sh = pl_dispatch_begin(v->dp);
    // The visible area may be smaller than the decoder allocation. Sample
    // chroma at its signalled position and clamp against the visible edges.
    float offset[2];
    pl_chroma_location_offset(src->params.chroma_location,
                              &offset[0], &offset[1]);
    float limit[2] = {src->w - 1, src->h - 1};
    struct pl_custom_shader sample = {
        .description = "VSR YUV to RGB",
        .output = PL_SHADER_SIG_COLOR,
        .compute = true, .compute_group_size = {16, 16},
        .output_w = src->w, .output_h = src->h,
        .body =
            "ivec2 pos = ivec2(gl_GlobalInvocationID.xy);\n"
            "if (any(greaterThan(vec2(pos), uv_max))) return;\n"
            "vec2 uv = min(vec2(pos) + 0.5 - chroma_pos, uv_max);\n"
            "uv /= 2.0 * vec2(textureSize(chroma_tex, 0));\n"
            "color = vec4(texelFetch(luma_tex, pos, 0).r, "
            "textureLod(chroma_tex, uv, 0.0).rg, 1.0);\n",
        .descriptors = (struct pl_shader_desc[]){
            {.desc = {.name = "luma_tex", .type = PL_DESC_SAMPLED_TEX},
             .binding = {.object = frame.planes[0].texture}},
            {.desc = {.name = "chroma_tex", .type = PL_DESC_SAMPLED_TEX},
             .binding = {.object = frame.planes[1].texture,
                         .sample_mode = PL_TEX_SAMPLE_LINEAR}},
        },
        .num_descriptors = 2,
        .variables = (struct pl_shader_var[]){
            {.var = pl_var_vec2("chroma_pos"), .data = offset},
            {.var = pl_var_vec2("uv_max"), .data = limit},
        },
        .num_variables = 2,
    };
    ok = pl_shader_custom(sh, &sample);
    if (ok) {
        // Use the bit alignment of the actual sampled Vulkan plane views.
        struct pl_color_repr repr = src->params.repr;
        repr.bits = frame.repr.bits;
        pl_shader_decode_color_ex(sh, pl_color_decode_args(.repr = &repr));
        ok = pl_shader_custom(sh, &(struct pl_custom_shader){
            .input = PL_SHADER_SIG_COLOR,
            .body = "imageStore(rgb_out, ivec2(gl_GlobalInvocationID.xy), "
                    "color);",
            .descriptors = &(struct pl_shader_desc){
                .desc = {.name = "rgb_out", .type = PL_DESC_STORAGE_IMG,
                         .access = PL_DESC_ACCESS_WRITEONLY},
                .binding.object = v->input.tex,
            },
            .num_descriptors = 1,
        });
    }
    if (ok) {
        ok = pl_dispatch_compute(v->dp, pl_dispatch_compute_params(
            .shader = &sh, .width = src->w, .height = src->h));
    } else {
        pl_dispatch_abort(v->dp, &sh);
    }
    frame.release(gpu, &frame);
    pl_unmap_avframe(gpu, &frame);
    return ok;
}

static bool init_effect(struct mp_filter *f)
{
    struct nvvfx_priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    AVHWFramesContext *fc = (void *)v->frames->data;
    if (!CUDA(cuStreamCreate(&v->stream, CU_STREAM_NON_BLOCKING)) ||
        !make_surface(f, &v->input, v->w, v->h) ||
        !make_surface(f, &v->output, fc->width, fc->height) ||
        !mp_nvvfx_create_effect(f, v->stream))
        return false;

    if (v->ten_bit) {
        VFX(NvVFX_SetU32(p->fx, "ImageEncodingMode",
                         NVVFX_IMAGE_ENCODING_RGB10A2));
    }
    VFX(NvVFX_SetImage(p->fx, "SrcImage0", v->input.desc));
    VFX(NvVFX_SetImage(p->fx, "DstImage0", v->output.desc));
    VFX(NvVFX_Load(p->fx));
    MP_VERBOSE(f, "NVIDIA VSR Vulkan %dx%d -> %dx%d, quality %d, "
               "strength %.2f\n", v->w, v->h, fc->width, fc->height,
               p->opts->quality, p->opts->strength);
    return true;
}

// Each binary semaphore has a single producer. A wait on the return
// semaphore precedes the next signal, including on asynchronous queues.
static bool submit(struct mp_filter *f, struct mp_image *src)
{
    struct nvvfx_priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    if (!convert(f, src) || !hold_for_cuda(v, &v->input) ||
        !hold_for_cuda(v, &v->output))
        return false;
    pl_gpu_flush(v->vk->gpu);

    CUexternalSemaphore in[] = {v->input.to_cuda.cu, v->output.to_cuda.cu};
    CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS waits[2] = {0};
    if (!CUDA(cuWaitExternalSemaphoresAsync(in, waits, 2, v->stream)))
        return false;
    VFX(NvVFX_Run(p->fx, 1));
    CUexternalSemaphore out[] = {v->input.to_vk.cu, v->output.to_vk.cu};
    CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS signals[2] = {0};
    if (!CUDA(cuSignalExternalSemaphoresAsync(out, signals, 2, v->stream)))
        return false;
    release_to_vk(v, &v->input);
    release_to_vk(v, &v->output);
    return true;
}

static struct mp_image *process_frame(struct mp_filter *f, struct mp_image *src)
{
    struct nvvfx_priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    pl_gpu gpu = v->vk->gpu;
    if (!p->fx && !init_effect(f))
        return NULL;

    AVFrame *av = av_frame_alloc();
    struct mp_image *dst = NULL;
    struct pl_frame out = {0};
    if (!av || av_hwframe_get_buffer(v->frames, av, 0) < 0 ||
        !submit(f, src) ||
        !pl_map_avframe_ex(gpu, &out, pl_avframe_params(.frame = av)))
        goto done;

    if (out.num_planes == 1 && out.planes[0].texture &&
        out.planes[0].texture->params.blit_dst &&
        out.acquire && out.release && out.acquire(gpu, &out))
    {
        pl_tex_blit(gpu, pl_tex_blit_params(
            .src = v->output.tex, .dst = out.planes[0].texture));
        if (p->opts->benchmark) {
            pl_gpu_flush(gpu);
            while (pl_tex_poll(gpu, out.planes[0].texture, UINT64_MAX))
                ;
        }
        out.release(gpu, &out);
        if (!pl_gpu_is_failed(gpu))
            dst = mp_image_from_av_frame(av);
    }
    pl_unmap_avframe(gpu, &out);

done:
    av_frame_free(&av);
    return dst;
}

struct mp_image *mp_nvvfx_vk_process(struct mp_filter *f, struct mp_image *src)
{
    struct nvvfx_priv *p = f->priv;
    AVHWFramesContext *in = (void *)src->hwctx->data;
    if (p->vk) {
        AVHWFramesContext *fc = (void *)p->vk->frames->data;
        if (p->vk->w != src->w || p->vk->h != src->h ||
            p->vk->ten_bit != (src->params.hw_subfmt == IMGFMT_P010) ||
            fc->device_ctx != in->device_ctx)
        {
            mp_nvvfx_vk_destroy(f);
        }
    }
    if (!p->vk) {
        p->vk = talloc_zero(p, struct vk_vsr);
        if (!init_device(f, src)) {
            MP_ERR(f, "Could not initialize Vulkan/CUDA interop.\n");
            return NULL;
        }
    }

    if (!CUDA(cuCtxPushCurrent(p->vk->ctx)))
        return NULL;
    struct mp_image *dst = process_frame(f, src);
    CUcontext prev;
    if (!CUDA(cuCtxPopCurrent(&prev)))
        mp_image_unrefp(&dst);
    return dst;
}

static void unmap_surface(struct mp_filter *f, struct surface *s)
{
    struct nvvfx_priv *p = f->priv;
    if (s->desc)
        p->api.NvCVImage_Destroy(s->desc);
    if (s->to_cuda.cu)
        CUDA(cuDestroyExternalSemaphore(s->to_cuda.cu));
    if (s->to_vk.cu)
        CUDA(cuDestroyExternalSemaphore(s->to_vk.cu));
    if (s->ptr)
        CUDA(cuMemFree(s->ptr));
    if (s->memory)
        CUDA(cuDestroyExternalMemory(s->memory));
}

static void destroy_surface(pl_vulkan vk, struct surface *s)
{
    if (s->to_cuda.vk)
        pl_vulkan_sem_destroy(vk->gpu, &s->to_cuda.vk);
    if (s->to_vk.vk)
        pl_vulkan_sem_destroy(vk->gpu, &s->to_vk.vk);
    vkDestroyImage(vk->device, s->image, NULL);
    vkFreeMemory(vk->device, s->mem, NULL);
}

void mp_nvvfx_vk_destroy(struct mp_filter *f)
{
    struct nvvfx_priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    if (v->ctx) {
        pl_gpu gpu = v->vk->gpu;
        // libplacebo may retain both semaphore and texture references until
        // pending operations finish. This wait is only needed on teardown.
        pl_tex_destroy(gpu, &v->input.tex);
        pl_tex_destroy(gpu, &v->output.tex);
        pl_gpu_finish(gpu);
        if (CUDA(cuCtxPushCurrent(v->ctx))) {
            CUcontext prev;
            if (v->stream)
                CUDA(cuStreamSynchronize(v->stream));
            if (p->fx)
                p->api.NvVFX_DestroyEffect(p->fx);
            unmap_surface(f, &v->input);
            unmap_surface(f, &v->output);
            if (v->stream)
                CUDA(cuStreamDestroy(v->stream));
            CUDA(cuCtxPopCurrent(&prev));
        }
        CUDA(cuCtxDestroy(v->ctx));
        destroy_surface(v->vk, &v->input);
        destroy_surface(v->vk, &v->output);
    }
    p->fx = NULL;
    if (v->dp)
        pl_dispatch_destroy(&v->dp);
    av_buffer_unref(&v->frames);
    talloc_free(v);
    p->vk = NULL;
}
