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

#include <unistd.h>
#include <libavutil/hwcontext_vulkan.h>
#include <libplacebo/vulkan.h>
#include <libplacebo/dispatch.h>
#include <libplacebo/shaders/custom.h>
#include <libplacebo/shaders/colorspace.h>
#include <libplacebo/utils/libav.h>

#include "vf_nvvfx.h"
#include "video/hwdec.h"

// NvCVImage 1.3 descriptor storage. Init wraps the external CUDA pointer;
// neither the SDK nor FFmpeg owns the other API's allocation.
struct image {
    unsigned width, height;
    int pitch, format, type;
    uint8_t pixel_bytes, component_bytes, components, planar, gpu, colorspace;
    uint8_t reserved[6];
    void *pixels, *allocation;
    void (*deallocate)(void *);
    uint64_t size;
};

struct surface {
    AVBufferRef *ref;
    pl_tex tex;
    CUexternalMemory memory;
    CUdeviceptr ptr;
    CUexternalSemaphore sem;
    struct image image;
};

struct vk_vsr {
    pl_vulkan vk;
    pl_dispatch dp;
    CUcontext ctx;
    CUstream stream;
    int w, h;
    AVBufferRef *frames;
    struct surface input;
    struct surface outputs[16];
    int num_outputs;
};

#define CUDA(call) nvvfx_cuda_ok(f, p->cu->call)
#define VK_OK(call) do {                                            \
        VkResult r = (call);                                        \
        if (r != VK_SUCCESS) {                                      \
            MP_ERR(f, "Vulkan error %d: %s\n", r, #call);           \
            return false;                                           \
        }                                                           \
    } while (0)

static bool init_device(struct mp_filter *f, struct mp_image *src)
{
    struct priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    AVHWFramesContext *fc = (void *)src->hwctx->data;
    struct mp_stream_info *info = mp_filter_find_stream_info(f);
    if (!info || !info->hwdec_devs)
        return false;

    // Only mpv's Vulkan hwdec driver puts pl_vulkan in user_opaque.
    struct mp_hwdec_ctx *hw = hwdec_devices_get_by_imgfmt_and_type(
        info->hwdec_devs, IMGFMT_VULKAN, AV_HWDEVICE_TYPE_VULKAN);
    if (!hw || !hw->av_device_ref ||
        hw->av_device_ref->data != fc->device_ref->data)
        return false;
    v->vk = fc->device_ctx->user_opaque;
    if (!v->vk || !(v->vk->gpu->export_caps.tex & PL_HANDLE_FD) ||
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

    v->w = src->w;
    v->h = src->h;
    v->dp = pl_dispatch_create(v->vk->gpu->log, v->vk->gpu);
    v->frames = av_hwframe_ctx_alloc(fc->device_ref);
    if (!v->frames || !v->dp)
        return false;
    AVHWFramesContext *out = (void *)v->frames->data;
    out->format = AV_PIX_FMT_VULKAN;
    out->sw_format = AV_PIX_FMT_RGB0;
    out->width = v->w * p->opts->scale;
    out->height = v->h * p->opts->scale;
    AVVulkanFramesContext *vkfc = out->hwctx;
    vkfc->tiling = VK_IMAGE_TILING_LINEAR;
    vkfc->usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    vkfc->flags = AV_VK_FRAME_FLAG_NONE;
    return av_hwframe_ctx_init(v->frames) >= 0;
}

// The VO may keep a frame after the filter is removed. Its AVBuffer owns
// the Vulkan side independently of the shorter-lived CUDA import.
static void free_surface(void *opaque, uint8_t *data)
{
    AVBufferRef *dev = opaque;
    AVHWDeviceContext *device = (void *)dev->data;
    AVVulkanDeviceContext *vk = device->hwctx;
    AVVkFrame *a = (void *)data;
    if (a->sem[0] && a->sem_value[0]) {
        VkSemaphoreWaitInfo wait = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1, .pSemaphores = a->sem, .pValues = a->sem_value,
        };
        vkWaitSemaphores(vk->act_dev, &wait, UINT64_MAX);
    }
    vkDestroySemaphore(vk->act_dev, a->sem[0], NULL);
    vkDestroyImage(vk->act_dev, a->img[0], NULL);
    vkFreeMemory(vk->act_dev, a->mem[0], NULL);
    av_free(a->internal);
    av_free(a);
    av_buffer_unref(&dev);
}

static bool make_surface(struct mp_filter *f, struct surface *s, int w, int h)
{
    struct priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    pl_vulkan vk = v->vk;
    VkDevice d = vk->device;
    AVHWFramesContext *out = (void *)v->frames->data;
    AVVulkanFramesContext *vkfc = out->hwctx;
    AVBufferRef *dev = av_buffer_ref(out->device_ref);
    if (!dev)
        return false;
    AVVkFrame *a = av_vk_frame_alloc();
    if (!a) {
        av_buffer_unref(&dev);
        return false;
    }
    s->ref = av_buffer_create((uint8_t *)a, sizeof(*a), free_surface, dev, 0);
    if (!s->ref) {
        free_surface(dev, (uint8_t *)a);
        return false;
    }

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
        .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_LINEAR,
        .usage = vkfc->usage,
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
    VK_OK(vkCreateImage(d, &ci, NULL, &a->img[0]));
    a->tiling = ci.tiling;
    a->queue_family[0] = VK_QUEUE_FAMILY_IGNORED;

    VkMemoryRequirements req;
    VkPhysicalDeviceMemoryProperties props;
    vkGetImageMemoryRequirements(d, a->img[0], &req);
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
    a->flags = props.memoryTypes[idx].propertyFlags;
    a->size[0] = req.size;
    VkMemoryDedicatedAllocateInfo dedicated = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .image = a->img[0],
    };
    VkExportMemoryAllocateInfo export = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .pNext = &dedicated, .handleTypes = type,
    };
    VkMemoryAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &export, .allocationSize = req.size, .memoryTypeIndex = idx,
    };
    VK_OK(vkAllocateMemory(d, &alloc, NULL, &a->mem[0]));
    VK_OK(vkBindImageMemory(d, a->img[0], a->mem[0], 0));

    VkImageSubresource sub = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT};
    VkSubresourceLayout layout;
    vkGetImageSubresourceLayout(d, a->img[0], &sub, &layout);
    MP_VERBOSE(f, "Shared %dx%d pitch %"PRIu64" memory type %u flags %#x\n",
               w, h, layout.rowPitch, idx, a->flags);
    if (layout.rowPitch > INT_MAX || layout.rowPitch < w * 4 ||
        layout.offset + layout.rowPitch * h > req.size)
        return false;
    PFN_vkGetMemoryFdKHR get_fd =
        (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(d, "vkGetMemoryFdKHR");
    if (!get_fd)
        return false;
    VkMemoryGetFdInfoKHR fdinfo = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = a->mem[0], .handleType = type,
    };
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC mem = {
        .type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
        .size = req.size, .flags = 1, // CUDA_EXTERNAL_MEMORY_DEDICATED
    };
    VK_OK(get_fd(d, &fdinfo, &mem.handle.fd));
    if (!CUDA(cuImportExternalMemory(&s->memory, &mem))) {
        close(mem.handle.fd);
        return false;
    }
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC buf = {.size = req.size};
    if (!CUDA(cuExternalMemoryGetMappedBuffer(&s->ptr, s->memory, &buf)))
        return false;
    VFX(NvCVImage_Init(&s->image, w, h, layout.rowPitch,
                       (void *)(s->ptr + layout.offset), NVCV_RGBA,
                       NVCV_U8, 0, NVCV_CUDA));

    union pl_handle handle;
    a->sem[0] = pl_vulkan_sem_create(vk->gpu, pl_vulkan_sem_params(
        .type = VK_SEMAPHORE_TYPE_TIMELINE, .export_handle = PL_HANDLE_FD,
        .out_handle = &handle));
    if (!a->sem[0])
        return false;
    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC sem = {
        .type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD,
        .handle.fd = handle.fd,
    };
    if (!CUDA(cuImportExternalSemaphore(&s->sem, &sem))) {
        close(handle.fd);
        return false;
    }

    s->tex = pl_vulkan_wrap(vk->gpu, pl_vulkan_wrap_params(
        .image = a->img[0], .width = w, .height = h,
        .format = ci.format, .usage = ci.usage));
    return !!s->tex;
}

static void release_to_vk(struct vk_vsr *v, struct surface *s)
{
    AVVkFrame *a = (void *)s->ref->data;
    pl_vulkan_release_ex(v->vk->gpu, pl_vulkan_release_params(
        .tex = s->tex, .layout = a->layout[0], .qf = VK_QUEUE_FAMILY_IGNORED,
        .semaphore = {a->sem[0], a->sem_value[0]}));
}

static bool hold_for_cuda(struct vk_vsr *v, struct surface *s)
{
    AVVkFrame *a = (void *)s->ref->data;
    if (!pl_vulkan_hold_ex(v->vk->gpu, pl_vulkan_hold_params(
            .tex = s->tex, .layout = VK_IMAGE_LAYOUT_GENERAL,
            .qf = VK_QUEUE_FAMILY_IGNORED,
            .semaphore = {a->sem[0], a->sem_value[0] + 1})))
        return false;
    a->sem_value[0]++;
    a->layout[0] = VK_IMAGE_LAYOUT_GENERAL;
    a->access[0] = 0;
    return true;
}

static bool convert(struct mp_filter *f, struct mp_image *src)
{
    struct priv *p = f->priv;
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
    if (frame.num_planes != 2 || !frame.acquire || !frame.acquire(gpu, &frame)) {
        pl_unmap_avframe(gpu, &frame);
        return false;
    }

    release_to_vk(v, &v->input);
    pl_dispatch_reset_frame(v->dp);
    pl_shader sh = pl_dispatch_begin(v->dp);
    // The visible area may be smaller than the decoder allocation. Sample
    // chroma at its signalled position and clamp against the visible edges.
    float offset = src->params.chroma_location == PL_CHROMA_LEFT ? 0.5 : 0;
    float limit[2] = {src->w - 1, src->h - 1};
    struct pl_custom_shader sample = {
        .description = "VSR NV12 to RGB",
        .output = PL_SHADER_SIG_COLOR,
        .compute = true, .compute_group_size = {16, 16},
        .output_w = src->w, .output_h = src->h,
        .body =
            "ivec2 pos = ivec2(gl_GlobalInvocationID.xy);\n"
            "if (any(greaterThan(vec2(pos), uv_max))) return;\n"
            "vec2 uv = min(vec2(pos) + vec2(0.5 + shift_x, 0.5), uv_max);\n"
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
            {.var = pl_var_float("shift_x"), .data = &offset},
            {.var = pl_var_vec2("uv_max"), .data = limit},
        },
        .num_variables = 2,
    };
    ok = pl_shader_custom(sh, &sample);
    if (ok) {
        struct pl_color_repr repr = src->params.repr;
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
    return hold_for_cuda(v, &v->input) && ok;
}

static bool submit(struct mp_filter *f, struct mp_image *src, struct surface *s)
{
    struct priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    bool first = !p->fx;
    if (first) {
        if (!nvvfx_create_effect(f, v->stream))
            return false;
        VFX(NvVFX_SetImage(p->fx, "SrcImage0", &v->input.image));
    }
    VFX(NvVFX_SetImage(p->fx, "DstImage0", &s->image));
    if (first) {
        VFX(NvVFX_Load(p->fx));
        MP_INFO(f, "NVIDIA VSR Vulkan %dx%d -> %dx%d, quality %d, "
                   "strength %.2f\n",
                v->w, v->h, s->image.width, s->image.height,
                p->opts->quality, p->opts->strength);
    }

    if (!convert(f, src))
        return false;
    release_to_vk(v, s);
    if (!hold_for_cuda(v, s))
        return false;
    pl_gpu_flush(v->vk->gpu);

    AVVkFrame *in = (void *)v->input.ref->data;
    AVVkFrame *out = (void *)s->ref->data;
    CUexternalSemaphore sems[] = {v->input.sem, s->sem};
    CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS waits[] = {
        {.params.fence.value = in->sem_value[0]},
        {.params.fence.value = out->sem_value[0]},
    };
    if (!CUDA(cuWaitExternalSemaphoresAsync(sems, waits, 2, v->stream)))
        return false;
    VFX(NvVFX_Run(p->fx, 1));
    CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS signals[] = {
        {.params.fence.value = in->sem_value[0] + 1},
        {.params.fence.value = out->sem_value[0] + 1},
    };
    if (!CUDA(cuSignalExternalSemaphoresAsync(sems, signals, 2, v->stream)))
        return false;
    in->sem_value[0]++;
    out->sem_value[0]++;
    return !p->opts->benchmark || CUDA(cuStreamSynchronize(v->stream));
}

static struct mp_image *process_frame(struct mp_filter *f, struct mp_image *src)
{
    struct priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    AVHWFramesContext *fc = (void *)v->frames->data;
    if (!v->stream) {
        if (!CUDA(cuStreamCreate(&v->stream, CU_STREAM_NON_BLOCKING)) ||
            !make_surface(f, &v->input, v->w, v->h))
            return NULL;
    }

    // The renderer retains images for presentation and frame mixing. Only
    // reuse a surface once its last external reference has been dropped.
    int index = 0;
    while (index < v->num_outputs &&
           !av_buffer_is_writable(v->outputs[index].ref))
        index++;
    if (index == MP_ARRAY_SIZE(v->outputs)) {
        MP_ERR(f, "VSR output pool exhausted.\n");
        return NULL;
    }
    struct surface *s = &v->outputs[index];
    if (index == v->num_outputs) {
        v->num_outputs++;
        if (!make_surface(f, s, fc->width, fc->height))
            return NULL;
    }
    if (!submit(f, src, s))
        return NULL;

    AVFrame out = {
        .width = fc->width, .height = fc->height,
        .format = AV_PIX_FMT_VULKAN, .hw_frames_ctx = v->frames,
        .buf = {s->ref}, .data = {s->ref->data},
    };
    return mp_image_from_av_frame(&out);
}

struct mp_image *nvvfx_vk_process(struct mp_filter *f, struct mp_image *src)
{
    struct priv *p = f->priv;
    AVHWFramesContext *in = (void *)src->hwctx->data;
    if (p->vk) {
        AVHWFramesContext *fc = (void *)p->vk->frames->data;
        if (p->vk->w != src->w || p->vk->h != src->h ||
            fc->device_ctx != in->device_ctx)
            nvvfx_vk_destroy(f);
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
    CUDA(cuCtxPopCurrent(&prev));
    return dst;
}

static void unmap_surface(struct mp_filter *f, struct surface *s)
{
    struct priv *p = f->priv;
    if (s->sem)
        CUDA(cuDestroyExternalSemaphore(s->sem));
    if (s->ptr)
        CUDA(cuMemFree(s->ptr));
    if (s->memory)
        CUDA(cuDestroyExternalMemory(s->memory));
    if (s->tex)
        pl_tex_destroy(p->vk->vk->gpu, &s->tex);
    av_buffer_unref(&s->ref);
}

void nvvfx_vk_destroy(struct mp_filter *f)
{
    struct priv *p = f->priv;
    struct vk_vsr *v = p->vk;
    if (v->ctx && CUDA(cuCtxPushCurrent(v->ctx))) {
        CUcontext prev;
        if (v->stream) {
            pl_gpu_flush(v->vk->gpu);
            CUDA(cuStreamSynchronize(v->stream));
        }
        if (p->fx)
            p->api.NvVFX_DestroyEffect(p->fx);
        unmap_surface(f, &v->input);
        for (int i = 0; i < v->num_outputs; i++)
            unmap_surface(f, &v->outputs[i]);
        if (v->stream)
            CUDA(cuStreamDestroy(v->stream));
        CUDA(cuCtxPopCurrent(&prev));
        CUDA(cuCtxDestroy(v->ctx));
    }
    p->fx = NULL;
    if (v->dp)
        pl_dispatch_destroy(&v->dp);
    av_buffer_unref(&v->frames);
    talloc_free(v);
    p->vk = NULL;
}
