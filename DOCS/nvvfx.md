# Testing NVIDIA Video Super Resolution on Linux

The experimental filter selects a path from the decoded frame type. Both
paths require NVIDIA Video Effects SDK 1.3.x and run inference in CUDA.

* With `--hwdec=vulkan`, a Vulkan compute shader converts NV12 to full-range
  RGB using libplacebo's color decoding. CUDA imports device-local, linear
  Vulkan images and timeline semaphores via opaque file descriptors. VSR
  reads and writes those allocations directly. mpv samples the RGB output
  in Vulkan, skipping the second YUV conversion and CUDA mapper copy.
  The SDK can still make internal copies. This requires an NVIDIA device
  that supports Vulkan video decode and exporting those images and semaphores.
* With `--hwdec=nvdec`, the SDK handles both color conversions. The output
  stays in CUDA NV12 and uses mpv's usual renderer interop. This path waits
  for CUDA to finish each frame.

Both paths bypass unsupported video, including HDR and software decoding.
On allocation or SDK failure the filter logs an error and passes video
through. Check available VRAM before using 4K output. Each retained 4K RGB
frame needs about 32 MiB in addition to the model and renderer allocations.

## Build and run

Install the normal mpv build dependencies, including ffnvcodec headers,
Vulkan support, and a compatible NVIDIA driver. From the repository root run

```sh
meson setup build-vsr -Dbuildtype=release -Dnvvfx=enabled -Dcuda-interop=enabled -Dvulkan=enabled
meson compile -C build-vsr mpv
```

Use NVIDIA's [Linux VFX installation guide](https://docs.nvidia.com/maxine/vfx/latest/LinuxVFXSDK/InstalltheVFXSDK.html)
to install the core and the `nvvfxvideosuperres` feature. Make the libraries
available to the dynamic loader, including `libVideoFX.so` and its dependencies.
The runtime is proprietary and is distributed separately by NVIDIA.

For an isolated test on x86-64 Linux, the native libraries from NVIDIA's
`nvidia-vfx` 0.2.1.0 wheel also work. With Python 3.12 or newer and uv,
run these commands in a shell dedicated to testing, subject to NVIDIA's
license terms.

```sh
uv pip install --target build-vsr/runtime --no-deps --index-url https://pypi.nvidia.com nvidia-vfx==0.2.1.0
export LD_LIBRARY_PATH="$PWD/build-vsr/runtime/nvvfx/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Run the test player with Ctrl+V bound to toggle the filter.

```sh
build-vsr/mpv --vo=gpu-next --gpu-api=vulkan --hwdec=vulkan \
    --vf-pre=@vsr:nvvfx=scale=2:quality=ultra \
    --input-commands-append='keybind Ctrl+v "vf toggle @vsr"' video.mp4
```

For a 1080p source expect a line containing `NVIDIA VSR Vulkan 1920x1080 -> 3840x2160`
and output marked `3840x2160 vulkan[rgb0]`. The first frame loads the model.
Changing the filter can repeat this delay. See the [video filter manual](man/vf.rst)
for supported input formats and other options.

## Measuring performance

Run `python3 TOOLS/test-nvvfx.py build-vsr/mpv` in a graphical session with
FFmpeg and libx264 available. Use `--small` for 360p input. The test opens
short playback windows, checks both hardware paths, and verifies software
bypass. The default source is a two-second 1080p24 test pattern.

Use `--msg-level=nvvfx=trace` to inspect timings. On Vulkan the normal
`VSR submit` measurement ends after enqueuing work. It excludes subsequent GPU
execution. To compare completed filter work, use
`--vf=nvvfx=quality=ultra:benchmark=yes` for both decoders. This adds a CUDA
stream wait on Vulkan and reports `VSR time`. The first frame includes setup.
Neither measurement includes the entire presentation pipeline.
