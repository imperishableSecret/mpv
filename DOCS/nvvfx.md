# Testing NVIDIA Video Super Resolution on Linux

This experimental filter takes CUDA NV12 frames from NVDEC and returns
CUDA NV12 frames for mpv's existing graphics interop. It uses NVIDIA's
Video Effects SDK 1.3.x. The SDK performs both color conversions and the
model inference on the GPU. The filter synchronizes the CUDA stream once
per frame before releasing the decoder surface.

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
build-vsr/mpv --vo=gpu-next --gpu-api=vulkan --hwdec=nvdec \
    --vf-pre=@vsr:nvvfx=scale=2:quality=ultra \
    --input-commands-append='keybind Ctrl+v "vf toggle @vsr"' video.mp4
```

For a 1080p source expect a line containing `NVIDIA VSR 1920x1080 -> 3840x2160`
and output marked `3840x2160 cuda[nv12]`. The first frame loads the model.
Changing the filter can repeat this delay. See the [video filter manual](man/vf.rst)
for supported input formats and other options.

## GPU smoke test

Run `python3 TOOLS/test-nvvfx.py build-vsr/mpv` in a graphical session with
FFmpeg and libx264 available. This opens two short playback windows with a
generated test pattern. It checks 2× scaling and software bypass and reports
filter timings. It does not measure display latency or visual quality.
