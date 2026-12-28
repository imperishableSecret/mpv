# Testing NVIDIA Video Super Resolution on Linux

The experimental filter selects a path from the decoded frame type. Both
paths require NVIDIA Video Effects SDK 1.3.x and run inference in CUDA.

* With `--hwdec=vulkan`, a compute shader converts NV12 or P010 to full-range
  RGB. Two device-local linear images serve as the VFX input and output.
  CUDA imports their memory and separate binary semaphores for each direction
  through opaque file descriptors. Vulkan copies the result into a tiled
  FFmpeg frame so the renderer can hold previous frames while VSR reuses its
  output. No frame data travels through CPU memory.
* With `--hwdec=nvdec`, the SDK handles both color conversions. The output
  stays in CUDA NV12 and uses mpv's usual renderer interop. This path waits
  for CUDA to finish each frame.

Both paths bypass software decoding. The NVDEC path only handles 8-bit SDR.
On allocation or SDK failure the filter logs an error and passes video
through. Each retained 4K RGB frame needs about 32 MiB in addition to the
model and renderer allocations.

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
    --vf-pre=@vsr:nvvfx=scale=2:quality=ultra --msg-level=nvvfx=v \
    --input-commands-append='keybind Ctrl+v "vf-command vsr bypass toggle"' video.mp4
```

For a 1080p source expect a line containing `NVIDIA VSR Vulkan 1920x1080 -> 3840x2160`
and output marked `3840x2160 vulkan[rgb0]`. The first frame loads the model.
The bypass command retains the model in memory. Removing the filter with
`vf toggle @vsr` frees the effect and requires reloading it on reactivation.
See the [video filter manual](man/vf.rst) for input formats and options.

## Native resolution and 10-bit input

On Vulkan, P010 input uses packed RGB10A2 for both VSR surfaces. Look for
`vulkan[x2bgr10]` at the video output. The filter keeps the original
primaries and transfer function. Set `hdr=yes` to try processing PQ or HLG
directly. This is experimental. Check highlights and smooth gradients since
the model can introduce color shifts. Frames with Dolby Vision or
dynamic HDR metadata are passed through.

For a compressed 4K source, start with
`--vf=nvvfx=scale=1:quality=medium:strength=0.5:hdr=yes`. Scale 1 preserves
the dimensions. Whether processing helps depends on the source. Compare
against the original before using it for grainy movies or clean masters.

## Measuring performance

Run `python3 TOOLS/test-nvvfx.py build-vsr/mpv` in a graphical session with
FFmpeg and libx264 available. Use `--small` for 360p input. The test opens
short playback windows and checks both hardware paths, software bypass,
runtime switching and seeking. The default source is a two-second 1080p24
test pattern. Add `--hdr` with FFmpeg built with libx265 to check Main10
PQ and HLG metadata and opt-in behavior. This does not test display output.

Use `--msg-level=nvvfx=trace` to inspect timings. On Vulkan the normal
`VSR submit` measurement ends after enqueuing work. It excludes subsequent GPU
execution. To compare completed filter work, use
`--vf=nvvfx=quality=ultra:benchmark=yes` for both decoders. This waits for the
output texture on Vulkan and reports `VSR time`. The first frame includes
setup. Neither measurement includes the entire presentation pipeline.

## Known limitation

With the Linux VFX SDK 1.3.1 runtime from the wheel above, LeakSanitizer
reported about 350 KiB of host allocations per model load on the test
system. A standalone SDK program reproduced this after destroying the
effect. Increasing the number of frames on one loaded effect from 1 to 300
did not increase the reported amount. Repeated filter recreation or playlist
changes may accumulate memory. Prefer the bypass command for comparisons.
