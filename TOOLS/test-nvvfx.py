#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Exercise nvvfx on Linux with an RTX GPU, FFmpeg and a graphical session."""

import argparse
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory


def play(binary, clip, decoder, vf, *options):
    cmd = [binary, '--no-config', '--no-audio', '--no-osc', '--no-input-terminal',
           '--geometry=384x216', '--vo=gpu-next', '--gpu-api=vulkan',
           '--term-status-msg=', '--msg-level=nvvfx=trace', '--framedrop=no',
           '--term-playing-msg=output ${video-out-params/primaries} '
           '${video-out-params/gamma} ${video-out-params/max-cll}',
           f'--hwdec={decoder}', f'--vf=@vsr:nvvfx={vf}', *options, str(clip)]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=30)
    log = result.stdout
    if result.returncode or 'Exiting...' not in log or 'Disabling VSR' in log:
        raise RuntimeError(log)
    return log


def check_hdr(binary, tmp, size, transfer, gamma):
    clip = tmp / f'{gamma}.mp4'
    params = f'log-level=error:colorprim=9:transfer={transfer}:colormatrix=9'
    if gamma == 'pq':
        params += ':hdr10=1:max-cll=1000,400'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                    f'testsrc2=size={size}:rate=24:duration=1',
                    '-pix_fmt', 'yuv420p10le', '-c:v', 'libx265', '-preset',
                    'ultrafast', '-x265-params', params, str(clip)], check=True)
    vf = 'scale=1:quality=medium:strength=0.5'
    log = play(binary, clip, 'vulkan', vf, '--frames=3')
    if 'Bypassing VSR' not in log or f'{size} vulkan[p010]' not in log:
        raise RuntimeError(log)
    log = play(binary, clip, 'vulkan', vf + ':hdr=yes')
    if (f'VO: [gpu-next] {size} vulkan[x2bgr10]' not in log or
            f'output bt.2020 {gamma}' not in log or
            (gamma == 'pq' and 'output bt.2020 pq 1000' not in log)):
        raise RuntimeError(log)
    print(f'{gamma} bypass, native processing and output metadata passed.')


def check_bypass(binary, tmp, clip, src, dst):
    script = tmp / 'bypass.lua'
    script.write_text("""
local step = 1
local expected = {OUTPUT, INPUT, OUTPUT, OUTPUT}
local ready = false
mp.register_event('playback-restart', function() ready = true end)
mp.add_periodic_timer(0.15, function()
    if not ready or mp.get_property_number('video-out-params/w') ~= expected[step] then
        return
    end
    if step <= 2 then
        mp.commandv('vf-command', 'vsr', 'bypass', 'toggle')
    elseif step == 3 then
        ready = false
        mp.commandv('seek', 0, 'absolute+exact')
    else
        mp.msg.info('bypass and seek passed')
        mp.commandv('quit')
    end
    step = step + 1
end)
""".replace('INPUT', src.split('x')[0]).replace('OUTPUT', dst.split('x')[0]))
    log = play(binary, clip, 'vulkan', 'quality=medium', f'--script={script}',
               '--loop-file=inf')
    if 'bypass and seek passed' not in log or log.count('NVIDIA VSR Vulkan') != 1:
        raise RuntimeError(log)
    print('Bypass, resume and seek passed with one model load.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mpv')
    parser.add_argument('--small', action='store_true', help='use 360p input')
    parser.add_argument('--hdr', action='store_true', help='also test HEVC Main10')
    args = parser.parse_args()
    src, dst = ('640x360', '1280x720') if args.small else ('1920x1080', '3840x2160')
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clip = tmp / 'input.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                        f'testsrc2=size={src}:rate=24:duration=2',
                        '-c:v', 'libx264', '-preset', 'veryfast', '-colorspace',
                        'bt709', '-color_trc', 'bt709', '-color_primaries',
                        'bt709', str(clip)], check=True)

        for decoder, fmt, sync in [('nvdec', 'cuda[nv12]', True),
                                   ('vulkan', 'vulkan[rgb0]', True),
                                   ('vulkan', 'vulkan[rgb0]', False)]:
            vf = 'quality=ultra'
            if sync:
                vf += ':benchmark=yes'
            log = play(args.mpv, clip, decoder, vf)
            kind = 'time' if sync else 'submit'
            times = [float(t) for t in re.findall(rf'VSR {kind} ([0-9.]+) ms', log)]
            if (f'VO: [gpu-next] {dst} {fmt}' not in log or len(times) != 48
                    or 'Bypassing VSR' in log):
                raise RuntimeError(log)
            print(f'{decoder} {kind}, 48 frames at {dst}. '
                  f'First frame {times[0]:.2f} ms, '
                  f'median thereafter {median(times[1:]):.2f} ms.')

        log = play(args.mpv, clip, 'no', 'quality=high', '--frames=3')
        if 'Bypassing VSR' not in log or f'VO: [gpu-next] {src}' not in log:
            raise RuntimeError(log)
        print(f'Software decoding passed through at {src}.')
        check_bypass(args.mpv, tmp, clip, src, dst)
        if args.hdr:
            check_hdr(args.mpv, tmp, src, 16, 'pq')
            check_hdr(args.mpv, tmp, src, 18, 'hlg')


if __name__ == '__main__':
    main()
