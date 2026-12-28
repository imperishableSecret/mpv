#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Manual Linux GPU smoke test. Pass the path to an nvvfx-enabled mpv."""

import argparse
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory


def play(binary, clip, *options):
    cmd = [binary, '--no-config', '--no-audio', '--no-osc', '--no-input-terminal',
           '--geometry=384x216', '--vo=gpu-next', '--gpu-api=vulkan',
           '--term-status-msg=', '--msg-level=nvvfx=trace', *options, str(clip)]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=30)
    if result.returncode or 'Exiting... (End of file)' not in result.stdout:
        raise RuntimeError(result.stdout)
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mpv')
    parser.add_argument('--small', action='store_true',
                        help='use 360p input instead of 1080p')
    args = parser.parse_args()
    src, dst = ('640x360', '1280x720') if args.small else ('1920x1080', '3840x2160')
    with TemporaryDirectory() as tmp:
        clip = Path(tmp) / 'input.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                        f'testsrc2=size={src}:rate=24:duration=2',
                        '-c:v', 'libx264', '-preset', 'veryfast', '-colorspace',
                        'bt709', '-color_trc', 'bt709', '-color_primaries',
                        'bt709', str(clip)], check=True)

        for decoder, fmt, sync in [('nvdec', 'cuda[nv12]', True),
                                   ('vulkan', 'vulkan[rgb0]', True),
                                   ('vulkan', 'vulkan[rgb0]', False)]:
            vf = '--vf=nvvfx=quality=ultra'
            if sync:
                vf += ':benchmark=yes'
            log = play(args.mpv, clip, f'--hwdec={decoder}', vf)
            kind = 'time' if sync else 'submit'
            times = [float(t) for t in re.findall(rf'VSR {kind} ([0-9.]+) ms', log)]
            if (f'VO: [gpu-next] {dst} {fmt}' not in log or len(times) != 48
                    or 'Disabling VSR' in log or 'Bypassing VSR' in log):
                raise RuntimeError(log)
            print(f'{decoder} {kind}, 48 frames at {dst}. '
                  f'First frame {times[0]:.2f} ms, '
                  f'median thereafter {median(times[1:]):.2f} ms.')

        log = play(args.mpv, clip, '--hwdec=no', '--vf=nvvfx', '--frames=3')
        if 'Bypassing VSR' not in log or f'VO: [gpu-next] {src}' not in log:
            raise RuntimeError(log)
        print(f'Software decoding passed through at {src}.')


if __name__ == '__main__':
    main()
