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
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        clip = Path(tmp) / 'input.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                        'testsrc2=size=1920x1080:rate=24:duration=2',
                        '-c:v', 'libx264', '-preset', 'veryfast', '-colorspace',
                        'bt709', '-color_trc', 'bt709', '-color_primaries',
                        'bt709', str(clip)], check=True)

        log = play(args.mpv, clip, '--hwdec=nvdec', '--vf=nvvfx=quality=ultra')
        times = [float(t) for t in re.findall(r'VSR time ([0-9.]+) ms', log)]
        if ('VO: [gpu-next] 3840x2160 cuda[nv12]' not in log or
                len(times) != 48 or 'Disabling VSR' in log):
            raise RuntimeError(log)
        print(f'48 frames at 3840x2160. First frame {times[0]:.2f} ms, '
              f'median thereafter {median(times[1:]):.2f} ms.')

        log = play(args.mpv, clip, '--hwdec=no', '--vf=nvvfx', '--frames=3')
        if 'Bypassing VSR' not in log or 'VO: [gpu-next] 1920x1080' not in log:
            raise RuntimeError(log)
        print('Software decoding passed through at 1920x1080.')


if __name__ == '__main__':
    main()
