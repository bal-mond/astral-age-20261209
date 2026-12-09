#!/usr/bin/env python3
"""Astral Age Sprint entrypoint (make.fun program/v1).

Copies the pre-rendered 8-still sheet keyframes.jpg (made from video.mp4
with the exact commands in the competition RULES.txt) to the output path
make.fun expects and prints that path. Standard library only, no network.
"""
import os
import shutil
import sys


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "keyframes.jpg")
    # The gate refuses a sheet over 1 MiB: fail loudly instead of
    # handing in an image that can never be judged.
    if os.path.getsize(src) > 1048576:
        raise SystemExit("keyframes.jpg is over the 1 MiB gate limit")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(src, out)
    print(out)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        sys.stderr.write(f"missing file: {exc}\n")
        raise SystemExit(1)
