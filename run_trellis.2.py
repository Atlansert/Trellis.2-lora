#!/usr/bin/env python3
"""Compatibility launcher for the single supported image-to-3D inference path.

All inference, adapter loading, shared preprocessing, and provenance recording live
in infer_package/scripts/inference.py. With no image arguments this keeps the old
input convention (../single_side) and writes into single_side/trellis2_infer_out.
The legacy turntable-video and ratio-clip postprocessing are not part of this path.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENTRYPOINT = ROOT / "infer_package" / "scripts" / "inference.py"
DEFAULT_INPUT = (ROOT.parent / "single_side").resolve()
DEFAULT_OUTPUT = (DEFAULT_INPUT / "trellis2_infer_out").resolve()


def has_option(args, *names):
    return any(
        arg in names or any(arg.startswith(name + "=") for name in names)
        for arg in args
    )


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")
    args = list(sys.argv[1:])
    if not has_option(args, "--image", "--input-dir"):
        args.extend(["--input-dir", str(DEFAULT_INPUT)])
    if not has_option(args, "--output-dir"):
        args.extend(["--output-dir", str(DEFAULT_OUTPUT)])
    sys.argv = [str(ENTRYPOINT), *args]
    runpy.run_path(str(ENTRYPOINT), run_name="__main__")


if __name__ == "__main__":
    main()
