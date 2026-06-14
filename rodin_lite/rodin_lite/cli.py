"""Command-line entry point.

Examples
--------
Offline relief (no network, works anywhere)::

    python -m rodin_lite.cli photo.jpg --backend relief

Real AI generation via a Hugging Face Space::

    HF_TOKEN=hf_xxx python -m rodin_lite.cli photo.jpg --backend hf --space sf3d
"""

from __future__ import annotations

import argparse
import sys

from .pipeline import run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rodin-lite",
        description="Turn a single photo into a 3D model (GLB) and a turntable video.",
    )
    p.add_argument("image", help="path to the input photo")
    p.add_argument("-o", "--out-dir", default="outputs", help="output directory")
    p.add_argument("--backend", choices=["relief", "inflate", "hf"], default="relief",
                   help="'relief' = flat height-map; 'inflate' = silhouette depth "
                        "(both offline); 'hf' = AI Space (Rodin-style)")
    p.add_argument("--space", default="sf3d",
                   help="HF backend: registry key (sf3d/trellis/hunyuan3d) or owner/space")
    p.add_argument("--api-name", default=None, help="override the Space api_name")
    p.add_argument("--hf-token", default=None, help="HF token (or set $HF_TOKEN)")
    p.add_argument("--frames", type=int, default=36, help="turntable frame count")
    p.add_argument("--size", type=int, default=480, help="render size in px")
    p.add_argument("--fps", type=int, default=18, help="turntable fps")
    p.add_argument("--relief-depth", type=float, default=0.25,
                   help="relief backend: extrusion depth")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        res = run(
            args.image, out_dir=args.out_dir, backend=args.backend,
            space=args.space, api_name=args.api_name, hf_token=args.hf_token,
            n_frames=args.frames, size=args.size, fps=args.fps,
            relief_depth=args.relief_depth,
        )
    except Exception as exc:  # surface a clean message, not a traceback
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"backend : {res.backend}" + (f" ({res.space})" if res.space else ""))
    print(f"glb     : {res.glb_path}")
    print(f"mp4     : {res.mp4_path or '(skipped — ffmpeg unavailable)'}")
    print(f"gif     : {res.gif_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
