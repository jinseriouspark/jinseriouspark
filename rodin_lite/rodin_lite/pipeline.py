"""Glue: photo -> mesh (generate) -> turntable (render)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .generate import generate_hf, generate_inflate, generate_relief
from .render import render_turntable


@dataclass
class Result:
    glb_path: str
    mp4_path: str | None
    gif_path: str | None
    backend: str
    space: str | None


def run(
    image_path: str,
    out_dir: str = "outputs",
    backend: str = "relief",
    space: str = "sf3d",
    api_name: str | None = None,
    hf_token: str | None = None,
    n_frames: int = 36,
    size: int = 480,
    fps: int = 18,
    relief_depth: float = 0.25,
    gen_params: dict | None = None,
) -> Result:
    """Run the full image-to-3D pipeline and return the produced artifacts."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(image_path)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    glb_path = os.path.join(out_dir, f"{stem}.glb")

    if backend == "hf":
        gen = generate_hf(image_path, glb_path, space=space, api_name=api_name,
                          hf_token=hf_token, params=gen_params)
    elif backend == "relief":
        gen = generate_relief(image_path, glb_path, depth=relief_depth)
    elif backend == "inflate":
        gen = generate_inflate(image_path, glb_path, depth=relief_depth * 2)
    else:
        raise ValueError(
            f"Unknown backend: {backend!r} (use 'hf', 'inflate', or 'relief')"
        )

    # offline backends build the subject upright in the X-Z plane; start the
    # orbit facing it head-on (looking down -Y).
    start_azim = 90.0 if backend in ("relief", "inflate") else 0.0
    render = render_turntable(
        gen.glb_path, os.path.join(out_dir, f"{stem}_turntable"),
        n_frames=n_frames, size=size, fps=fps, start_azim=start_azim,
    )
    return Result(
        glb_path=gen.glb_path,
        mp4_path=render.mp4_path,
        gif_path=render.gif_path,
        backend=gen.backend,
        space=gen.space,
    )
