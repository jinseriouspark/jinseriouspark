"""Generation backends: a photo in, a 3D mesh out.

``hf``     -> calls a Hugging Face image-to-3D Space and downloads its GLB.
``relief`` -> builds a 3D relief mesh from the image locally (no network).
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass

import numpy as np
import trimesh

# ---------------------------------------------------------------------------
# Hugging Face Space registry.
#
# Each entry knows how to call one image-to-3D Space and where the GLB lands in
# the returned payload. Space APIs drift over time, so these are kept small and
# overridable from the CLI (``--space`` / ``--api-name``). Pick whichever Space
# you have access to; SF3D is the simplest (one image in, one GLB out).
# ---------------------------------------------------------------------------
SPACES: dict[str, dict] = {
    "sf3d": {
        "repo": "stabilityai/stable-fast-3d",
        "api_name": "/run_button",
        # builds positional args for client.predict given the uploaded image
        "args": lambda img, p: [img, p.get("foreground_ratio", 0.85)],
    },
    "trellis": {
        "repo": "JeffreyXiang/TRELLIS",
        "api_name": "/image_to_3d",
        "args": lambda img, p: [img, p.get("seed", 0), p.get("ss_guidance", 7.5),
                                 p.get("ss_steps", 12), p.get("slat_guidance", 3.0),
                                 p.get("slat_steps", 12)],
    },
    "hunyuan3d": {
        "repo": "tencent/Hunyuan3D-2",
        "api_name": "/generation_all",
        "args": lambda img, p: [img, p.get("steps", 20), p.get("guidance", 5.5),
                                 p.get("seed", 1234), p.get("octree", 256), True],
    },
}


@dataclass
class GenResult:
    glb_path: str
    backend: str
    space: str | None = None


def _extract_glb(payload, out_path: str) -> str:
    """Find a .glb path inside whatever a Space returned and copy it to out_path."""

    def walk(obj):
        if isinstance(obj, str):
            if obj.lower().endswith((".glb", ".gltf")):
                yield obj
        elif isinstance(obj, dict):
            for v in obj.values():
                yield from walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from walk(v)

    for found in walk(payload):
        if os.path.exists(found):
            shutil.copyfile(found, out_path)
            return out_path
    raise RuntimeError(
        f"No .glb found in the Space response. Raw payload: {payload!r}"
    )


def generate_hf(
    image_path: str,
    out_path: str,
    space: str = "sf3d",
    api_name: str | None = None,
    hf_token: str | None = None,
    params: dict | None = None,
) -> GenResult:
    """Generate a GLB by calling a Hugging Face image-to-3D Space."""
    try:
        from gradio_client import Client, handle_file
    except ImportError as exc:  # pragma: no cover - depends on optional dep
        raise RuntimeError(
            "gradio_client is required for the 'hf' backend. "
            "Install it with: pip install gradio_client"
        ) from exc

    cfg = SPACES.get(space)
    repo = cfg["repo"] if cfg else space  # allow passing a raw "owner/space"
    api = api_name or (cfg["api_name"] if cfg else "/predict")
    build_args = cfg["args"] if cfg else (lambda img, p: [img])
    token = hf_token or os.environ.get("HF_TOKEN")

    client = Client(repo, hf_token=token)
    args = build_args(handle_file(image_path), params or {})
    payload = client.predict(*args, api_name=api)
    glb = _extract_glb(payload, out_path)
    return GenResult(glb_path=glb, backend="hf", space=repo)


def generate_relief(
    image_path: str,
    out_path: str,
    grid: int = 160,
    depth: float = 0.25,
    invert: bool = False,
) -> GenResult:
    """Offline backend: extrude the image's luminance into a 3D relief mesh.

    Brighter pixels push toward the camera (or away, with ``invert``). The
    original colours ride along as per-vertex colours so the render stays
    recognisable. Produces a watertight-ish coloured GLB with no network.
    """
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    img.thumbnail((grid, grid), Image.LANCZOS)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    h, w, _ = rgb.shape

    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    if invert:
        lum = 1.0 - lum
    # gentle smoothing so the surface is not pixel-noisy
    lum = (lum + np.roll(lum, 1, 0) + np.roll(lum, -1, 0)
           + np.roll(lum, 1, 1) + np.roll(lum, -1, 1)) / 5.0
    z = lum * depth

    # vertex grid centred on origin, aspect-correct in the XY plane
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xs = (xs / (w - 1) - 0.5)
    ys = -(ys / (h - 1) - 0.5) * (h / w)
    verts = np.stack([xs.ravel(), ys.ravel(), z.ravel()], axis=1)
    colors = (rgb.reshape(-1, 3) * 255).astype(np.uint8)

    # two triangles per grid cell
    idx = np.arange(h * w).reshape(h, w)
    tl, tr = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    bl, br = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.concatenate(
        [np.stack([tl, bl, tr], 1), np.stack([tr, bl, br], 1)], axis=0
    )

    mesh = trimesh.Trimesh(
        vertices=verts, faces=faces, vertex_colors=colors, process=False
    )
    mesh.export(out_path)
    return GenResult(glb_path=out_path, backend="relief", space=None)
