"""Render a mesh into a turntable .mp4 and .gif.

CPU-only via matplotlib so it runs anywhere (no GPU / OpenGL needed). Faces are
shaded with a simple Lambert term and depth-sorted with the painter's
algorithm, which is plenty for a turntable preview.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import trimesh

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


@dataclass
class RenderResult:
    mp4_path: str | None
    gif_path: str | None
    frames: int


def _load_mesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or mesh.faces.shape[0] == 0:
        raise RuntimeError(f"Could not load a renderable mesh from {path}")
    # centre on origin and scale to a unit cube so framing is consistent
    mesh = mesh.copy()
    mesh.vertices -= mesh.bounding_box.centroid
    scale = float(np.max(mesh.extents)) or 1.0
    mesh.vertices /= scale
    return mesh


def _face_base_colors(mesh: trimesh.Trimesh) -> np.ndarray:
    """One RGB colour in [0,1] per face, from vertex/face colours when present."""
    n = len(mesh.faces)
    try:
        vc = mesh.visual.vertex_colors
        if vc is not None and len(vc) == len(mesh.vertices):
            per_face = vc[mesh.faces][..., :3].mean(axis=1) / 255.0
            return per_face.astype(np.float32)
    except Exception:
        pass
    try:
        fc = mesh.visual.face_colors
        if fc is not None and len(fc) == n:
            return (fc[:, :3] / 255.0).astype(np.float32)
    except Exception:
        pass
    return np.tile(np.array([0.62, 0.70, 0.86], np.float32), (n, 1))


def render_turntable(
    mesh_path: str,
    out_prefix: str,
    n_frames: int = 36,
    size: int = 480,
    fps: int = 18,
    elev: float = 12.0,
    start_azim: float = 0.0,
    make_mp4: bool = True,
    make_gif: bool = True,
) -> RenderResult:
    import imageio.v2 as imageio

    mesh = _load_mesh(mesh_path)
    tris = mesh.vertices[mesh.faces]              # (F, 3, 3)
    base = _face_base_colors(mesh)                # (F, 3)
    normals = mesh.face_normals                   # (F, 3)
    centroids = tris.mean(axis=1)                 # (F, 3)
    light = np.array([0.4, 0.4, 1.0]); light /= np.linalg.norm(light)

    frames = []
    dpi = 100
    for i in range(n_frames):
        az = start_azim + 360.0 * i / n_frames
        a = np.radians(az)
        # view direction for painter's sort + shading, matching matplotlib's azim/elev
        e = np.radians(elev)
        view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])

        shade = 0.55 + 0.45 * np.abs(normals @ light)
        # gently dim back-facing tris so the lit side still reads
        facing = np.sign(normals @ view)
        shade = np.where(facing < 0, shade * 0.8, shade)
        colors = np.clip(base * shade[:, None], 0, 1)

        order = np.argsort(centroids @ view)      # far -> near
        fig = plt.figure(figsize=(size / dpi, size / dpi), dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        pc = Poly3DCollection(tris[order], linewidths=0)
        pc.set_facecolor(colors[order])
        ax.add_collection3d(pc)
        ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6); ax.set_zlim(-0.6, 0.6)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=az)
        ax.set_axis_off()
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        frames.append(buf)
        plt.close(fig)

    mp4_path = gif_path = None
    if make_mp4:
        mp4_path = out_prefix + ".mp4"
        try:
            imageio.mimsave(mp4_path, frames, fps=fps, codec="libx264",
                            quality=8, macro_block_size=None)
        except Exception:
            mp4_path = None  # ffmpeg missing; gif still works
    if make_gif:
        gif_path = out_prefix + ".gif"
        imageio.mimsave(gif_path, frames, duration=1.0 / fps, loop=0)

    return RenderResult(mp4_path=mp4_path, gif_path=gif_path, frames=len(frames))
