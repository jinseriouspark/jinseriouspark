"""Offline tests for the relief backend, the renderer, and the GLB extractor."""

import os

import numpy as np
from PIL import Image

from rodin_lite.generate import generate_inflate, generate_relief, _extract_glb
from rodin_lite.render import render_turntable
from rodin_lite.pipeline import run


def _make_image(path):
    yy, xx = np.mgrid[0:64, 0:64]
    blob = np.exp(-(((xx - 32) ** 2 + (yy - 32) ** 2) / 300.0))
    img = np.clip(np.stack([blob, blob * 0.6, 1 - blob], -1), 0, 1)
    Image.fromarray((img * 255).astype("uint8")).save(path)


def test_relief_then_render(tmp_path):
    img = tmp_path / "in.png"
    _make_image(img)

    glb = tmp_path / "out.glb"
    res = generate_relief(str(img), str(glb), grid=48)
    assert os.path.exists(res.glb_path)
    assert res.backend == "relief"

    out = render_turntable(res.glb_path, str(tmp_path / "tt"), n_frames=6, size=120)
    assert out.frames == 6
    assert out.gif_path and os.path.exists(out.gif_path)


def test_inflate_is_solid(tmp_path):
    img = tmp_path / "in.png"
    _make_image(img)
    glb = tmp_path / "out.glb"
    res = generate_inflate(str(img), str(glb), grid=64)
    assert res.backend == "inflate"

    import trimesh
    mesh = trimesh.load(str(glb), force="mesh")
    # a real pillow has depth on both sides of the image plane, not a flat sheet
    assert mesh.extents[1] > 1e-3


def test_full_pipeline(tmp_path):
    img = tmp_path / "in.png"
    _make_image(img)
    res = run(str(img), out_dir=str(tmp_path / "o"), backend="relief", n_frames=6)
    assert os.path.exists(res.glb_path)
    assert res.gif_path and os.path.exists(res.gif_path)


def test_extract_glb_walks_nested_payload(tmp_path):
    real = tmp_path / "model.glb"
    real.write_bytes(b"glTF-fake")
    dest = tmp_path / "copied.glb"
    payload = {"a": [1, {"file": str(real)}], "b": "ignore.png"}
    out = _extract_glb(payload, str(dest))
    assert os.path.exists(out)
    assert dest.read_bytes() == b"glTF-fake"
