# 🗿 Rodin-Lite

Turn a single **photo** into a **3D model (GLB)** and a **turntable render
(mp4 + gif)** — a small, Rodin-style image-to-3D tool.

![turntable demo](examples/sample_turntable.gif)

## Two backends

| backend  | what it does | network |
| -------- | ------------ | ------- |
| `relief` | builds a 3D relief (height-map) mesh from the photo's luminance, keeping the original colours | **none** — works anywhere |
| `hf`     | real AI generation: sends the photo to a Hugging Face image-to-3D Space (SF3D / TRELLIS / Hunyuan3D) and downloads its GLB | required (+ optional `HF_TOKEN`) |

Both feed the same CPU renderer, which spins the mesh into a turntable video.
No GPU or system OpenGL needed — `mp4` export uses the `ffmpeg` binary bundled
with `imageio-ffmpeg`.

## Install

```bash
pip install -r requirements.txt
```

## Use it

### Command line

```bash
# offline relief (no network)
python -m rodin_lite.cli photo.jpg --backend relief

# real AI generation via a Hugging Face Space
HF_TOKEN=hf_xxx python -m rodin_lite.cli photo.jpg --backend hf --space sf3d
```

Outputs land in `outputs/`:

```
outputs/photo.glb               # 3D model
outputs/photo_turntable.mp4     # turntable video
outputs/photo_turntable.gif     # turntable gif
```

Useful flags: `--frames`, `--size`, `--fps`, `--relief-depth`,
`--space` (registry key `sf3d`/`trellis`/`hunyuan3d` **or** any `owner/space`),
`--api-name` (override a Space's endpoint).

### Web UI

```bash
python app.py
```

Drop a photo in and get a live 3D preview, a downloadable GLB, and the
turntable.

### Python

```python
from rodin_lite import run

res = run("photo.jpg", backend="relief")
print(res.glb_path, res.mp4_path, res.gif_path)
```

## Choosing an `hf` Space

The `hf` backend calls a public Hugging Face image-to-3D Space via
`gradio_client`. The bundled registry knows three popular ones; SF3D is the
simplest (one image in, one GLB out). Space APIs drift over time — if a call
fails, point `--space` at the Space you have access to and, if needed, set
`--api-name` to its endpoint (visible under the Space's **"Use via API"** panel).

## How `relief` works

The photo is downscaled to a grid, its luminance becomes per-vertex height
(bright pushes toward the camera), the original colours ride along as
per-vertex colours, and adjacent grid cells are triangulated into a coloured
mesh exported as GLB. It's a genuine 3D surface — handy as an always-available
fallback and for quick previews without burning Space quota.

## Tests

```bash
python -m pytest tests/ -q
```

## Layout

```
rodin_lite/
  generate.py   # relief + hf backends, GLB extraction
  render.py     # mesh -> turntable mp4/gif (matplotlib, CPU)
  pipeline.py   # photo -> mesh -> turntable
  cli.py        # command-line entry point
app.py          # Gradio web UI
tests/          # offline tests
examples/       # sample image + demo gif
```
