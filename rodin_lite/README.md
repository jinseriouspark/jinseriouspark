# 🗿 Rodin-Lite

Turn a single **photo** into a **3D model (GLB)** and a **turntable render
(mp4 + gif)** — a small, Rodin-style image-to-3D tool.

![drone turntable](examples/drone_turntable.gif)

*Photo → 3D, `inflate` backend (offline). Input is `examples/drone.png`.*

## Three backends

| backend   | what it does | network |
| --------- | ------------ | ------- |
| `inflate` | segments the subject from the background and inflates its silhouette into a closed, solid 3D pillow (real depth, both sides) | **none** |
| `relief`  | builds a flat 3D relief (height-map) from the photo's luminance | **none** |
| `hf`      | real AI generation: sends the photo to a Hugging Face image-to-3D Space (SF3D / TRELLIS / Hunyuan3D) and downloads its GLB | required (+ optional `HF_TOKEN`) |

`inflate` works best on a subject shot against a plain background; `hf` is the
one to reach for when you want a true Rodin-style reconstruction.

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
# offline depth from a silhouette (no network) — try the bundled drone
python -m rodin_lite.cli examples/drone.png --backend inflate

# offline flat relief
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

## How the offline backends work

- **`inflate`** segments the subject (flood-fill the light background from the
  borders, fill holes), runs a distance transform over the silhouette so the
  middle is tall and the edges taper, then stitches a front and a back surface
  along the boundary into a closed, solid pillow. Rotating it shows real volume.
- **`relief`** is simpler: luminance becomes per-vertex height on a single
  sheet. Flatter, but fast and works on any image.

Both keep the original colours as per-vertex colours and export a GLB. They're
handy as always-available fallbacks and for quick previews without burning
Space quota — but neither recovers true geometry, which is what the `hf`
(AI) backend is for.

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
