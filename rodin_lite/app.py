"""Rodin-Lite web UI.

    pip install -r requirements.txt
    python app.py

Open the printed URL, drop a photo in, and get a 3D preview, a downloadable
GLB, and a turntable video.
"""

from __future__ import annotations

import os
import tempfile

import gradio as gr

from rodin_lite.pipeline import run


def generate(image_path, backend, space, frames, relief_depth, hf_token):
    if not image_path:
        raise gr.Error("Please upload a photo first.")
    out_dir = tempfile.mkdtemp(prefix="rodin_lite_")
    res = run(
        image_path, out_dir=out_dir, backend=backend, space=space,
        hf_token=hf_token or None, n_frames=int(frames),
        relief_depth=float(relief_depth),
    )
    note = f"backend: {res.backend}" + (f" · space: {res.space}" if res.space else "")
    return res.glb_path, res.mp4_path, res.glb_path, note


with gr.Blocks(title="Rodin-Lite · image → 3D") as demo:
    gr.Markdown(
        "# 🗿 Rodin-Lite\n"
        "Turn a single photo into a 3D model and a turntable render.\n\n"
        "- **relief** — offline height-map, works with no network.\n"
        "- **hf** — real AI generation via a Hugging Face image-to-3D Space "
        "(needs network + optional `HF_TOKEN`)."
    )
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="filepath", label="Photo")
            backend = gr.Radio(["inflate", "relief", "hf"], value="inflate",
                               label="Backend")
            space = gr.Dropdown(
                ["sf3d", "trellis", "hunyuan3d"], value="sf3d",
                label="HF Space (hf backend)", allow_custom_value=True,
            )
            frames = gr.Slider(12, 72, value=36, step=6, label="Turntable frames")
            relief_depth = gr.Slider(0.05, 0.6, value=0.25, step=0.05,
                                     label="Relief depth")
            hf_token = gr.Textbox(label="HF token (optional)", type="password",
                                  value=os.environ.get("HF_TOKEN", ""))
            go = gr.Button("Generate 3D", variant="primary")
        with gr.Column():
            model = gr.Model3D(label="3D preview")
            video = gr.Video(label="Turntable")
            glb_file = gr.File(label="Download GLB")
            status = gr.Markdown()

    go.click(
        generate,
        inputs=[image, backend, space, frames, relief_depth, hf_token],
        outputs=[model, video, glb_file, status],
    )


if __name__ == "__main__":
    demo.launch()
