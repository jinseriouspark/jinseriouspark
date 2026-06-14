"""Rodin-Lite: turn a single photo into a 3D model and a turntable render.

A small, Rodin-style image-to-3D tool. Two generation backends:

- ``hf``     : real AI generation by calling a Hugging Face image-to-3D Space
               (SF3D / TRELLIS / Hunyuan3D, ...). Produces a GLB.
- ``relief`` : offline fallback that turns the photo into a 3D relief
               (height map) mesh. No network required.

Both backends feed the same renderer, which spins the mesh into a
turntable ``.mp4`` and ``.gif``.
"""

from .pipeline import Result, run

__all__ = ["run", "Result", "__version__"]
__version__ = "0.1.0"
