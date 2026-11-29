"""MambaNest for pi: a small local language model with tool calling, on an Apple Silicon Mac.

``MLX_METAL_GPU_ARCH``: mlx 0.32 has Metal kernels for the M5 GPU that need macOS 26.2 or later. With an older macOS they do
not compile. The kernel set of the M4 GPU works on every Apple Silicon Mac, so it is the default here. To try the
native kernels: ``MLX_METAL_GPU_ARCH= ./mambanest`` (an empty value lets MLX choose).
"""
import os

if "MLX_METAL_GPU_ARCH" not in os.environ:
    os.environ["MLX_METAL_GPU_ARCH"] = "applegpu_g16g"
elif not os.environ["MLX_METAL_GPU_ARCH"]:
    del os.environ["MLX_METAL_GPU_ARCH"]

__version__ = "1.0.0"
WEIGHTS = "weights-v1"          # the release tag of the weights this code runs
