"""RGB frame sampling shared by training and evaluation (uniform, exactly ``n`` frames)."""

from __future__ import annotations

import logging

import numpy as np
from PIL import Image

logger = logging.getLogger("sia_qge")


def sample_rgb_frames(video_path: str, n_frames: int, size: int = 384) -> list[Image.Image]:
    """Uniformly sample exactly ``n_frames`` RGB frames from a video (decord, falling back to PyAV).

    Returns black frames if the video cannot be decoded, so a corrupt file never crashes a run.
    """
    n_frames = int(n_frames)
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        total = max(int(len(vr)), 1)
        idx = np.linspace(0, total - 1, n_frames, dtype=int).tolist()
        arr = vr.get_batch(idx).asnumpy()
        return [Image.fromarray(f).convert("RGB") for f in arr]
    except Exception as exc:  # noqa: BLE001
        logger.warning("decord failed on %s (%s); trying PyAV", video_path, exc)
    try:
        import av

        container = av.open(str(video_path))
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        container.close()
        if not frames:
            raise RuntimeError("no frames")
        idx = np.linspace(0, len(frames) - 1, n_frames, dtype=int).tolist()
        return [Image.fromarray(frames[i]).convert("RGB") for i in idx]
    except Exception as exc:  # noqa: BLE001
        logger.warning("PyAV failed on %s (%s); using black frames", video_path, exc)
        return [Image.new("RGB", (size, size)) for _ in range(n_frames)]
