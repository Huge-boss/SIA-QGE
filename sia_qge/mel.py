"""Spectrogram-as-Image front end.

Audio is extracted from the video, cut into non-overlapping 1 s *tiles*, and every tile is turned into a log-Mel
spectrogram that is rendered as a 384x384 three-channel image so that it can be fed through the (shared) SigLIP tower.

Defaults follow the paper: 16 kHz, 128 Mel bins, ``n_fft=1024``, ``hop=256``, per-tile min-max normalisation to [0,1],
gray -> 3 channels, bilinear resize to 384x384. Tiles are taken from the beginning of the audio track (``t = 0 .. N s``).
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger("sia_qge")

SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
TILE_SEC = 1.0
IMAGE_SIZE = 384


def extract_audio(video_path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode the audio track of ``video_path`` to a mono float32 waveform with ffmpeg (needs ``ffmpeg`` on PATH).

    Env: ``SIA_QGE_TMPDIR`` (scratch dir for temporary wavs), ``SIA_QGE_FFMPEG_TIMEOUT`` (seconds, default 45).
    """
    tmp_root = os.getenv("SIA_QGE_TMPDIR", "").strip() or None
    if tmp_root:
        Path(tmp_root).mkdir(parents=True, exist_ok=True)
    timeout = float(os.getenv("SIA_QGE_FFMPEG_TIMEOUT", "45") or 45)
    last_err: Exception | None = None
    for attempt in range(3):
        wav_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=tmp_root) as tmp:
                wav_path = tmp.name
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_path), "-vn", "-ac", "1",
                   "-ar", str(sample_rate), "-f", "wav", wav_path]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout)
            try:
                import soundfile as sf

                audio, sr = sf.read(wav_path)
            except ImportError:
                import torchaudio

                audio, sr = torchaudio.load(wav_path)
                audio = audio.mean(dim=0).numpy()
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            if sr != sample_rate:
                t_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
                t_new = np.linspace(0.0, 1.0, num=max(1, int(len(audio) / sr * sample_rate)), endpoint=False)
                audio = np.interp(t_new, t_old, audio).astype(np.float32)
            return audio
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        finally:
            if wav_path is not None:
                Path(wav_path).unlink(missing_ok=True)
    assert last_err is not None
    raise last_err


def waveform_to_logmel(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Log-Mel spectrogram ``[128, T]`` min-max normalised to [0, 1]."""
    import torchaudio

    wav = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    if wav.numel() < N_FFT:
        wav = torch.nn.functional.pad(wav, (0, N_FFT - wav.numel()))
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_fft=N_FFT, win_length=WIN_LENGTH, hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0
    )(wav)
    logmel = torch.log(mel.clamp(min=1e-5))
    logmel = (logmel - logmel.min()) / (logmel.max() - logmel.min() + 1e-5)
    return logmel.numpy().astype(np.float32)


def logmel_to_image(logmel: np.ndarray, size: int = IMAGE_SIZE) -> Image.Image:
    gray = (np.asarray(logmel, dtype=np.float32) * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(gray, mode="L").convert("RGB").resize((size, size), Image.BILINEAR)


def audio_to_mel_tiles(audio: np.ndarray, n_tiles: int, sample_rate: int = SAMPLE_RATE, tile_sec: float = TILE_SEC,
                       size: int = IMAGE_SIZE) -> list[Image.Image]:
    """Non-overlapping ``tile_sec`` tiles starting at t=0. Tiles that start after the end of the audio are dropped
    (at least one tile is always returned)."""
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    duration = max(len(wav) / float(sample_rate), 1e-6)
    starts = [i * tile_sec for i in range(int(n_tiles)) if i * tile_sec < duration] or [0.0]
    tiles = []
    for s in starts:
        a = int(round(s * sample_rate))
        b = a + int(round(tile_sec * sample_rate))
        piece = wav[a:b]
        if len(piece) < b - a:
            piece = np.pad(piece, (0, b - a - len(piece)))
        tiles.append(logmel_to_image(waveform_to_logmel(piece, sample_rate), size))
    return tiles


def video_to_mel_tiles(video_path: str, n_tiles: int, size: int = IMAGE_SIZE) -> list[Image.Image]:
    """Mel tiles for a video; black tiles are returned if audio extraction fails."""
    if n_tiles <= 0:
        return []
    try:
        return audio_to_mel_tiles(extract_audio(video_path), n_tiles, size=size)
    except Exception as exc:  # noqa: BLE001
        logger.warning("audio/mel failed on %s (%s); using black tiles", video_path, exc)
        return [Image.new("RGB", (size, size)) for _ in range(int(n_tiles))]
