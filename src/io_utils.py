"""Video I/O: descarga de YouTube, lectura y escritura frame a frame."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


YOUTUBE_DOMAINS = ("youtube.com", "youtu.be", "www.youtube.com", "m.youtube.com")


def is_youtube_url(source: str) -> bool:
    return any(domain in source for domain in YOUTUBE_DOMAINS)


def download_youtube(url: str, output_dir: Path) -> Path:
    """Descarga un video de YouTube en mp4 y devuelve la ruta local."""
    if shutil.which("yt-dlp") is None:
        sys.exit("Error: 'yt-dlp' no está instalado. pip install yt-dlp")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(output_dir / "%(title)s.%(ext)s")
    cmd = [
        "yt-dlp",
        "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
        "--merge-output-format", "mp4",
        "-o", output_template,
        "--print", "after_move:filepath",
        "--no-simulate",
        "--quiet",
        "--no-warnings",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"Error al descargar de YouTube:\n{result.stderr}")

    filepath = result.stdout.strip().splitlines()[-1]
    path = Path(filepath)
    if not path.exists():
        sys.exit(f"Error: archivo descargado no encontrado: {filepath}")
    return path


def resolve_source(source: str, download_dir: Path) -> Path:
    """Si source es URL de YouTube, descarga. Si es ruta local, valida."""
    if is_youtube_url(source):
        return download_youtube(source, download_dir)
    path = Path(source)
    if not path.exists():
        sys.exit(f"Error: archivo no encontrado: {source}")
    return path


class VideoReader:
    """Wrapper sobre cv2.VideoCapture con metadata + iteración por frames."""

    def __init__(self, path: Path, start_sec: float = 0.0, end_sec: float | None = None):
        self.path = path
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"No se pudo abrir el video: {path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0.0

        self.start_frame = int(start_sec * self.fps)
        self.end_frame = (
            int(end_sec * self.fps) if end_sec is not None else self.total_frames
        )
        self.end_frame = min(self.end_frame, self.total_frames)

        if self.start_frame > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        frame_idx = self.start_frame
        while frame_idx < self.end_frame:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield frame_idx, frame
            frame_idx += 1

    def __len__(self) -> int:
        return max(0, self.end_frame - self.start_frame)

    def close(self) -> None:
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class VideoWriter:
    """Wrapper sobre cv2.VideoWriter con codec mp4."""

    def __init__(self, path: Path, fps: float, width: int, height: int):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        if not self.writer.isOpened():
            raise RuntimeError(f"No se pudo abrir writer: {path}")

    def write(self, frame: np.ndarray) -> None:
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
