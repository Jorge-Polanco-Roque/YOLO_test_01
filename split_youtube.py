#!/usr/bin/env python3
"""
Descarga un video de YouTube y lo corta en N segmentos de igual duración.

Uso:
    python split_youtube.py <url> <num_cortes> [--output-dir DIR] [--keep-original]

Ejemplo:
    python split_youtube.py "https://youtu.be/dQw4w9WgXcQ" 5
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def check_dependencies():
    for tool in ("yt-dlp", "ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(
                f"Error: '{tool}' no está instalado o no está en el PATH.\n"
                f"Instala con: brew install {tool if tool != 'ffprobe' else 'ffmpeg'}"
                + ("\n  o: pip install yt-dlp" if tool == "yt-dlp" else "")
            )


def download_video(url: str, output_dir: Path) -> Path:
    print(f"[1/3] Descargando video de: {url}")
    output_template = str(output_dir / "%(title)s.%(ext)s")
    # Forzamos mp4 para compatibilidad con ffmpeg -c copy
    cmd = [
        "yt-dlp",
        "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
        "--merge-output-format", "mp4",
        "-o", output_template,
        "--print", "after_move:filepath",
        "--no-simulate",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"Error al descargar:\n{result.stderr}")

    # La última línea del stdout con --print es la ruta del archivo final
    filepath = result.stdout.strip().splitlines()[-1]
    path = Path(filepath)
    if not path.exists():
        sys.exit(f"Error: no se encontró el archivo descargado: {filepath}")
    print(f"      Descargado: {path.name}")
    return path


def get_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"Error al leer duración:\n{result.stderr}")
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def split_video(video_path: Path, num_cuts: int, output_dir: Path) -> list[Path]:
    duration = get_duration(video_path)
    segment_length = duration / num_cuts
    print(f"[2/3] Duración total: {duration:.2f}s — {num_cuts} cortes de {segment_length:.2f}s")

    stem = video_path.stem
    ext = video_path.suffix
    outputs = []

    print(f"[3/3] Generando segmentos...")
    for i in range(num_cuts):
        start = i * segment_length
        out_path = output_dir / f"{stem}_parte{i + 1:02d}{ext}"
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start}",
            "-i", str(video_path),
            "-t", f"{segment_length}",
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            sys.exit(f"Error al cortar segmento {i + 1}:\n{result.stderr}")
        print(f"      ✓ {out_path.name}")
        outputs.append(out_path)

    return outputs


def main():
    parser = argparse.ArgumentParser(
        description="Descarga un video de YouTube y lo divide en N cortes de igual duración."
    )
    parser.add_argument("url", help="URL del video de YouTube")
    parser.add_argument("num_cuts", type=int, help="Número de cortes (segmentos)")
    parser.add_argument(
        "--output-dir", "-o",
        default="./outputs",
        help="Directorio de salida (por defecto: ./outputs)",
    )
    parser.add_argument(
        "--keep-original",
        action="store_true",
        help="Conservar el video original descargado",
    )
    args = parser.parse_args()

    if args.num_cuts < 1:
        sys.exit("Error: num_cuts debe ser >= 1")

    check_dependencies()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    video_path = download_video(args.url, output_dir)
    split_video(video_path, args.num_cuts, output_dir)

    if not args.keep_original:
        video_path.unlink()
        print(f"\nVideo original eliminado. Usa --keep-original para conservarlo.")

    print(f"\n✓ Listo. Archivos en: {output_dir}")


if __name__ == "__main__":
    main()
