#!/usr/bin/env python3
"""
Detecta (y opcionalmente rastrea/identifica) personas en un video.

Uso básico:
    python detect_persons.py video.mp4
    python detect_persons.py "https://youtu.be/XYZ" --mode track
    python detect_persons.py video.mp4 --mode identify --faces-dir ./faces
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.io_utils import resolve_source
from src.pipeline import PipelineConfig, run_pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Detección/tracking/identificación de personas en video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("source", help="Ruta local a video o URL de YouTube")

    p.add_argument("--mode", choices=["detect", "track", "identify"], default="identify",
                   help="Por defecto 'identify' (tracking + reconocimiento facial). "
                        "Usa 'track' o 'detect' para desactivar identificación.")

    # Detección
    p.add_argument("--model", default="models/yolov8n.pt",
                   help="Peso YOLOv8 (yolov8n/s/m/l/x.pt)")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--classes", type=int, nargs="+", default=[0],
                   help="Clases COCO a detectar (0 = person)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")

    # Tracking
    p.add_argument("--tracker", choices=["bytetrack", "botsort"], default="bytetrack")

    # Identificación facial
    p.add_argument("--faces-dir", type=Path, default=Path("./faces"),
                   help="Directorio con imágenes <nombre>.jpg para identificación")
    p.add_argument("--face-tolerance", type=float, default=0.6,
                   help="Distancia máxima de matching (menor = más estricto)")

    # Open-vocabulary (Grounding DINO)
    p.add_argument("--text-prompt", default=None,
                   help="Prompt de texto en inglés (ej: 'person riding bicycle'). "
                        "Activa Grounding DINO en lugar de YOLOv8.")

    # Dibujo
    p.add_argument("--draw", choices=["box", "label", "trace", "blur"], default="trace",
                   help="Por defecto 'trace' (cajas + nombre/ID + trayectorias). "
                        "Usa 'label' para sólo cajas+labels, 'blur' para modo privacidad.")
    p.add_argument("--thickness", type=int, default=2)

    # Recorte temporal / performance
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--end-sec", type=float, default=None)
    p.add_argument("--duration", type=float, default=None,
                   help="Segundos a procesar desde --start-sec. "
                        "Si se provee, sobrescribe --end-sec. Default: todo el video.")
    p.add_argument("--stride", type=int, default=1,
                   help="Procesar 1 de cada N frames")
    p.add_argument("--fps", type=float, default=None,
                   help="Muestrear input y escribir output a este fps "
                        "(alternativa a --stride; si ambos se pasan, --fps tiene prioridad)")

    # Salida
    p.add_argument("--output-dir", type=Path, default=Path("./outputs"))
    p.add_argument("--output-name", default=None)
    p.add_argument("--save-json", action=argparse.BooleanOptionalAction, default=True,
                   help="Guarda detecciones frame-by-frame como <output>.json "
                        "(activo por defecto; desactivar con --no-save-json)")
    p.add_argument("--save-crops", action=argparse.BooleanOptionalAction, default=True,
                   help="Guarda mejor crop por track_id en <output>_crops/ "
                        "(activo por defecto; desactivar con --no-save-crops)")

    return p.parse_args()


def main() -> int:
    args = parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Resolver fuente (descargar si es YouTube)
    print(f"[1/3] Resolviendo fuente: {args.source}")
    source_path = resolve_source(args.source, args.output_dir)
    print(f"      → {source_path.name}")

    # Nombre de salida
    output_name = args.output_name or f"{source_path.stem}_annotated.mp4"
    output_path = args.output_dir / output_name

    # --duration tiene prioridad sobre --end-sec
    end_sec = args.end_sec
    if args.duration is not None:
        end_sec = args.start_sec + args.duration

    cfg = PipelineConfig(
        source=source_path,
        output_path=output_path,
        mode=args.mode,
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        classes=args.classes,
        device=args.device,
        imgsz=args.imgsz,
        tracker=args.tracker,
        faces_dir=args.faces_dir,
        face_tolerance=args.face_tolerance,
        draw_mode=args.draw,
        thickness=args.thickness,
        start_sec=args.start_sec,
        end_sec=end_sec,
        stride=args.stride,
        text_prompt=args.text_prompt,
        save_json=args.save_json,
        save_crops=args.save_crops,
        fps=args.fps,
    )

    print(f"[2/3] Pipeline: mode={cfg.mode} model={Path(cfg.model_path).name} "
          f"device={cfg.device} draw={cfg.draw_mode}")
    stats = run_pipeline(cfg)

    print(f"[3/3] Completado → {output_path}")
    print(f"      frames={stats.frames_processed}  detecciones={stats.total_detections}  "
          f"tracks_unicos={stats.unique_tracks}  tiempo={stats.elapsed_sec:.1f}s  "
          f"fps={stats.fps:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
