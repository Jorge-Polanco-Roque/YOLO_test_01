"""Orquestador del pipeline: detectar → (track) → (identify) → anotar → escribir."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
from tqdm import tqdm

from .annotators import FrameAnnotator
from .detectors import Detection, GroundingDinoDetector, YOLOv8Detector
from .io_utils import VideoReader, VideoWriter


@dataclass
class PipelineConfig:
    source: Path
    output_path: Path
    mode: str = "detect"  # detect | track | identify
    model_path: str = "models/yolov8n.pt"
    conf: float = 0.35
    iou: float = 0.5
    classes: list[int] | None = None
    device: str = "auto"
    imgsz: int = 640
    tracker: str = "bytetrack"  # bytetrack | botsort
    faces_dir: Path | None = None
    face_tolerance: float = 0.6
    draw_mode: str = "label"
    thickness: int = 2
    start_sec: float = 0.0
    end_sec: float | None = None
    stride: int = 1
    text_prompt: str | None = None  # Activa Grounding DINO (open-vocabulary)
    save_json: bool = False
    save_crops: bool = False
    fps: float | None = None  # Si se provee, muestrea input y escribe output a este fps


@dataclass
class PipelineStats:
    frames_processed: int = 0
    total_detections: int = 0
    unique_tracks: int = 0
    elapsed_sec: float = 0.0

    @property
    def fps(self) -> float:
        return self.frames_processed / self.elapsed_sec if self.elapsed_sec > 0 else 0.0


def run_pipeline(cfg: PipelineConfig) -> PipelineStats:
    if cfg.text_prompt:
        detector = GroundingDinoDetector(
            text_prompt=cfg.text_prompt,
            box_threshold=cfg.conf,
            device=cfg.device,
        )
    else:
        detector = YOLOv8Detector(
            model_path=cfg.model_path,
            conf=cfg.conf,
            iou=cfg.iou,
            classes=cfg.classes,
            device=cfg.device,
            imgsz=cfg.imgsz,
        )
    annotator = FrameAnnotator(draw_mode=cfg.draw_mode, thickness=cfg.thickness)

    # Identificador facial (lazy: solo se crea en modo identify)
    identifier = None
    if cfg.mode == "identify":
        if cfg.faces_dir is None or not cfg.faces_dir.exists():
            print(f"[pipeline] Aviso: --faces-dir no existe ({cfg.faces_dir}), "
                  f"cayendo a modo 'track' sin identificación.")
            cfg.mode = "track"
        else:
            from .identifiers import FaceGallery
            gallery = FaceGallery.from_dir(cfg.faces_dir, tolerance=cfg.face_tolerance)
            if not gallery.encodings:
                print("[pipeline] Aviso: galería vacía, cayendo a modo 'track'.")
                cfg.mode = "track"
            else:
                identifier = gallery

    tracker_yaml = f"{cfg.tracker}.yaml"
    # Grounding DINO no soporta tracking integrado → forzar modo detect
    use_tracking = cfg.mode in ("track", "identify") and not cfg.text_prompt
    if cfg.text_prompt and cfg.mode in ("track", "identify"):
        print("[pipeline] Aviso: --text-prompt deshabilita tracking/identify (Grounding DINO no lo soporta).")

    stats = PipelineStats()
    seen_track_ids: set[int] = set()
    frames_json: list[dict] = [] if cfg.save_json else []
    crops_dir = cfg.output_path.parent / f"{cfg.output_path.stem}_crops"
    saved_crops: dict[int, int] = {}  # track_id -> best area
    t0 = time.time()

    with VideoReader(cfg.source, cfg.start_sec, cfg.end_sec) as reader:
        # Si --fps fue provisto, calcular stride efectivo para muestrear el input
        # a ese rate y escribir el output al mismo rate (playback a tiempo real).
        if cfg.fps is not None and cfg.fps > 0:
            effective_stride = max(1, round(reader.fps / cfg.fps))
            out_fps = reader.fps / effective_stride
        else:
            effective_stride = max(1, cfg.stride)
            out_fps = reader.fps / effective_stride

        with VideoWriter(cfg.output_path, out_fps, reader.width, reader.height) as writer:
            pbar = tqdm(total=len(reader), desc="Procesando", unit="f")
            for i, (frame_idx, frame) in enumerate(reader):
                if effective_stride > 1 and (i % effective_stride) != 0:
                    pbar.update(1)
                    continue

                if use_tracking:
                    dets = detector.track(frame, tracker=tracker_yaml)
                else:
                    dets = detector.detect(frame)

                if identifier is not None:
                    identifier.annotate(frame, dets)

                for d in dets:
                    if d.track_id is not None:
                        seen_track_ids.add(d.track_id)

                if cfg.save_crops:
                    _maybe_save_crops(frame, dets, crops_dir, saved_crops)

                if cfg.save_json:
                    frames_json.append(_dets_to_json(frame_idx, dets))

                annotated = annotator.annotate(frame, dets)
                writer.write(annotated)

                stats.frames_processed += 1
                stats.total_detections += len(dets)
                pbar.update(1)
            pbar.close()

    stats.unique_tracks = len(seen_track_ids)
    stats.elapsed_sec = time.time() - t0

    if cfg.save_json:
        json_path = cfg.output_path.with_suffix(".json")
        with open(json_path, "w") as f:
            json.dump({
                "source": str(cfg.source),
                "mode": cfg.mode,
                "text_prompt": cfg.text_prompt,
                "total_frames": stats.frames_processed,
                "total_detections": stats.total_detections,
                "unique_tracks": stats.unique_tracks,
                "frames": frames_json,
            }, f, indent=2)
        print(f"      JSON: {json_path}")

    if cfg.save_crops and saved_crops:
        print(f"      Crops: {crops_dir} ({len(saved_crops)} tracks)")

    return stats


def _dets_to_json(frame_idx: int, dets: list[Detection]) -> dict:
    return {
        "frame": frame_idx,
        "detections": [
            {
                "bbox": [round(v, 2) for v in d.bbox],
                "conf": round(d.conf, 3),
                "class_id": d.class_id,
                "class_name": d.class_name,
                "track_id": d.track_id,
                "identity": d.identity,
            }
            for d in dets
        ],
    }


def _maybe_save_crops(
    frame, dets: list[Detection], crops_dir: Path, saved: dict[int, int]
) -> None:
    """Guarda el mejor crop (área máxima) por track_id."""
    h, w = frame.shape[:2]
    for det in dets:
        if det.track_id is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        x1 = max(0, x1); y1 = max(0, y1); x2 = min(w, x2); y2 = min(h, y2)
        area = (x2 - x1) * (y2 - y1)
        if area <= 0:
            continue
        if det.track_id in saved and saved[det.track_id] >= area:
            continue
        crops_dir.mkdir(parents=True, exist_ok=True)
        crop = frame[y1:y2, x1:x2]
        suffix = f"_{det.identity}" if det.identity else ""
        cv2.imwrite(str(crops_dir / f"track_{det.track_id:03d}{suffix}.jpg"), crop)
        saved[det.track_id] = area
