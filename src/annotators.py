"""Anotadores: dibujo de cajas, labels, trails y blur sobre frames."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from .detectors import Detection


def detections_to_sv(dets: list[Detection]) -> sv.Detections:
    """Convierte nuestra lista de Detection a sv.Detections."""
    if not dets:
        return sv.Detections.empty()
    xyxy = np.array([d.bbox for d in dets], dtype=np.float32)
    conf = np.array([d.conf for d in dets], dtype=np.float32)
    class_id = np.array([d.class_id for d in dets], dtype=int)
    tracker_id = np.array(
        [d.track_id if d.track_id is not None else -1 for d in dets], dtype=int
    )
    has_tracker = (tracker_id >= 0).any()
    return sv.Detections(
        xyxy=xyxy,
        confidence=conf,
        class_id=class_id,
        tracker_id=tracker_id if has_tracker else None,
    )


def _label_for(det: Detection) -> str:
    parts: list[str] = []
    if det.identity:
        parts.append(det.identity)
    elif det.track_id is not None:
        parts.append(f"ID {det.track_id}")
    else:
        parts.append(det.class_name)
    parts.append(f"{det.conf:.2f}")
    return " ".join(parts)


class FrameAnnotator:
    """
    Encapsula box + label (+ trace opcional + blur opcional).

    draw_mode:
      'box'           -> solo cajas
      'label'         -> cajas + etiquetas (default para detect/track/identify)
      'trace'         -> cajas + etiquetas + trayectorias
      'blur'          -> pixelación de la zona (modo privacidad)
    """

    def __init__(self, draw_mode: str = "label", thickness: int = 2):
        self.draw_mode = draw_mode
        self.box_annotator = sv.BoxAnnotator(thickness=thickness)
        self.label_annotator = sv.LabelAnnotator(
            text_scale=0.5,
            text_thickness=1,
            text_padding=3,
        )
        self.trace_annotator = sv.TraceAnnotator(thickness=thickness, trace_length=30)

    def annotate(self, frame: np.ndarray, dets: list[Detection]) -> np.ndarray:
        if self.draw_mode == "blur":
            return self._blur(frame, dets)

        sv_dets = detections_to_sv(dets)
        if len(sv_dets) == 0:
            return frame

        out = self.box_annotator.annotate(scene=frame.copy(), detections=sv_dets)

        if self.draw_mode in ("label", "trace"):
            labels = [_label_for(d) for d in dets]
            out = self.label_annotator.annotate(
                scene=out, detections=sv_dets, labels=labels
            )

        if self.draw_mode == "trace" and sv_dets.tracker_id is not None:
            out = self.trace_annotator.annotate(scene=out, detections=sv_dets)

        return out

    @staticmethod
    def _blur(frame: np.ndarray, dets: list[Detection]) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]
        for det in dets:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            # Recorte superior (aprox cabeza): 1/3 superior del bbox
            head_y2 = y1 + (y2 - y1) // 3
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w, x2); head_y2 = min(h, head_y2)
            if x2 <= x1 or head_y2 <= y1:
                continue
            roi = out[y1:head_y2, x1:x2]
            if roi.size == 0:
                continue
            # Pixelación: downscale + upscale
            small = cv2.resize(roi, (max(1, (x2 - x1) // 12), max(1, (head_y2 - y1) // 12)))
            out[y1:head_y2, x1:x2] = cv2.resize(small, (x2 - x1, head_y2 - y1), interpolation=cv2.INTER_NEAREST)
        return out
