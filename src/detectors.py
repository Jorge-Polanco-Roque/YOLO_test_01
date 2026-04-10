"""Detectores de objetos: YOLOv8 (closed-set) y Grounding DINO (open-vocab, Fase 4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Detection:
    """Una detección individual en un frame."""
    bbox: tuple[float, float, float, float]  # xyxy
    conf: float
    class_id: int
    class_name: str
    track_id: int | None = None
    identity: str | None = None


class YOLOv8Detector:
    """Wrapper sobre ultralytics.YOLO para detección de personas (o clases COCO)."""

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        conf: float = 0.35,
        iou: float = 0.5,
        classes: list[int] | None = None,
        device: str = "auto",
        imgsz: int = 640,
    ):
        from ultralytics import YOLO

        # Si el archivo no existe, ultralytics descarga el default weight
        model_arg = model_path if Path(model_path).exists() else Path(model_path).name
        self.model = YOLO(model_arg)
        self.conf = conf
        self.iou = iou
        self.classes = classes if classes is not None else [0]  # 0 = person
        self.device = self._resolve_device(device)
        self.imgsz = imgsz

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detección sobre un frame BGR (formato OpenCV)."""
        results = self.model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            classes=self.classes,
            device=self.device,
            imgsz=self.imgsz,
            verbose=False,
        )
        r = results[0]
        dets: list[Detection] = []
        if r.boxes is None or len(r.boxes) == 0:
            return dets
        names = r.names
        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            dets.append(Detection(
                bbox=tuple(xyxy),
                conf=conf,
                class_id=cls_id,
                class_name=names.get(cls_id, str(cls_id)),
            ))
        return dets

    def track(self, frame: np.ndarray, tracker: str = "bytetrack.yaml") -> list[Detection]:
        """Detección + tracking con ByteTrack/BoT-SORT (Fase 2)."""
        results = self.model.track(
            frame,
            conf=self.conf,
            iou=self.iou,
            classes=self.classes,
            device=self.device,
            imgsz=self.imgsz,
            tracker=tracker,
            persist=True,
            verbose=False,
        )
        r = results[0]
        dets: list[Detection] = []
        if r.boxes is None or len(r.boxes) == 0:
            return dets
        names = r.names
        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            track_id = int(box.id[0].item()) if box.id is not None else None
            dets.append(Detection(
                bbox=tuple(xyxy),
                conf=conf,
                class_id=cls_id,
                class_name=names.get(cls_id, str(cls_id)),
                track_id=track_id,
            ))
        return dets


class GroundingDinoDetector:
    """
    Detección open-vocabulary guiada por texto (Fase 4).

    Usa el modelo Grounding DINO de IDEA-Research vía HuggingFace transformers.
    Ejemplo de prompt: "a person riding a bicycle. a person wearing a red jacket."
    Los prompts deben ir en inglés y separados por ". ".
    """

    def __init__(
        self,
        text_prompt: str,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        device: str = "auto",
    ):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

        self.text_prompt = self._normalize_prompt(text_prompt)
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.device = YOLOv8Detector._resolve_device(device)

        print(f"[GroundingDINO] Cargando {model_id} en {self.device}...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(
            self.device
        )
        self.model.eval()
        print(f"[GroundingDINO] Listo. prompt='{self.text_prompt}'")

    @staticmethod
    def _normalize_prompt(prompt: str) -> str:
        # Grounding DINO espera prompts en minúsculas terminando con "."
        prompt = prompt.strip().lower()
        if not prompt.endswith("."):
            prompt += "."
        return prompt

    def detect(self, frame: np.ndarray) -> list[Detection]:
        import torch
        from PIL import Image

        # BGR → RGB → PIL
        image = Image.fromarray(frame[:, :, ::-1])
        inputs = self.processor(
            images=image, text=self.text_prompt, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]

        dets: list[Detection] = []
        for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
            x1, y1, x2, y2 = box.cpu().numpy().tolist()
            dets.append(Detection(
                bbox=(x1, y1, x2, y2),
                conf=float(score.item()),
                class_id=0,
                class_name=str(label),
            ))
        return dets

    def track(self, frame: np.ndarray, tracker: str = "bytetrack.yaml") -> list[Detection]:
        """
        Grounding DINO no tiene tracking integrado. Devolvemos solo detecciones
        (sin track_id). El pipeline debe manejar este caso.
        """
        return self.detect(frame)
