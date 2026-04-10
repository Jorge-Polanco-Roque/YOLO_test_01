"""Identificación facial contra una galería enrollada."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .detectors import Detection


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FaceGallery:
    """
    Galería de caras enrolladas. Carga imágenes de un directorio, extrae
    encodings con face_recognition y ofrece matching frame-a-frame.

    Convención: cada imagen <nombre>.jpg define una identidad <nombre>.
    Si hay varias fotos de la misma persona, usar <nombre>_1.jpg, <nombre>_2.jpg...
    (todo lo anterior al primer "_" se toma como nombre).
    """

    def __init__(self, names: list[str], encodings: list[np.ndarray], tolerance: float):
        self.names = names
        self.encodings = encodings
        self.tolerance = tolerance
        self._cache: dict[int, str] = {}  # track_id -> identity

    @classmethod
    def from_dir(cls, faces_dir: Path, tolerance: float = 0.6) -> "FaceGallery":
        import face_recognition

        names: list[str] = []
        encodings: list[np.ndarray] = []

        files = sorted(
            f for f in faces_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS
        )
        if not files:
            print(f"[FaceGallery] Advertencia: directorio vacío: {faces_dir}")

        for img_path in files:
            name = img_path.stem.split("_")[0]
            image = face_recognition.load_image_file(str(img_path))
            face_encs = face_recognition.face_encodings(image, model="large")
            if not face_encs:
                print(f"[FaceGallery] Sin cara detectada en {img_path.name}, omitido.")
                continue
            names.append(name)
            encodings.append(face_encs[0])
            print(f"[FaceGallery] Enrollado: {name} ← {img_path.name}")

        print(f"[FaceGallery] {len(encodings)} identidades cargadas. tolerance={tolerance}")
        return cls(names=names, encodings=encodings, tolerance=tolerance)

    def _identify_encoding(self, encoding: np.ndarray) -> str | None:
        if not self.encodings:
            return None
        import face_recognition
        distances = face_recognition.face_distance(self.encodings, encoding)
        best_idx = int(np.argmin(distances))
        if distances[best_idx] <= self.tolerance:
            return self.names[best_idx]
        return None

    def annotate(self, frame: np.ndarray, dets: list[Detection]) -> None:
        """
        Para cada detección con track_id, intenta asignar una identidad.
        Muta `dets` in-place escribiendo det.identity.

        Estrategia:
          1. Reutilizar identidades cacheadas por track_id.
          2. Si alguna detección no tiene identidad, ejecutar face_recognition
             sobre el frame completo una sola vez y asignar cada cara al bbox
             YOLO que la contiene.
        """
        if not self.encodings:
            return

        import face_recognition

        # 1) Cache hit
        pending_dets: list[Detection] = []
        for det in dets:
            if det.track_id is not None and det.track_id in self._cache:
                det.identity = self._cache[det.track_id]
            else:
                pending_dets.append(det)

        if not pending_dets:
            return

        # 2) Detección de caras en el frame completo
        # dlib requiere un ndarray C-contiguo; ::-1 produce stride negativo
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        try:
            locations = face_recognition.face_locations(
                rgb, number_of_times_to_upsample=1
            )
        except Exception:
            return
        if not locations:
            return

        try:
            encodings = face_recognition.face_encodings(
                rgb, known_face_locations=locations, model="large"
            )
        except Exception:
            return

        # 3) Asignar cada cara al bbox YOLO que la contiene
        for (top, right, bottom, left), encoding in zip(locations, encodings):
            identity = self._identify_encoding(encoding)
            if identity is None:
                continue
            face_cx = (left + right) / 2
            face_cy = (top + bottom) / 2

            for det in pending_dets:
                if det.identity is not None:
                    continue
                x1, y1, x2, y2 = det.bbox
                if x1 <= face_cx <= x2 and y1 <= face_cy <= y2:
                    det.identity = identity
                    if det.track_id is not None:
                        self._cache[det.track_id] = identity
                    break
