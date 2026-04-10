#!/usr/bin/env python3
"""
Enrolla una cara en la galería copiando (y validando) una imagen a faces/.

Uso:
    python enroll_face.py <nombre> <ruta_imagen> [--faces-dir DIR]
    python enroll_face.py ana ./fotos/ana.jpg
    python enroll_face.py luis ./fotos/luis_perfil.jpg --faces-dir ./faces
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description="Enrolla una cara en la galería.")
    p.add_argument("nombre", help="Identidad a asignar (ej: 'ana')")
    p.add_argument("imagen", type=Path, help="Ruta a la imagen con la cara")
    p.add_argument("--faces-dir", type=Path, default=Path("./faces"))
    args = p.parse_args()

    if not args.imagen.exists():
        sys.exit(f"Error: imagen no encontrada: {args.imagen}")

    import face_recognition
    image = face_recognition.load_image_file(str(args.imagen))
    locations = face_recognition.face_locations(image)
    if not locations:
        sys.exit(f"Error: no se detectó ninguna cara en {args.imagen}")
    if len(locations) > 1:
        print(f"Advertencia: se detectaron {len(locations)} caras, "
              f"se usará la más grande al hacer encoding.")

    args.faces_dir.mkdir(parents=True, exist_ok=True)

    # Si ya existe un archivo con el mismo nombre, añadir sufijo
    ext = args.imagen.suffix.lower()
    target = args.faces_dir / f"{args.nombre}{ext}"
    idx = 1
    while target.exists():
        idx += 1
        target = args.faces_dir / f"{args.nombre}_{idx}{ext}"

    shutil.copy2(args.imagen, target)
    print(f"✓ Enrollado: {args.nombre} → {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
