# ComputerVision — Detección e Identificación de Personas en Video

Pipeline modular de visión por computadora para **detectar, rastrear e identificar personas** en video, construido con las herramientas más actuales del estado del arte: **YOLOv8**, **ByteTrack**, **face_recognition** y **Grounding DINO**. Recibe un video local o una URL de YouTube y genera un nuevo video con las personas demarcadas, IDs persistentes, nombres (si están enrolados) y trayectorias.

Todo se invoca desde CLI con parámetros — sin código, sin notebooks.

---

## Tabla de contenidos

1. [Características](#características)
2. [Demo rápida](#demo-rápida)
3. [Arquitectura](#arquitectura)
4. [Stack tecnológico](#stack-tecnológico)
5. [Instalación](#instalación)
6. [Guía de uso](#guía-de-uso)
7. [Referencia de CLI](#referencia-de-cli)
8. [Enrolar caras conocidas](#enrolar-caras-conocidas)
9. [Outputs generados](#outputs-generados)
10. [Benchmark de rendimiento](#benchmark-de-rendimiento)
11. [Estructura del proyecto](#estructura-del-proyecto)
12. [Troubleshooting](#troubleshooting)
13. [Extensiones futuras](#extensiones-futuras)

---

## Características

- **Detección de personas en tiempo real** con YOLOv8 (modelos `n`/`s`/`m`/`l`/`x`).
- **Tracking persistente** con ByteTrack o BoT-SORT — IDs estables entre frames incluso con oclusiones cortas.
- **Reconocimiento facial** contra una galería enrolada, con cache por `track_id` para eficiencia.
- **Open-vocabulary detection** con Grounding DINO: filtra por prompt de texto (ej. `"person riding a bicycle"`).
- **Modo privacidad** (blur): pixela caras automáticamente.
- **Descarga directa desde YouTube** vía `yt-dlp`, sin pasos manuales.
- **Control total de rendimiento**: `--fps`, `--stride`, `--imgsz`, `--device` (MPS / CUDA / CPU).
- **Salida enriquecida**: video anotado, JSON con detecciones frame-a-frame y crops por track único.
- **Aceleración hardware**: Apple Silicon (MPS), NVIDIA (CUDA) o CPU fallback.
- **Cortes temporales**: `--start-sec`, `--duration`, `--end-sec`.
- **Manejo graceful de errores**: galería vacía, video corrupto, URL inválida.

---

## Demo rápida

```bash
# Activar entorno
source .venv/bin/activate

# Procesamiento completo con defaults sensatos
# (identify + tracking + trace + JSON + crops)
python detect_persons.py "outputs/mi_video.mp4"

# Desde YouTube
python detect_persons.py "https://youtu.be/dQw4w9WgXcQ"

# Sólo primeros 10 segundos, 1 frame por segundo
python detect_persons.py "video.mp4" --duration 10 --fps 1

# Detectar sólo personas en bicicleta (open-vocab)
python detect_persons.py "video.mp4" --text-prompt "a person riding a bicycle"

# Modo privacidad (pixela caras)
python detect_persons.py "video.mp4" --draw blur
```

---

## Arquitectura

```
                    ┌──────────────────────────────────┐
                    │       detect_persons.py          │
                    │          (CLI + main)            │
                    └──────────────┬───────────────────┘
                                   │
                    ┌──────────────▼───────────────────┐
                    │         src/pipeline.py          │
                    │   (orquestador + stats + JSON)   │
                    └──┬─────────┬────────┬─────────┬──┘
                       │         │        │         │
          ┌────────────▼──┐  ┌───▼────┐  ┌▼──────┐  ┌▼────────┐
          │  detectors    │  │tracker │  │faces  │  │annotator│
          │ YOLOv8 / DINO │  │ByteTr. │  │Gallery│  │supervisn│
          └───────────────┘  └────────┘  └───────┘  └─────────┘
                                   │
                    ┌──────────────▼───────────────────┐
                    │         src/io_utils.py          │
                    │   YouTube DL · Reader · Writer   │
                    └──────────────────────────────────┘
```

Cada módulo es reemplazable de forma independiente. El pipeline compone las piezas según los flags del CLI.

---

## Stack tecnológico

| Capa | Herramienta | Propósito |
|------|-------------|-----------|
| Detección (closed-set) | **Ultralytics YOLOv8** | Detección de personas (y otras clases COCO) en tiempo real. |
| Detección (open-vocab) | **Grounding DINO** (HuggingFace) | Detección guiada por prompt de texto. |
| Tracking | **ByteTrack** / **BoT-SORT** | IDs persistentes entre frames. |
| Reconocimiento facial | **face_recognition** (dlib) | 128-dim face embeddings + matching con galería. |
| Anotación visual | **supervision** (Roboflow) | `BoxAnnotator`, `LabelAnnotator`, `TraceAnnotator`. |
| I/O de video | **OpenCV 4** + **ffmpeg** | Lectura/escritura frame a frame. |
| Descarga YouTube | **yt-dlp** | Descarga mp4 directa, con selección de formato. |
| Runtime | **Python 3.12** + **PyTorch 2.11** | Aceleración MPS en Apple Silicon. |

---

## Instalación

### Requisitos previos

- **macOS** (Apple Silicon o Intel) o **Linux**
- **Python 3.10 – 3.12** (⚠️ Python 3.13/3.14 pueden romper builds de dlib/torch)
- **Homebrew** (macOS) o package manager equivalente
- **CMake** (para compilar dlib)
- **ffmpeg** (para codecs de video)
- Al menos **4 GB de RAM libres**

### Paso 1 — Herramientas del sistema

```bash
# macOS
brew install python@3.12 cmake ffmpeg

# Linux (Debian/Ubuntu)
sudo apt install python3.12 python3.12-venv cmake ffmpeg build-essential
```

### Paso 2 — Clonar y crear entorno virtual

```bash
cd /ruta/al/proyecto
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### Paso 3 — Instalar dependencias

```bash
pip install -r requirements.txt
```

La instalación de `dlib` tarda varios minutos (compila código C++ contra OpenBLAS). Es normal.

> ⚠️ **Importante:** el archivo `requirements.txt` pinnea `dlib<20` porque versiones 20.x rompen `face_recognition`. No lo subas sin este constraint.

### Paso 4 — Verificar instalación

```bash
python -c "
import ultralytics, cv2, supervision, face_recognition, torch
print('ultralytics:', ultralytics.__version__)
print('torch:', torch.__version__, '| mps:', torch.backends.mps.is_available())
"
```

Si todo imprime sin errores, estás listo.

---

## Guía de uso

### Caso 1 — Detección simple

Sólo dibuja cajas alrededor de cada persona:

```bash
python detect_persons.py "video.mp4" --mode detect
```

### Caso 2 — Tracking con IDs persistentes

Cada persona mantiene su ID a lo largo del video:

```bash
python detect_persons.py "video.mp4" --mode track
```

### Caso 3 — Identificación facial

Primero enrolas las caras que quieres reconocer, luego las identificas en video:

```bash
# 1) Enrolar
python enroll_face.py ana ./fotos/ana.jpg
python enroll_face.py luis ./fotos/luis.jpg

# 2) Identificar en video
python detect_persons.py "video.mp4" --mode identify
```

Las caras no enroladas aparecen como `ID {N}` (no como falsos positivos).

### Caso 4 — Búsqueda por descripción (open-vocabulary)

Usa un prompt en **inglés** para filtrar qué buscar:

```bash
python detect_persons.py "video.mp4" --text-prompt "a person wearing a red jacket"
python detect_persons.py "video.mp4" --text-prompt "a person riding a bicycle"
python detect_persons.py "video.mp4" --text-prompt "a child walking"
```

Esto activa Grounding DINO en lugar de YOLOv8. **Nota:** el tracking se deshabilita en este modo.

### Caso 5 — Modo privacidad

Pixela las caras de todas las personas del video:

```bash
python detect_persons.py "video.mp4" --draw blur
```

### Caso 6 — Procesamiento parcial

```bash
# Los primeros 30 segundos
python detect_persons.py "video.mp4" --duration 30

# Segundos 60–90
python detect_persons.py "video.mp4" --start-sec 60 --duration 30

# Sólo 1 frame por segundo (útil para videos largos)
python detect_persons.py "video.mp4" --fps 1
```

### Caso 7 — Desde YouTube

```bash
python detect_persons.py "https://www.youtube.com/watch?v=BZnyQQtC4aE"
```

El video se descarga a `outputs/` y luego se procesa.

---

## Referencia de CLI

### Argumento posicional

| Argumento | Descripción |
|-----------|-------------|
| `source` | Ruta local al video (`.mp4`, `.mov`, `.avi`) o URL de YouTube |

### Modo de operación

| Flag | Default | Descripción |
|------|---------|-------------|
| `--mode {detect,track,identify}` | `identify` | `detect`: solo cajas · `track`: IDs persistentes · `identify`: tracking + reconocimiento facial |

### Detección (YOLOv8)

| Flag | Default | Descripción |
|------|---------|-------------|
| `--model PATH` | `models/yolov8n.pt` | Peso YOLOv8 (`n`/`s`/`m`/`l`/`x`) |
| `--conf FLOAT` | `0.35` | Umbral de confianza |
| `--iou FLOAT` | `0.5` | Umbral IoU para NMS |
| `--classes INT [INT...]` | `[0]` | Clases COCO a detectar (0 = person) |
| `--imgsz INT` | `640` | Tamaño de inferencia |
| `--device {auto,cpu,cuda,mps}` | `auto` | Dispositivo de cómputo |

### Tracking

| Flag | Default | Descripción |
|------|---------|-------------|
| `--tracker {bytetrack,botsort}` | `bytetrack` | Algoritmo de tracking |

### Identificación facial

| Flag | Default | Descripción |
|------|---------|-------------|
| `--faces-dir PATH` | `./faces` | Directorio con imágenes `<nombre>.jpg` |
| `--face-tolerance FLOAT` | `0.6` | Distancia máxima de matching (menor = más estricto) |

### Open-vocabulary (Grounding DINO)

| Flag | Default | Descripción |
|------|---------|-------------|
| `--text-prompt STR` | — | Prompt en **inglés**. Activa Grounding DINO. |

### Dibujo

| Flag | Default | Descripción |
|------|---------|-------------|
| `--draw {box,label,trace,blur}` | `trace` | `box`: solo cajas · `label`: + etiquetas · `trace`: + trayectorias · `blur`: privacidad |
| `--thickness INT` | `2` | Grosor de las cajas |

### Recorte temporal

| Flag | Default | Descripción |
|------|---------|-------------|
| `--start-sec FLOAT` | `0.0` | Segundo de inicio |
| `--end-sec FLOAT` | — | Segundo de fin |
| `--duration FLOAT` | — | Duración en segundos desde `--start-sec` (sobrescribe `--end-sec`) |

### Performance

| Flag | Default | Descripción |
|------|---------|-------------|
| `--stride INT` | `1` | Procesar 1 de cada N frames |
| `--fps FLOAT` | — | Muestrea input y escribe output a este fps (alternativa a `--stride`) |

### Salida

| Flag | Default | Descripción |
|------|---------|-------------|
| `--output-dir PATH` | `./outputs` | Directorio de salida |
| `--output-name STR` | `<input>_annotated.mp4` | Nombre del archivo de salida |
| `--save-json / --no-save-json` | **ON** | Guarda detecciones frame-a-frame en JSON |
| `--save-crops / --no-save-crops` | **ON** | Guarda mejor crop por `track_id` |

---

## Enrolar caras conocidas

Para que el modo `identify` reconozca personas, primero tienes que enrolarlas:

```bash
python enroll_face.py <nombre> <ruta_imagen> [--faces-dir DIR]
```

Ejemplos:

```bash
# Enrolar con imágenes diversas (mejora precisión)
python enroll_face.py ana ./fotos/ana1.jpg
python enroll_face.py ana ./fotos/ana2.jpg  # segunda foto de Ana → se guarda como ana_2.jpg
python enroll_face.py luis ./fotos/luis.jpg

# Ver la galería
ls faces/
# ana.jpg  ana_2.jpg  luis.jpg
```

**Recomendaciones para buenas enrolaciones:**

- Cara **frontal** y bien iluminada.
- Resolución mínima de **150×150 px** para la cara (no el frame completo).
- Sin lentes oscuros, gorros muy bajos, o mascarillas.
- Idealmente 2-3 fotos por persona para robustez.

---

## Outputs generados

Para un input `video.mp4` con los defaults, se generan:

```
outputs/
├── video_annotated.mp4          # Video con cajas + labels + trayectorias
├── video_annotated.json         # Detecciones frame-a-frame
└── video_annotated_crops/       # Mejor crop por track_id
    ├── track_001.jpg
    ├── track_002_ana.jpg        # Si se identificó, añade nombre
    └── track_003.jpg
```

### Formato del JSON

```json
{
  "source": "video.mp4",
  "mode": "identify",
  "text_prompt": null,
  "total_frames": 4874,
  "total_detections": 15091,
  "unique_tracks": 424,
  "frames": [
    {
      "frame": 0,
      "detections": [
        {
          "bbox": [784.84, 517.67, 911.37, 875.74],
          "conf": 0.866,
          "class_id": 0,
          "class_name": "person",
          "track_id": 1,
          "identity": "ana"
        }
      ]
    }
  ]
}
```

---

## Benchmark de rendimiento

Medido sobre un Apple Silicon (MPS) con el modelo `yolov8n.pt`:

| Modo | fps | Notas |
|------|-----|-------|
| `detect` (YOLOv8n) | ~23 | Baseline |
| `track` (ByteTrack) | ~32 | Más rápido por reutilizar warmup |
| `identify` | ~3 | Limitado por `face_recognition` sobre frame completo |
| `detect` + `--stride 3` | ~84 | 3.66× speedup |
| Grounding DINO (tiny) | ~5.7 | CPU sería ~20× más lento |

### Stress test real

- **Video:** 195 segundos (4874 frames @ 1920×1080 @ 25 fps)
- **Modo:** `identify` + `trace` + JSON + crops
- **Resultado:** 15,091 detecciones, 424 tracks únicos, 28 min de procesamiento, sin crashes
- **Memoria:** ~1.5 GB estable (no crece con la duración del video)

---

## Estructura del proyecto

```
ComputerVision/
├── CLAUDE.md                   # Planeación maestra y estado de fases
├── README.md                   # Este archivo
├── requirements.txt            # Dependencias pinneadas
├── .gitignore
│
├── detect_persons.py           # CLI principal
├── enroll_face.py              # CLI para enrolar caras
├── split_youtube.py            # Utilidad aparte: cortar videos de YouTube
│
├── src/
│   ├── __init__.py
│   ├── io_utils.py             # Descarga YT + VideoReader/Writer
│   ├── detectors.py            # YOLOv8Detector + GroundingDinoDetector
│   ├── trackers.py             # (integrado en YOLOv8Detector.track)
│   ├── identifiers.py          # FaceGallery con cache por track_id
│   ├── annotators.py           # FrameAnnotator (box/label/trace/blur)
│   └── pipeline.py             # Orquestador + stats + JSON/crops
│
├── models/                     # Pesos descargados (gitignored)
│   └── yolov8n.pt
│
├── faces/                      # Galería de caras enroladas (gitignored)
│
├── outputs/                    # Videos/JSON/crops generados (gitignored)
│
└── tests/
    └── fixtures/               # Videos pequeños para tests
```

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'cv2'`

Estás usando `python3` del sistema en lugar del venv. Activa el entorno:

```bash
source .venv/bin/activate
python detect_persons.py ...
```

### `TypeError: compute_face_descriptor(): incompatible function arguments`

Tienes `dlib 20.x` que rompe `face_recognition`. Downgrade:

```bash
pip install "dlib<20"
```

### `face_recognition` devuelve 0 caras

Probablemente `dlib` requiere un ndarray C-contiguo. El código ya lo envuelve con `np.ascontiguousarray()`, pero si ves este problema en código custom: asegúrate de no pasar `frame[:, :, ::-1]` directamente.

### YOLO descarga pesos en el cwd

Normal — `ultralytics` descarga `yolov8n.pt` al directorio actual la primera vez. Puedes moverlo a `models/` y usar `--model models/yolov8n.pt`.

### Grounding DINO muy lento

Usa `--stride 5` o `--fps 2` para reducir carga. Asegúrate de estar en MPS/CUDA con `--device mps` o `--device cuda`.

### El video de salida no se reproduce en algunos reproductores

El codec es `mp4v`. Si necesitas compatibilidad más amplia, re-encodea con ffmpeg:

```bash
ffmpeg -i outputs/video_annotated.mp4 -c:v libx264 -pix_fmt yuv420p outputs/video_h264.mp4
```

### La identificación falla aunque la persona está enrolada

- Prueba con `--face-tolerance 0.7` (más permisivo).
- Enrola más fotos de la misma persona con ángulos distintos.
- Verifica que la cara en el video sea de al menos ~80×80 px.

---

## Extensiones futuras

- **Re-identificación corporal** (TorchReID / OSNet) cuando la cara no sea visible.
- **Estimación de pose** (YOLOv8-pose) para análisis de actividad.
- **Segmentación** (SAM 2 / YOLOv8-seg) para máscaras precisas.
- **Detección de acciones temporales** (VideoMAE) — caídas, correr, pelear.
- **Dashboard web** con streaming en vivo.
- **Export a formatos estándar** (MOT Challenge, COCO) para benchmarking.

---

## Licencia y créditos

Proyecto de investigación/prototipado. Usa modelos y librerías de terceros con sus propias licencias:

- **Ultralytics YOLOv8** — AGPL-3.0
- **face_recognition** — MIT
- **dlib** — Boost Software License
- **Grounding DINO** — Apache 2.0
- **supervision** — MIT

Revisa las licencias antes de usar en producción.
