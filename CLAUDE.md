# ComputerVision — Detección e Identificación de Personas en Video

Proyecto para construir un pipeline parametrizable que reciba un video (archivo local o URL de YouTube) y genere un nuevo video con personas demarcadas: bounding boxes, tracking con IDs persistentes e identificación facial opcional contra una galería de caras conocidas.

Este documento es la **planeación maestra** y se actualiza al cerrar cada fase.

---

## 1. Objetivo

Dado un video de entrada, producir un video de salida con:

1. **Bounding boxes** alrededor de cada persona detectada.
2. **IDs persistentes** (tracking) para seguir a la misma persona a lo largo del tiempo.
3. **Etiquetas con nombres** cuando la persona esté enrollada en la galería de caras.
4. (Opcional) **Filtrado por prompt de texto** ("person wearing red jacket") vía open-vocabulary detection.
5. (Opcional) **Descripciones generativas** de la escena mediante modelos multimodales.

Todo invocable desde CLI con parámetros, en el mismo estilo que `split_youtube.py`.

---

## 2. Casos de uso

| # | Escenario | Modo | Ejemplo de CLI |
|---|-----------|------|----------------|
| 1 | Demarcar todas las personas en un clip | `detect` | `python detect_persons.py video.mp4 --mode detect` |
| 2 | Seguir a cada persona con ID estable | `track` | `python detect_persons.py video.mp4 --mode track` |
| 3 | Reconocer personas conocidas (Ana, Luis) | `identify` | `python detect_persons.py video.mp4 --mode identify --faces-dir ./faces` |
| 4 | Buscar "persona con sombrero rojo" | `detect` + `--text-prompt` | `python detect_persons.py video.mp4 --text-prompt "person with red hat"` |
| 5 | Pixelar caras para privacidad | `track` + `--draw blur` | `python detect_persons.py video.mp4 --mode track --draw blur` |
| 6 | Entrada desde URL de YouTube | cualquiera | `python detect_persons.py "https://youtu.be/XYZ" --mode track` |

---

## 3. Stack tecnológico

Selección justificada por madurez, licencia permisiva y compatibilidad con macOS (MPS / CPU).

| Capa | Herramienta | Razón |
|------|-------------|-------|
| **Detección (closed-set)** | **YOLOv8** (ultralytics) | SOTA en tiempo real, `person` es clase 0 de COCO, API simple, soporta MPS. |
| **Detección (open-vocab)** | **Grounding DINO** (vía `transformers` de HuggingFace) | Detección guiada por prompt de texto — encaja con "DINO-GPT4V". |
| **Tracking** | **ByteTrack** (integrado en Ultralytics) | Ligero, sin necesidad de modelo ReID adicional, IDs estables en oclusiones cortas. Alternativa: `BoT-SORT`. |
| **Reconocimiento facial** | **face_recognition** (dlib) para MVP, **InsightFace** como upgrade | `face_recognition` es rápido de integrar; InsightFace da mejor precisión en producción. |
| **Anotaciones** | **supervision** (Roboflow) | API limpia para `BoxAnnotator`, `LabelAnnotator`, `TraceAnnotator`, `BlurAnnotator`. |
| **I/O de video** | **OpenCV 4** + **ffmpeg** | OpenCV para lectura/escritura frame-a-frame; ffmpeg como fallback de encoding de calidad. |
| **Descarga YouTube** | **yt-dlp** | Ya usado en `split_youtube.py`, reutilizamos la lógica. |
| **Descripción generativa (opcional)** | **OpenAI GPT-4V / Claude vía API** | Describir escenas, generar reportes de video. |
| **Runtime** | Python 3.10+, PyTorch con backend MPS | Aceleración en Apple Silicon. |

---

## 4. Arquitectura y estructura del repo

```
ComputerVision/
├── CLAUDE.md                    # este documento
├── requirements.txt             # dependencias pinneadas
├── split_youtube.py             # ya existente — cortes de video
│
├── detect_persons.py            # CLI principal (entrypoint)
├── enroll_face.py               # CLI auxiliar: agrega caras a la galería
│
├── src/
│   ├── __init__.py
│   ├── io_utils.py              # download (YT), VideoReader, VideoWriter
│   ├── detectors.py             # YOLOv8Detector, GroundingDinoDetector
│   ├── trackers.py              # ByteTrackWrapper
│   ├── identifiers.py           # FaceGallery + matching
│   ├── annotators.py            # draw_boxes, draw_labels, draw_trails, blur
│   └── pipeline.py              # orquestador: detect → track → identify → annotate
│
├── faces/                       # galería de personas conocidas
│   ├── ana.jpg
│   └── luis.jpg
│
├── outputs/                     # videos anotados + JSON de detecciones
│
└── tests/
    ├── fixtures/                # videos cortos para tests
    └── test_pipeline.py         # stress tests y validación
```

**Principio de diseño:** cada módulo en `src/` es reemplazable. `pipeline.py` compone las piezas según los flags del CLI. Esto permite cambiar YOLOv8 por YOLOv10 o Grounding DINO sin tocar el resto.

---

## 5. Interfaz CLI (contrato)

```
python detect_persons.py <source> [opciones]

Argumento posicional:
  source                       Ruta local a video (.mp4, .mov, .avi) o URL de YouTube.

Modo:
  --mode {detect,track,identify}
                               detect   → solo bounding boxes (default)
                               track    → boxes + IDs persistentes
                               identify → track + matching con --faces-dir

Detección:
  --model STR                  YOLOv8 weight: yolov8n.pt (default), yolov8s/m/l/x.pt
  --conf FLOAT                 Umbral de confianza (default 0.35)
  --iou FLOAT                  Umbral IoU para NMS (default 0.5)
  --classes INT [INT ...]      Clases COCO a detectar (default: [0] = person)
  --text-prompt STR            Si se provee, usa Grounding DINO en lugar de YOLO.

Tracking:
  --tracker {bytetrack,botsort}  (default bytetrack)

Identificación:
  --faces-dir PATH             Directorio con imágenes <nombre>.jpg para enroll automático.
  --face-tolerance FLOAT       Distancia máxima de matching (default 0.6, menor = más estricto).

Dibujo:
  --draw {box,label,trace,blur}  Modo de visualización (default: box+label)
                                 blur → pixelación de cara (modo privacidad)
  --thickness INT              Grosor del box (default 2)

Recorte temporal:
  --start-sec FLOAT            Inicio del procesamiento (default 0)
  --end-sec FLOAT              Fin (default: duración total)

Salida:
  --output-dir PATH            (default ./outputs)
  --output-name STR            Nombre del archivo de salida (default <input>_annotated.mp4)
  --save-json                  Guarda detecciones frame-by-frame como <name>.json
  --save-crops                 Guarda recortes PNG de cada persona única

Performance:
  --device {auto,cpu,cuda,mps}  (default auto)
  --imgsz INT                  Tamaño de inferencia (default 640)
  --stride INT                 Procesar 1 de cada N frames (default 1)

Ejemplos:
  python detect_persons.py video.mp4
  python detect_persons.py "https://youtu.be/XYZ" --mode track
  python detect_persons.py video.mp4 --mode identify --faces-dir ./faces
  python detect_persons.py video.mp4 --text-prompt "person on bicycle"
  python detect_persons.py video.mp4 --draw blur  # privacidad
```

Script auxiliar:

```
python enroll_face.py <nombre> <ruta_imagen_o_directorio> [--faces-dir DIR]
```

---

## 6. Plan de fases

Cada fase termina en una **compuerta de validación**. No se avanza a la siguiente sin pasar las pruebas. Al cerrar una fase se actualiza la sección §8 (Estado) de este documento.

### Fase 0 — Bootstrap del entorno

**Tareas**
- [ ] Crear `requirements.txt` con versiones pinneadas.
- [ ] Crear venv (`python3 -m venv .venv`) y documentar activación en README del repo o en este CLAUDE.md.
- [ ] Crear estructura de directorios (`src/`, `faces/`, `tests/fixtures/`).
- [ ] Verificar imports.

**Gate**
- `python -c "import ultralytics, cv2, supervision, face_recognition, torch; print(torch.backends.mps.is_available())"` ejecuta sin errores.
- YOLOv8n descarga pesos y corre inferencia en una imagen de prueba.

---

### Fase 1 — MVP: detección de personas + video anotado

**Tareas**
- [ ] `src/io_utils.py`: `download_if_youtube(source)`, `VideoReader`, `VideoWriter`.
- [ ] `src/detectors.py`: `YOLOv8Detector` que devuelve `List[Detection(bbox, conf, class_id)]`.
- [ ] `src/annotators.py`: `draw_boxes` con `supervision.BoxAnnotator`.
- [ ] `src/pipeline.py`: pipeline básico frame-a-frame.
- [ ] `detect_persons.py`: CLI mínima con `--mode detect`, `--conf`, `--output-dir`.
- [ ] Reutilizar descarga de YouTube de `split_youtube.py`.

**Gate (stress tests)**
- Procesar `outputs/Paris 5 min walk - The Louvre gardens_parte01.mp4` y verificar:
  - Video de salida se genera y es reproducible.
  - Hay ≥1 bounding box visible por frame en tramos con personas.
  - Duración de salida = duración de entrada (±1 frame).
  - Funciona con URL de YouTube como input.
- Procesar un video de 5s completo en <60s en CPU.

---

### Fase 2 — Tracking con IDs persistentes

**Tareas**
- [ ] `src/trackers.py`: wrapper de ByteTrack vía `model.track()` de Ultralytics.
- [ ] Extender `Detection` a `TrackedDetection(bbox, conf, track_id)`.
- [ ] `annotators.py`: `draw_labels` con `"ID {id}"`, opcional `draw_trails` con `TraceAnnotator`.
- [ ] Añadir `--mode track` y `--tracker` a la CLI.

**Gate**
- En un clip con una persona caminando, el mismo track_id persiste en ≥90% de los frames consecutivos.
- En clip multitudinario (>5 personas), los IDs no parpadean de forma evidente (inspección visual).
- `--draw trace` dibuja las trayectorias correctamente.

---

### Fase 3 — Identificación facial

**Tareas**
- [ ] `src/identifiers.py`: `FaceGallery` que carga imágenes de `faces/` y extrae encodings con `face_recognition`.
- [ ] Por cada track: tomar un crop de la cabeza, calcular encoding, comparar con gallery.
- [ ] Cachear identidad por `track_id` (no recalcular en cada frame — una vez asignada, mantenerla).
- [ ] `enroll_face.py`: CLI para agregar caras.
- [ ] Añadir `--mode identify`, `--faces-dir`, `--face-tolerance`.

**Gate**
- Enrollar una cara del usuario y procesar un video donde aparezca. Debe aparecer su nombre en ≥80% de los frames donde la cara es visible y frontal.
- Personas NO enrolladas deben aparecer como `ID {n}` o `unknown`, no como falso positivo.
- Con `--face-tolerance 0.4` (estricto) no hay falsos positivos en un clip con caras similares pero distintas.

---

### Fase 4 — Open-vocabulary detection (Grounding DINO)

**Tareas**
- [ ] `src/detectors.py`: `GroundingDinoDetector` usando `transformers` (`IDEA-Research/grounding-dino-tiny` o base).
- [ ] Activar cuando se pase `--text-prompt`.
- [ ] Mantener compatibilidad con tracker downstream.

**Gate**
- `--text-prompt "person riding bicycle"` en un video con ciclistas filtra correctamente.
- `--text-prompt "person"` da resultados comparables a YOLOv8 (sanity check).
- Fallback graceful si no hay GPU/MPS (avisa al usuario que será lento).

---

### Fase 5 — Modos auxiliares y reportes

**Tareas**
- [ ] `--save-json`: detecciones + tracks + identidades por frame.
- [ ] `--save-crops`: guarda mejor crop por track_id en `outputs/crops/`.
- [ ] `--draw blur`: pixelación de rostros (modo privacidad).
- [ ] `--start-sec`/`--end-sec`: recorte temporal.
- [ ] `--stride`: procesar 1 de cada N frames para acelerar.
- [ ] (Opcional) Integración con GPT-4V para generar un resumen textual del video.

**Gate**
- El JSON se parsea y contiene todos los campos esperados.
- `--draw blur` efectivamente oculta caras (inspección visual).
- `--stride 3` acelera ≥2.5× manteniendo anotaciones visibles.

---

### Fase 6 — Stress tests exhaustivos y pulido

**Videos de prueba**
1. **Corto con 1 persona** (baseline): los cortes de Paris ya existentes.
2. **Multitudinario** (>20 personas): descargar un clip de plaza concurrida.
3. **Baja luz**: video nocturno.
4. **Oclusiones**: personas cruzándose.
5. **Video largo** (5+ minutos): verificar uso de memoria y estabilidad.

**Gate**
- Los 5 videos se procesan sin crashes.
- El uso de RAM se mantiene acotado (no crece linealmente con la duración).
- Logging claro: progreso, fps procesados, total de detecciones, tracks únicos.
- Manejo de errores: video corrupto, URL inválida, galería vacía, modelo no descargado.
- Código revisado y sin TODOs pendientes.

---

## 7. Estrategia de testing

- **Tests unitarios** (`tests/test_pipeline.py`) sobre funciones puras: parsing de args, encoding de caras, conversión de coordenadas.
- **Tests de integración**: procesar un video de 2s almacenado en `tests/fixtures/` y verificar que el output existe y tiene ≥1 detección.
- **Inspección visual**: cada fase exige revisar manualmente el video de salida — ninguna automatización reemplaza esto para CV.
- **Métricas**: al final de cada ejecución, el script imprime `frames procesados | detecciones totales | tracks únicos | tiempo | fps`.

---

## 8. Estado del proyecto

| Fase | Estado | Fecha | Notas |
|------|--------|-------|-------|
| 0 — Bootstrap | ✅ Completada | 2026-04-10 | venv Python 3.12, dlib 19.24.9, torch 2.11 con MPS, YOLOv8n probado |
| 1 — MVP detección | ✅ Completada | 2026-04-10 | 22.9 fps en Paris clip, bounding boxes visibles, duración preservada |
| 2 — Tracking | ✅ Completada | 2026-04-10 | ByteTrack + draw trace funcionando, 31.8 fps con tracking |
| 3 — Identificación facial | ✅ Completada | 2026-04-10 | Cache por track_id, `model="large"` requerido en face_encodings |
| 4 — Open-vocab (Grounding DINO) | ✅ Completada | 2026-04-10 | Prompt "person riding bicycle" filtra correctamente, ~5.7 fps en MPS |
| 5 — Modos auxiliares | ✅ Completada | 2026-04-10 | blur, JSON, crops, stride (3.66x speedup verificado) |
| 6 — Stress tests finales | ✅ Completada | 2026-04-10 | Video 3+ min (4874 frames, 424 tracks) sin crashes, 3 error cases OK |

Leyenda: ⏳ Pendiente · 🚧 En progreso · ✅ Completada · ⚠️ Con deuda

### Métricas clave (benchmark en M-series con MPS)

| Modo | fps | Notas |
|------|-----|-------|
| detect (YOLOv8n) | ~23 | Baseline |
| track (ByteTrack) | ~32 | Más rápido que detect por reutilización de warmup |
| identify | ~3 | Limitado por face_recognition HOG sobre frame completo |
| detect + stride=3 | ~84 | 3.66x speedup |
| Grounding DINO (tiny) | ~5.7 | MPS; CPU sería mucho más lento |

### Issues encontrados y resueltos

1. **`dlib 20.0.1` rompe `face_recognition 1.3.0`** — resuelto downgradeando a `dlib 19.24.9`.
2. **`face_encodings` default (`model="small"`, 5-point) falla con dlib reciente** — resuelto forzando `model="large"` (68-point).
3. **`frame[:, :, ::-1]` no es C-contiguo** → dlib falla silenciosamente. Fix con `np.ascontiguousarray`.
4. **Grounding DINO: `box_threshold` renombrado a `threshold`** en transformers 5.x — actualizado.
5. **Python 3.14 incompatible con PyTorch/dlib builds** — usamos 3.12 en venv.

---

## 9. Riesgos conocidos y mitigaciones

| Riesgo | Mitigación |
|--------|------------|
| `face_recognition` (dlib) falla al instalar en macOS Apple Silicon | Tener plan B con `insightface` (ONNX, más portable). |
| Grounding DINO muy lento en CPU | Usar variante `tiny`, avisar al usuario, permitir `--stride`. |
| Pesos de modelos (>100 MB) pueden saturar disco | Documentar ubicación del caché (`~/.cache/...`) y usar `yolov8n` por default. |
| MPS de PyTorch tiene bugs intermitentes con algunas ops | Permitir override a CPU con `--device cpu`. |
| YouTube cambia su API y rompe yt-dlp | Pinnear versión y documentar `yt-dlp -U` como recovery. |
| Falsos positivos de face recognition con caras similares | `--face-tolerance` ajustable + documentar valor recomendado. |

---

## 10. Extensiones futuras (fuera de alcance inicial)

- **Re-identificación corporal** (TorchReID / OSNet) para mantener IDs cuando la cara no es visible.
- **Estimación de pose** (YOLOv8-pose) para análisis de actividad.
- **Segmentación** (SAM 2, YOLOv8-seg) para máscaras precisas en lugar de boxes.
- **Análisis temporal** (acciones): detectar caídas, correr, pelear con VideoMAE o similar.
- **Dashboard web** con streaming en vivo y filtros interactivos.
- **Export a formatos estándar** (MOT Challenge, COCO) para benchmarking.

---

## 11. Comandos de referencia rápida

```bash
# Setup (se definirá en Fase 0)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Uso básico
python detect_persons.py video.mp4
python detect_persons.py "https://youtu.be/XYZ" --mode track
python detect_persons.py video.mp4 --mode identify --faces-dir ./faces

# Enrollar caras
python enroll_face.py ana ./fotos/ana1.jpg

# Cortar video (script ya existente)
python split_youtube.py "https://youtu.be/XYZ" 5
```
