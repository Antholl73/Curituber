# Curituber — Guía de Arquitectura y Desarrollo

## 1. Visión y Restricciones Técnicas

**Curituber** es una herramienta de *character swap* 3D en tiempo real desde **una sola imagen de referencia** enfocada en **modo avatar** (fondo transparente o chroma para streaming/video), capaz de operar tanto en **cuerpo completo (baile 360°)** como en **solo torso (sentado frente a la cámara)** con **bajo consumo de RAM y VRAM**.

- **Entorno objetivo de referencia:** Linux (CachyOS / Wayland en Niri), Python 3.12 (`uv`), GPU básica (4 GB VRAM, ej. RTX 3050 Mobile con CUDA/ONNX Runtime).
- **Principio arquitectónico central ("One-Shot Setup + Render Ligero"):**
  1. **Fase de importación (1 vez):** Todo modelo pesado de imagen a 3D (`isnet-general-use.onnx`, `depth_anything_v2_vits.onnx`) corre una sola vez para generar/cachear el avatar riggeado y su textura trasera; luego se descarga de memoria antes de iniciar la captura en vivo.
  2. **Fase en vivo (tiempo real):** Prohibido correr modelos generativos/difusión por frame. Solo corren trackers ligeros (MediaPipe Tasks en CPU + lip-sync en `sounddevice`) y renderizado 3D en GPU (`GLFW + ModernGL`).
- **Presupuesto en tiempo real:** Mantener el bucle vivo con cero asignaciones innecesarias por frame (buffers NumPy pre-asignados), apuntando a `< 400–500 MB` de RAM RSS durante el tracking/renderizado.

---

## 2. Arquitectura Modular y Grafo de Dependencias

El código vive bajo `src/curituber/` organizado en capas con **dependencias estrictamente unidireccionales** (de arriba hacia abajo, sin ciclos ni acoplamiento cruzado):

```text
app/  ──▶  capture/  ──▶  core/
 │            │              ▲
 ▼            │              │
render/ ──────┴────▶ retarget/
 │                           │
 ▼                           │
tracking/ ──▶ assets/ ───────┘
```

### Mapa de módulos actuales

| Paquete | Responsabilidad | Archivos |
| :--- | :--- | :--- |
| `core/` | Contratos compartidos (`TrackingFrame`, `AvatarPose`, `PostureState`, `MicState`, `CalibrationState`), `Protocol`s (`FrameSource`, `AudioMouthSource`, `TrackingPipeline`), topología MediaPipe/ARKit, álgebra 3D (cuaterniones/matrices) y filtros `OneEuroFilter`/`VectorOneEuroFilter`. **No importa** `mediapipe.tasks` ejecutables, `cv2`, `glfw` ni `moderngl` en `types.py`/`filters.py`/`math3d.py`. | [types.py](src/curituber/core/types.py), [topology.py](src/curituber/core/topology.py), [filters.py](src/curituber/core/filters.py), [math3d.py](src/curituber/core/math3d.py) |
| `assets/` | Descarga atómica, rutas (`CURITUBER_MODELS_DIR` / `models/`), generación determinista del maniquí `.glb` en `cache/` y verificación de modelos `.task` y `.onnx`. | [models.py](src/curituber/assets/models.py), [mannequin.py](src/curituber/assets/mannequin.py) |
| `capture/` | Fuentes de entrada de hardware con buffers reutilizables (`WebcamCapture` V4L2 con captura asíncrona `buffersize=2` y control anti-*motion blur*, más `MicLipSync` por `sounddevice`). | [camera.py](src/curituber/capture/camera.py), [audio.py](src/curituber/capture/audio.py) |
| `tracking/` | Inferencia paralela sobre frames RGB (`PoseLandmarker`, `HandTracker` 2×2 anti-cruce, `FaceTracker` con *Hold & Decay*), coherencia mano→brazo al cruzarlos (`ArmFusion`, `PoseWristGuard`), postura/hombros/cadera (`PostureAnalyzer`) y detección de oclusión cruzada (`OcclusionDetector`). | [posture.py](src/curituber/tracking/posture.py), [hands.py](src/curituber/tracking/hands.py), [arm_fusion.py](src/curituber/tracking/arm_fusion.py), [arm_slot.py](src/curituber/tracking/arm_slot.py), [wrist_guard.py](src/curituber/tracking/wrist_guard.py), [face.py](src/curituber/tracking/face.py), [occlusion.py](src/curituber/tracking/occlusion.py), [pipeline.py](src/curituber/tracking/pipeline.py) |
| `retarget/` | Esqueleto canónico (`CANONICAL_BONES`), primitivas IK 2-huesos (`ik.py`), objetivo 3D de muñeca/profundidad/nuca (`wrist_target.py`) y `HumanoidRetargeter`: convierte `TrackingFrame` en pose 3D, giro 360° y mezcla sentado/cuerpo completo. | [skeleton.py](src/curituber/retarget/skeleton.py), [ik.py](src/curituber/retarget/ik.py), [wrist_target.py](src/curituber/retarget/wrist_target.py), [solver.py](src/curituber/retarget/solver.py) |
| `render/` | Ventana nativa Wayland/X11 (`GlfwWindow` + `moderngl` con framebuffer transparente), cargador `.glb` (`load_glb_avatar`), skinning 3D en GPU (`SkinnedAvatarRenderer`), quad fullscreen y overlay 2D. | [window.py](src/curituber/render/window.py), [glb_loader.py](src/curituber/render/glb_loader.py), [avatar_scene.py](src/curituber/render/avatar_scene.py), [video_quad.py](src/curituber/render/video_quad.py), [overlay.py](src/curituber/render/overlay.py) |
| `app/` | Orquestación de casos de uso (`track_runner.py`, `avatar_runner.py`) y CLI (`curituber`). | [track_runner.py](src/curituber/app/track_runner.py), [avatar_runner.py](src/curituber/app/avatar_runner.py), [cli.py](src/curituber/app/cli.py) |

### Expansión prevista (Hitos 3–5)

Los próximos módulos se enchufan encima de `core.types.TrackingFrame` y `render.glb_loader.SkinnedAvatarAsset` sin romper `capture/`, `tracking/` ni `retarget/`:

- `src/curituber/avatar/` *(Hito 3–4)*: Pipeline *One-Shot* (`isnet-general-use.onnx` + `depth_anything_v2_vits.onnx`), ajuste de proporciones de maniquí base, proyección frontal, síntesis de textura trasera/nuca y caché local en `cache/`.
- `src/curituber/output/` *(Hito 5)*: Salida hacia cámara virtual (`pyvirtualcam` / `v4l2loopback`) y utilidades de streaming para OBS.

---

## 3. Reglas de Diseño y Escalabilidad

1. **Separar cálculo de IO/render:** `tracking/` nunca abre ventanas ni lee cámaras directamente; solo procesa `np.ndarray` RGB y devuelve `TrackingFrame`. Esto permite cambiar la fuente de entrada (webcam, video pregrabado, pruebas unitarias) sin tocar el tracker.
2. **Reutilización de buffers en bucles calientes:** Toda estructura que se actualice a 30–60 FPS (buffers RGB, arrays de landmarks, texturas GPU, estado de audio) debe pre-asignarse al inicializar y actualizarse *in-place*.
3. **MediaPipe Tasks API moderna:** Usar exclusivamente `mediapipe.tasks.python.vision` (`PoseLandmarker`, `HandLandmarker`, `FaceLandmarker`) en `RunningMode.VIDEO` con `.task` locales en `models/`. No usar `mp.solutions` (eliminado en versiones modernas de `mediapipe`).
4. **ONNX Runtime sin PyTorch en producción:** Para inferencia neural (IS-Net, Depth Anything V2 Small) usar `onnxruntime-gpu` con fallback automático a CPU, descargando sesiones de memoria al terminar la importación del avatar.
5. **Módulos pequeños y cohesivos:** Mantener cada archivo enfocado en una única responsabilidad (~80–250 líneas). Evitar duplicación entre lado izquierdo/derecho o entre renderizadores usando clases/slots parametrizados (ej. `_HandSlot`).

---

## 4. Estado de Hitos

- [x] **Hito 1:** Captura V4L2 + Tracker 3D (Cuerpo 33 pts + Cadera/Torsión + Manos 21×2 + Cara 478 pts / 51 blendshapes) + Lip-sync híbrido por micrófono + Ventana GLFW/ModernGL + Calibración (`C`).
- [x] **Hito 2:** Motor de retargeting 3D (posiciones → cuaterniones, giro 360° y mezcla suave sentado/cuerpo completo) + render de maniquí `.glb` con fondo transparente.
- [ ] **Hito 3:** Conversor *One-Shot* Imagen → Avatar 3D cacheado (IS-Net + Depth Anything V2 Small + ajuste de proporciones + síntesis de parte trasera/nuca).
- [ ] **Hito 4:** Expresividad facial sobre la malla generada (ojos/mirada/boca/lip-sync).
- [ ] **Hito 5:** Salida a cámara virtual (`v4l2loopback` / `pyvirtualcam`), integración OBS en Niri y perfilado final de memoria.

---

## 5. Comandos Útiles y Convenciones

- **Instalar / sincronizar entorno (Python 3.12):**
  ```bash
  uv sync
  ```
- **Ejecutar pruebas unitarias:**
  ```bash
  .venv/bin/pytest -v
  ```
- **Probar tracker / avatar 3D en vivo:**
  ```bash
  .venv/bin/curituber track
  .venv/bin/curituber avatar --show-cam
  .venv/bin/curituber avatar --headless --frames 30
  ```
- **Convención de commits:** Usar prefijos con barra (`feat/...`, `fix/...`, `refactor/...`, `chore/...`, `test/...`, `docs/...`).
- **Archivos pesados fuera de Git:** `models/`, `cache/`, `.venv/`, `*.onnx`, `*.task`, `*.glb`, `*.vrm` deben permanecer ignorados en `.gitignore`.
