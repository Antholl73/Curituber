# Curituber — Guía de Arquitectura y Desarrollo

## 1. Visión y Restricciones Técnicas

**Curituber** es una herramienta de *character swap* 3D en tiempo real desde **una imagen de referencia** (una sola vista, o una hoja con frente, espalda y perfiles) enfocada en **modo avatar** (fondo transparente o chroma para streaming/video), capaz de operar tanto en **cuerpo completo (baile 360°)** como en **solo torso (sentado frente a la cámara)** con **bajo consumo de RAM y VRAM**.

- **Entorno soportado:** Multiplataforma — **Linux** (Arch/CachyOS, Ubuntu/Debian, Fedora en Wayland/X11), **Windows 10/11** y **macOS**, Python 3.12 (`uv`), GPU básica (CUDA en Linux/Windows, DirectML en Windows, CoreML en macOS o fallback automático a CPU).
- **Principio arquitectónico central ("One-Shot Setup + Render Ligero"):**
  1. **Fase de importación (1 vez):** Todo modelo pesado de imagen a 3D (`isnet-general-use.onnx`, `depth_anything_v2_vits.onnx`, `rtmpose-m_humanart_256x192.onnx`) corre una sola vez para generar/cachear el avatar riggeado y su textura trasera; luego se descarga de memoria antes de iniciar la captura en vivo.
  2. **Fase en vivo (tiempo real):** Prohibido correr modelos generativos/difusión por frame. Solo corren trackers ligeros (MediaPipe Tasks en CPU + lip-sync en `sounddevice`) y renderizado 3D en GPU (`GLFW + ModernGL`).
- **Presupuesto en tiempo real:** Mantener el bucle vivo con cero asignaciones innecesarias por frame (buffers NumPy pre-asignados), apuntando a `< 400–500 MB` de RAM RSS durante el tracking/renderizado.

---

## 2. Arquitectura Modular y Grafo de Dependencias

El código vive bajo `src/curituber/` organizado en capas con **dependencias estrictamente unidireccionales** (de arriba hacia abajo, sin ciclos ni acoplamiento cruzado):

```text
app/  ──▶  capture/  ──▶  core/
 │  │         │              ▲
 │  ▼         │              │
 │ render/ ───┴────▶ retarget/
 │  ▲  │                ▲    │
 │  │  ▼                │    │
 │ tracking/ ▶ assets/ ─┴────┴── avatar/
 │  │            ▲                 ▲
 └──┴──▶ video/ ─┴─────────────────┘
```

### Mapa de módulos actuales

| Paquete | Responsabilidad | Archivos |
| :--- | :--- | :--- |
| `core/` | Contratos compartidos (`TrackingFrame`, `AvatarPose`, `PostureState`, `MicState`, `CalibrationState`), `Protocol`s (`FrameSource`, `AudioMouthSource`, `TrackingPipeline`), topología MediaPipe/ARKit, álgebra 3D (cuaterniones/matrices) y filtros `OneEuroFilter`/`VectorOneEuroFilter`. Tareas largas en subproceso con avance `@@progress` y cancelación, comunes a importar y video (`tasks.py`: `run_worker_process`, `ProgressEvent`, `TaskCancelled`). **No importa** `mediapipe.tasks` ejecutables, `cv2`, `glfw` ni `moderngl` en `types.py`/`filters.py`/`math3d.py`/`tasks.py`. | [types.py](src/curituber/core/types.py), [topology.py](src/curituber/core/topology.py), [filters.py](src/curituber/core/filters.py), [math3d.py](src/curituber/core/math3d.py), [tasks.py](src/curituber/core/tasks.py) |
| `assets/` | Descarga atómica, rutas (`CURITUBER_MODELS_DIR` / `models/`), generación determinista del maniquí `.glb` en `cache/` y verificación de modelos `.task` y `.onnx`. | [models.py](src/curituber/assets/models.py), [mannequin.py](src/curituber/assets/mannequin.py) |
| `capture/` | Fuentes de entrada de hardware multiplataforma con buffers reutilizables (`WebcamCapture`: V4L2 en Linux con control anti-*motion blur*, DirectShow/MSMF en Windows, AVFoundation en macOS, captura asíncrona `buffersize=2`, más `MicLipSync` por `sounddevice`). | [camera.py](src/curituber/capture/camera.py), [audio.py](src/curituber/capture/audio.py) |
| `tracking/` | Inferencia paralela sobre frames RGB (`PoseLandmarker`, `HandTracker` 2×2 anti-cruce, `FaceTracker` con *Hold & Decay* y parpadeo automático con ritmo humano en `blink.py`), coherencia mano→brazo al cruzarlos (`ArmFusion`, `PoseWristGuard`), manos juntas al rezar o aplaudir (`JoinedHands`), postura/hombros/cadera (`PostureAnalyzer`) y detección de oclusión cruzada (`OcclusionDetector`). | [posture.py](src/curituber/tracking/posture.py), [hands.py](src/curituber/tracking/hands.py), [joined_hands.py](src/curituber/tracking/joined_hands.py), [arm_fusion.py](src/curituber/tracking/arm_fusion.py), [arm_slot.py](src/curituber/tracking/arm_slot.py), [wrist_guard.py](src/curituber/tracking/wrist_guard.py), [face.py](src/curituber/tracking/face.py), [occlusion.py](src/curituber/tracking/occlusion.py), [pipeline.py](src/curituber/tracking/pipeline.py) |
| `retarget/` | Esqueleto canónico (`CANONICAL_BONES`), primitivas IK 2-huesos (`ik.py`), objetivo 3D de muñeca/profundidad/nuca (`wrist_target.py`), suavizado adaptativo de transiciones (`smoothing.py`) y `HumanoidRetargeter`: convierte `TrackingFrame` en pose 3D, giro 360° y mezcla sentado/cuerpo completo. | [skeleton.py](src/curituber/retarget/skeleton.py), [ik.py](src/curituber/retarget/ik.py), [wrist_target.py](src/curituber/retarget/wrist_target.py), [smoothing.py](src/curituber/retarget/smoothing.py), [solver.py](src/curituber/retarget/solver.py) |
| `render/` | Ventana nativa Wayland/X11 (`GlfwWindow` con `app_id="curituber"`, modo sin bordes y framebuffer transparente en `moderngl`), cargador `.glb` (`load_glb_avatar` + `FaceRigMeta`), shaders de skinning 3D y animación de ojos (parpadeo) y boca en GPU (`face_shader.py` + `face_glsl_eyes.py` / `face_glsl_mouth.py`, mapa de la cara `face_uv_map.py`), renderizador (`SkinnedAvatarRenderer`), vuelta del avatar en pose A fuera de pantalla para el menú (`turntable.py`), quad fullscreen y overlay 2D. | [window.py](src/curituber/render/window.py), [glb_loader.py](src/curituber/render/glb_loader.py), [face_shader.py](src/curituber/render/face_shader.py), [face_glsl_eyes.py](src/curituber/render/face_glsl_eyes.py), [face_glsl_mouth.py](src/curituber/render/face_glsl_mouth.py), [face_uv_map.py](src/curituber/render/face_uv_map.py), [avatar_scene.py](src/curituber/render/avatar_scene.py), [turntable.py](src/curituber/render/turntable.py), [video_quad.py](src/curituber/render/video_quad.py), [overlay.py](src/curituber/render/overlay.py) |
| `output/` | Salida multiplataforma a cámara virtual (`v4l2loopback` en Linux, OBS Virtual Camera / Unity Capture en Windows y macOS vía `pyvirtualcam` con carga diferida), lector offscreen `OffscreenFrameReader` (0 asignaciones por frame, apto para `--headless --virtual-cam`), detección de SO/distro/compositor (`platform_setup.py`) y guías para OBS. | [v4l2.py](src/curituber/output/v4l2.py), [platform_setup.py](src/curituber/output/platform_setup.py), [virtual_cam.py](src/curituber/output/virtual_cam.py), [\_\_init\_\_.py](src/curituber/output/__init__.py) |
| `avatar/` | Conversión *One-Shot* en un subproceso: recorte (IS-Net), pose para dibujos (RTMPose Human-Art), detección de ojos y boca (`face_features.py`, con `face_landmarks.py`, `face_eyes.py` y `face_box.py`), profundidad, reparto por huesos, pose T, volumen y pintura (de una imagen o de varias vistas), catálogo de caché (`catalog.py`) y `.glb` cacheado con su informe de avisos. Ver el flujo debajo de la tabla. | [pipeline.py](src/curituber/avatar/pipeline.py), [catalog.py](src/curituber/avatar/catalog.py), [_worker.py](src/curituber/avatar/_worker.py), [builder.py](src/curituber/avatar/builder.py), [image_source.py](src/curituber/avatar/image_source.py), [view_sheet.py](src/curituber/avatar/view_sheet.py), [character_views.py](src/curituber/avatar/character_views.py), [vision.py](src/curituber/avatar/vision.py), [matting.py](src/curituber/avatar/matting.py), [reference_pose.py](src/curituber/avatar/reference_pose.py), [face_features.py](src/curituber/avatar/face_features.py), [face_landmarks.py](src/curituber/avatar/face_landmarks.py), [face_eyes.py](src/curituber/avatar/face_eyes.py), [face_box.py](src/curituber/avatar/face_box.py), [pose_points.py](src/curituber/avatar/pose_points.py), [onnx_runner.py](src/curituber/avatar/onnx_runner.py), [silhouette.py](src/curituber/avatar/silhouette.py), [landmarks.py](src/curituber/avatar/landmarks.py), [rest_skeleton.py](src/curituber/avatar/rest_skeleton.py), [parts.py](src/curituber/avatar/parts.py), [skinning.py](src/curituber/avatar/skinning.py), [hand_rig.py](src/curituber/avatar/hand_rig.py), [finger_capsules.py](src/curituber/avatar/finger_capsules.py), [palm_shape.py](src/curituber/avatar/palm_shape.py), [surface.py](src/curituber/avatar/surface.py), [body_grid.py](src/curituber/avatar/body_grid.py), [sculpt.py](src/curituber/avatar/sculpt.py), [side_profile.py](src/curituber/avatar/side_profile.py), [view_align.py](src/curituber/avatar/view_align.py), [views_shaper.py](src/curituber/avatar/views_shaper.py), [charts.py](src/curituber/avatar/charts.py), [views_painter.py](src/curituber/avatar/views_painter.py), [mesh_builder.py](src/curituber/avatar/mesh_builder.py), [character.py](src/curituber/avatar/character.py), [back_texture.py](src/curituber/avatar/back_texture.py), [glb_writer.py](src/curituber/avatar/glb_writer.py), [advice.py](src/curituber/avatar/advice.py) |
| `video/` | Reemplazo offline de personajes en video (*modo Curis*, clips `< 30 s`, presupuesto `<= 2.5 GB` VRAM en GPU de 4 GB): detección de cortes de plano (`scenes.py`), caché reanudable por video (`job.py`) con máscaras a 1 bit por píxel (`masks.py`), E/S y mux de audio `ffmpeg` (`io.py`), subproceso efímero por fase neural (`_worker.py` + `pipeline.py`), máscaras multi-personaje SAM 2.1 Hiera-Tiny 100 % ONNX (`segmentation.py`), borrado de fondo híbrido placa temporal + LaMa ONNX (`inpaint.py`), pose 2D multi-estilo con RTMPose Human-Art, descruce anatómico de brazos y suavizado sin lag (`pose_track.py` + `hand_track.py` + `pose_adapter.py`), profundidad monocular por articulación (`depth.py`), oclusiones de primer plano y orden Z multi-personaje (`occlusion.py`), alineación teleobjetivo cuerpo/cabeza (`align.py`), tinte local suavizado (`lighting.py`) y render ModernGL offscreen (`compositor.py`). | [contracts.py](src/curituber/video/contracts.py), [io.py](src/curituber/video/io.py), [scenes.py](src/curituber/video/scenes.py), [job.py](src/curituber/video/job.py), [masks.py](src/curituber/video/masks.py), [pipeline.py](src/curituber/video/pipeline.py), [_worker.py](src/curituber/video/_worker.py), [segmentation.py](src/curituber/video/segmentation.py), [inpaint.py](src/curituber/video/inpaint.py), [pose_track.py](src/curituber/video/pose_track.py), [hand_track.py](src/curituber/video/hand_track.py), [depth.py](src/curituber/video/depth.py), [occlusion.py](src/curituber/video/occlusion.py), [pose_adapter.py](src/curituber/video/pose_adapter.py), [align.py](src/curituber/video/align.py), [lighting.py](src/curituber/video/lighting.py), [compositor.py](src/curituber/video/compositor.py) |
| `app/` | Orquestación de casos de uso (`track_runner.py`, `avatar_runner.py`), cambio de avatar en vivo bajo demanda (`avatar_switcher.py`), selector interactivo de personajes por plano para video (`video_picker.py` + `video_picker_model.py`, abierto en un subproceso por `picker_process.py` para que SAM 2.1 y CUDA no se queden en la RAM del menú), barra por fases con tiempo restante (o reloj) y Esc dos veces para cancelar, común a importar y video (`progress_ui.py`), detección y activación de la gráfica NVIDIA para ONNX Runtime (`gpu_setup.py`: comprobada en segundo plano al abrir el menú, CUDA y cuDNN incluidos, todo en un subproceso para no cargar sus librerías en el menú, que repara sola el choque con el ONNX Runtime de CPU que deja cada `uv run`; `GpuStatus.action` dice el único arreglo posible —reparar, activar o instalar CUDA— y nada pide reiniciar porque ONNX solo se carga en subprocesos), TUI ligera con recuadros y flechas (`tui.py`; teclado en `keys.py`: cada pantalla empieza con la cola de teclas vacía y las cargas van dentro de `TerminalUI.busy()`, para que lo tecleado mientras se espera no conteste a la pregunta siguiente; errores explicados en palabras claras con el original para verlo o copiarlo a una IA en `friendly_errors.py` + `error_screen.py`; elegir imagen copiándola y pegándola en la terminal (o escribiendo su ruta) con vista previa a la derecha mientras se escribe en `image_picker.py`, con línea editable tecla a tecla en `live_prompt.py`, rutas pegadas en `pasted_path.py`, capacidades de la terminal en `term_caps.py` y dibujo en `preview_panel.py` + `term_preview.py` / `term_sixel.py`; menú repartido en `menu.py` + `menu_base.py` (piezas comunes de todas las pantallas, ver debajo) + pantallas `menu_avatars.py` (en vivo y Mis avatares) / `menu_import.py` (importar y prompts IA) / `menu_video.py` / `menu_setup.py` (cámara y vista, OBS) / `menu_gpu.py` (gráfica y modelos IA); el avatar actual girando a la derecha del menú principal en `model_spin.py`, con sus fotogramas renderizados en un subproceso (`_spin_worker.py`) y guardados por avatar en `cache/turntable/` (`spin_cache.py`); `ai_prompts.py`), editor de puntos del cuerpo, manos, ojos y boca (estado en `points_model.py`, guías de colocación en `points_guides.py`, recuadros de ojos y boca con asas en `points_face.py` + `points_face_draw.py`, ventana en `points_editor.py`) límite de 2 arenas de malloc en Linux al arrancar la CLI, que ahorra RAM sin cambiar nada de lo calculado (`malloc_arenas.py`) y CLI (`curituber`: `menu`, `download-models`, `import-avatar`, `track`, `avatar`, `switch`, `swap-video`). | [track_runner.py](src/curituber/app/track_runner.py), [avatar_runner.py](src/curituber/app/avatar_runner.py), [avatar_switcher.py](src/curituber/app/avatar_switcher.py), [video_picker.py](src/curituber/app/video_picker.py), [video_picker_model.py](src/curituber/app/video_picker_model.py), [picker_process.py](src/curituber/app/picker_process.py), [malloc_arenas.py](src/curituber/app/malloc_arenas.py), [progress_ui.py](src/curituber/app/progress_ui.py), [gpu_setup.py](src/curituber/app/gpu_setup.py), [menu_gpu.py](src/curituber/app/menu_gpu.py), [tui.py](src/curituber/app/tui.py), [keys.py](src/curituber/app/keys.py), [ai_prompts.py](src/curituber/app/ai_prompts.py), [friendly_errors.py](src/curituber/app/friendly_errors.py), [error_screen.py](src/curituber/app/error_screen.py), [image_picker.py](src/curituber/app/image_picker.py), [live_prompt.py](src/curituber/app/live_prompt.py), [preview_panel.py](src/curituber/app/preview_panel.py), [pasted_path.py](src/curituber/app/pasted_path.py), [term_caps.py](src/curituber/app/term_caps.py), [term_preview.py](src/curituber/app/term_preview.py), [term_sixel.py](src/curituber/app/term_sixel.py), [menu.py](src/curituber/app/menu.py), [menu_base.py](src/curituber/app/menu_base.py), [menu_avatars.py](src/curituber/app/menu_avatars.py), [menu_import.py](src/curituber/app/menu_import.py), [menu_video.py](src/curituber/app/menu_video.py), [menu_setup.py](src/curituber/app/menu_setup.py), [model_spin.py](src/curituber/app/model_spin.py), [spin_cache.py](src/curituber/app/spin_cache.py), [_spin_worker.py](src/curituber/app/_spin_worker.py), [points_model.py](src/curituber/app/points_model.py), [points_guides.py](src/curituber/app/points_guides.py), [points_face.py](src/curituber/app/points_face.py), [points_face_draw.py](src/curituber/app/points_face_draw.py), [points_editor.py](src/curituber/app/points_editor.py), [cli.py](src/curituber/app/cli.py) |

### Flujo de importación (`avatar/`)

```text
pipeline (caché + subproceso) ─▶ _worker ─▶ builder
  vision:       image_source → view_sheet (¿hoja de vistas?) → matting → reference_pose
                (+ pose_points a mano) → character_views → profundidad
  proporciones: silhouette → landmarks → rest_skeleton
  malla:        body_grid (parts) → mesh_builder (skinning + surface)
                  manos abiertas: hand_rig → palm_shape + finger_capsules
  aspecto:      character elige Shaper y Painter (contratos en sculpt)
                  una imagen:   TypicalShaper + DualPainter (espalda de back_texture)
                  varias vistas: ViewsShaper (side_profile) + ViewsPainter (view_align, charts)
  salida:       glb_writer (+ avisos de advice)
```

- **Fases y progreso:** `builder.convert_image` avisa al empezar cada fase de `pipeline.IMPORT_STAGES` (recorte/profundidad/pose, proporciones y cara, malla, guardado) por `on_stage`; el subproceso lo pasa como `@@progress` (`--progress`) y `build_or_load_avatar(on_progress=, cancel_event=)` lo convierte en `ProgressEvent` sin % dentro de cada fase. Solo informa: el `.glb` sale idéntico byte a byte. Cancelar corta el subproceso (`ImportCancelled`) y, como `glb_writer` escribe en `.glb.part` y renombra, nunca queda un avatar a medias en el caché.
- **En vivo solo se cargan** `pipeline`, `catalog`, `pose_points`, `image_source` y `glb_writer`. Nada que importe ONNX puede colgar de ellos: lo vigila `test_live_mode_does_not_load_the_import_machinery`.
- **Reparto por cercanía geodésica:** cada celda va al hueso más cercano *caminando por dentro de la silueta* (`parts.py`). No volver a cortar con líneas rectas: una espada alzada acababa siendo cabeza y un muslo abierto, brazo.
- **Cabeza y cuello:** la cara entera, mentón incluido, pesa 100 % en `head`. En la columna del cuello el paso de `neck` a `head` se reparte por todo su largo (al menos 4 cm) y acaba justo bajo el mentón; fuera de ella (melenas, hombreras, cuellos altos) el paso es suave y sube un poco por encima del mentón, porque un corte brusco ahí estira el pelo o levanta la armadura al girar (`pose_trunk` en `skinning.py`). Si la mezcla vuelve a cruzar el mentón en la columna, la barbilla tira del cuello al girar o asentir. El solver reparte el giro 20 % cuello / 80 % cabeza: dar más al cuello retuerce collares y la base del cuello.
- **Manos con dedos 3D:** los dedos son cápsulas (`finger_capsules`) que nacen de la palma de la rejilla. Para que no parezcan palitos clavados en un bloque, la palma se recorta por el arco de los nudillos con el borde movido justo sobre él (no la escalera de celdas), se afina de la muñeca hacia los nudillos hasta el grosor de la raíz del dedo (`palm_shape`), y esa raíz engorda al salir (el pulgar, a lo largo de su metacarpo). La membrana pulgar-índice cuelga del nudillo del pulgar (punto «medio pulgar»), no de su base: si bajara hasta la base quedaría una muesca honda; de su metacarpo solo se recorta la mitad exterior, y la carne de alrededor pesa en el hueso del pulgar para estirarse con él. Si se cambia el grosor de los dedos o de la mano, comprobar de perfil que la palma y la raíz siguen empalmando.
- **Solo se mueve lo localizado:** un brazo o pierna que la pose no encontró se queda pegado al tronco en vez de romper el dibujo (`CharacterLayout.limbs`).
- **Hojas de vistas:** si la imagen trae de 2 a 6 figuras de altura parecida sobre fondo liso, se separan y se reconocen solas por su pose (frente, espalda, perfil izquierdo y derecho); no hay opción que activar. Los perfiles dan el grosor y la pintura de cabeza y piernas (la cabeza se redondea solo de lado a lado y hacia la mandíbula: la coronilla ya la cierra el perfil; si la cabeza va adelantada respecto a los hombros, su contorno y su tope de grosor se cuentan desde su centro y no desde el eje de los hombros, o la cara saldría en punta y sin barbilla; ese centro nunca se mueve hacia atrás, porque alas o melenas engordan el perfil; el redondeo hacia la mandíbula se mide con el ancho de cada fila, no con el del pecho o los pómulos, o se hunden los cachetes; y en el canto de los lados las dos caras pintan lo mismo, o queda una costura); la espalda se alinea hueso a hueso porque la IA nunca repite la pose exacta. Lo que falte se inventa y se avisa.
- **Forma y montaje van separados:** `mesh_builder` no sabe de dónde salen el grosor ni el color. Para otra fuente (p. ej. un modelo 3D local) basta otro `Shaper`/`Painter`.
- **Puntos a mano** (`import-avatar --edit-points`): en una hoja se marcan sobre la figura frontal; se guardan en `cache/points/` por contenido de la imagen y forman parte de la clave de caché.
- **Recuadros de ojos y boca:** en el modo Cara del editor cada ojo y la boca llevan un recuadro con su punto de referencia en el centro; se arrastran las 8 asas para ajustar el tamaño: el del ojo debe cubrir la abertura, de párpado a párpado y de comisura a comisura (se guarda como `"<nombre> tam"` = medio ancho y medio alto en fracciones de la imagen). Un recuadro con clic derecho en su centro queda *ausente* y no se anima. "izq/der" es el lado del personaje (su izquierda cae a la derecha de la imagen). Los puntos guardados antes de existir los ojos se completan con la detección al abrir el editor (`propose_points`).
- **Ojos y boca sobre el mismo modelo:** no se pinta nada nuevo. Al parpadear, la piel que hay sobre el ojo en la textura (con sus pestañas) se estira hacia abajo y la de debajo sube un poco hasta juntarse (`face_glsl_eyes.py`); el ojo entre los dos bordes no se aplasta, se va tapando. La boca habla con la mandíbula, al estilo Half-Life: el mentón baja en 3D como una bisagra, el labio de abajo baja entero y el de arriba apenas sube, y el hueco es oscuro con la lengua y los dientes de arriba en sombra (`face_glsl_mouth.py`). Para leer la textura desde otro punto sin romperla en trozos, al cargar el avatar se rasteriza un mapa "posición en reposo → UV" de la cara (`face_uv_map.py`). Las cajas de ojo de MediaPipe son la abertura del ojo; las estimadas por proporciones se ajustan al dibujo (`fit_to_opening`). En ojos de anime o muñeca muy grandes la caja automática puede quedarse corta: se agranda en el editor. Un ojo marcado como visor oscuro o ausente nunca parpadea. Sin cara detectada, `NaturalBlink` parpadea solo (cierra en ~80 ms, abre en ~170 ms, cada 2–6 s, a veces doble).
- **Al cambiar el resultado de la conversión**, subir `PIPELINE_VERSION` en `pipeline.py` para invalidar los avatares cacheados.
- **Límites conocidos:** con una sola imagen la espalda se inventa a partir del frente; de perfil los brazos tapan el torso, así que sus costados se pintan mezclando frente y espalda; la cara es un relieve suave, no una malla esculpida; los brazos cruzados o delante del cuerpo y los personajes sentados salen deformados; IS-Net falla con fondos complejos (mejor un PNG sin fondo); con fondo liso, los huecos del color del fondo dentro de la cabeza (blancos de los ojos, dientes) se rellenan siempre.

#### Cómo pedir la hoja a una IA de imágenes

> Hoja de referencia del mismo personaje de cuerpo entero, 4 vistas en una fila: de frente, perfil izquierdo, de espaldas y perfil derecho. Pose en A (brazos separados del cuerpo, palmas abiertas, piernas algo separadas), de pie, misma altura y escala en las cuatro, sin armas ni objetos, sin sombras ni texto, fondo blanco liso, luz uniforme, vista ortográfica.

### Flujo de reemplazo en video (`video/` — Modo Curis)

```text
pipeline (caché en cache/video_jobs/ + subproceso por fase) ─▶ _worker
  1. ingesta:     io (metadatos + audio ffmpeg) → scenes (cortes de plano → shots.json)
  2. selección:   app/video_picker (clic en personaje(s) por plano + avatar + cuerpo/cabeza) [subproceso: picker_process]
  3. máscaras:    segmentation (SAM 2.1 Tiny por plano → masks/)        [subproceso GPU ~1.5–2.2 GB]
  4. fondo:       inpaint (LaMa en recorte 512×512 + flujo → clean_bg/) [subproceso GPU ~1.0–1.5 GB]
  5. pose/prof.:  pose_track (RTMPose Human-Art + suavizado sin lag)
                  + depth (Depth Anything V2 Small para oclusiones)     [subproceso GPU < 0.6 GB]
  6. composición: pose_adapter → HumanoidRetargeter → align → compositor
                  (ModernGL render_view RGBA + tinte + profundidad) → io (MP4 + audio original)
```

- **Aislamiento del modo en vivo:** ningún módulo fuera de `app/` importa `video/`, y `video/pipeline.py` nunca importa ONNX en el proceso principal (las fases neurales corren en `_worker.py` en subprocesos efímeros).
- **Presupuesto de 4 GB VRAM:** solo hay un modelo neural cargado por subproceso; al salir devuelve el 100 % de la VRAM al sistema antes de la siguiente fase.
- **Caché reanudable (`cache/video_jobs/<hash>/`):** cada fase guarda sus artefactos (`shots.json` + `shots_params.json`, `targets.json`, `masks/`, `clean_bg/`, `tracks/`, `depth/`), de modo que cambiar de avatar o modo (*cuerpo* / *solo cabeza*) solo repite la composición en segundos. Cada artefacto lleva una firma (`contracts.py`: `prompts_signature`, `mask_signature`, `track_signature`, `clean_bg_signature`, `occlusion_signature`; helpers en `VideoJob`) con todo lo que cambia su contenido (clics, paso, rango del plano, lip-sync), así que nunca se reutiliza uno obsoleto. La vista previa (`preview_frames`) usa un subtrabajo `preview_<N>/` que no toca el caché completo.
- **RAM acotada:** las máscaras se guardan y se usan a 1 bit por píxel (`masks.py`, `PackedMaskSequence`, sin pérdidas; lee también el formato antiguo `masks`) y cada fase desempaqueta solo el frame que usa. SAM 2.1 procesa el plano por bloques si sus keyframes no caben en ~35 % de la RAM libre (`CURITUBER_SAM_MAX_KEYFRAMES` lo fuerza), con los mismos pasos y el mismo resultado; LaMa limpia cada keyframe sobre la marcha y el compositor carga las oclusiones plano a plano.
- **Progreso y cancelación:** los workers escriben `@@progress hechos total` (`--progress`) y `core.tasks.run_worker_process` los lee; `pipeline.swap_video` lo convierte en `ProgressEvent` (`on_stage_progress`) y `app/progress_ui.py` dibuja la barra con tiempo restante. `cancel_event` o Ctrl+C cortan el subproceso (`VideoCancelled`, subclase de `TaskCancelled`) y el MP4 a medias se borra (`FfmpegVideoWriter.abort`).
- **Velocidad sin cambiar el resultado:** sesiones RTMPose/Depth V2 compartidas entre personajes y planos, mezcla del avatar solo en su recuadro (`composite_avatar_rgba_inplace`, idéntica byte a byte), lectura de frames en un hilo aparte (`FramePrefetcher`) y escritura a ffmpeg sin copias. La palanca grande es la gráfica: `app/gpu_setup.py` detecta la NVIDIA y el conflicto `onnxruntime` (CPU) + `onnxruntime-gpu` en un subproceso (el menú no importa ONNX) y lo repara con `uv sync --no-group cpu --extra gpu|cuda` (pantalla `menu_gpu.py`).
- **Multi-estilo y respaldo no humanoide:** `RTMPose Human-Art` sobre el recorte del personaje cubre personas reales, anime, caricaturas y juegos sin cruces entre personajes; si la pose no se detecta (personaje abstracto o plano muy cerrado), `pose_adapter` cae a seguimiento por caja para no romper el plano.

### Expansión futura

Los próximos módulos se enchufan encima de `core.types.TrackingFrame`, `render.glb_loader.SkinnedAvatarAsset` y `output/` sin romper `capture/`, `tracking/` ni `retarget/`.

---

## 3. Reglas de Diseño y Escalabilidad

1. **Separar cálculo de IO/render:** `tracking/` nunca abre ventanas ni lee cámaras directamente; solo procesa `np.ndarray` RGB y devuelve `TrackingFrame`. Esto permite cambiar la fuente de entrada (webcam, video pregrabado, pruebas unitarias) sin tocar el tracker.
2. **Reutilización de buffers en bucles calientes:** Toda estructura que se actualice a 30–60 FPS (buffers RGB, arrays de landmarks, texturas GPU, estado de audio) debe pre-asignarse al inicializar y actualizarse *in-place*.
3. **MediaPipe Tasks API moderna:** Usar exclusivamente `mediapipe.tasks.python.vision` (`PoseLandmarker`, `HandLandmarker`, `FaceLandmarker`) en `RunningMode.VIDEO` con `.task` locales en `models/`. No usar `mp.solutions` (eliminado en versiones modernas de `mediapipe`).
4. **ONNX Runtime sin PyTorch en producción:** Para inferencia neural (IS-Net, Depth Anything V2 Small, RTMPose) usar `onnxruntime-gpu` con fallback automático a CPU, descargando sesiones de memoria al terminar la importación del avatar.
5. **Módulos pequeños y cohesivos:** Mantener cada archivo enfocado en una única responsabilidad (~80–250 líneas). Evitar duplicación entre lado izquierdo/derecho o entre renderizadores usando clases/slots parametrizados (ej. `_HandSlot`).
6. **Pantallas del menú iguales:** toda pantalla se arma con las piezas de `menu_base.py`: `_screen` (recuadro con el contexto arriba y la lista con secciones en mayúsculas debajo), `setting_item` para las opciones (`etiqueta : valor`, ←/→ las cambia), `info_line` para los datos, `back_items` para cerrar con `[0] Volver` y `_run_task` para cualquier trabajo largo (barra por fases, Esc dos veces cancela). Los números son para los pasos y opciones principales y las letras para lo secundario; ←/→ nunca disparan acciones (`_ACTION_ROWS`). Los textos son en español y sin jerga: si un valor interno sale en pantalla, pasa por su tabla de etiquetas (`BG_LABELS`, `FRAMING_LABELS`…).

---

## 4. Estado de Hitos

- [x] **Hito 1:** Captura V4L2 + Tracker 3D (Cuerpo 33 pts + Cadera/Torsión + Manos 21×2 + Cara 478 pts / 51 blendshapes) + Lip-sync híbrido por micrófono + Ventana GLFW/ModernGL + Calibración (`C`).
- [x] **Hito 2:** Motor de retargeting 3D (posiciones → cuaterniones, giro 360° y mezcla suave sentado/cuerpo completo) + render de maniquí `.glb` con fondo transparente.
- [x] **Hito 3:** Conversor *One-Shot* Imagen → Avatar 3D cacheado (IS-Net + RTMPose Human-Art + Depth Anything V2 Small + ajuste de proporciones + síntesis de parte trasera/nuca), con volumen, espalda y costados reales si la imagen es una hoja de vistas.
- [x] **Hito 4:** Expresividad facial sobre la malla generada (detección automática/manual de ojos y boca con recuadros de tamaño editable + animación GPU en tiempo real de parpadeo —por ojo, sobre el mismo modelo—, boca/lip-sync y sonrisa).
- [x] **Hito 5:** Salida a cámara virtual (`v4l2loopback` / `pyvirtualcam` con FBO dedicado sin copias extra y modo `--headless --virtual-cam`), integración OBS en Niri (`app_id="curituber"`, `--borderless`, `stream-setup` y panel en menú) y perfilado final de memoria (`--profile`).
- [x] **Hito 6:** Reemplazo offline de personajes en video (*Modo Curis*, `video/`):
  - [x] **Hito 6.1:** base de video (`io`, `scenes`, `job`), pose 2D multi-estilo sin lag (`RTMPose Human-Art` con TTA y filtro anti-saltos), levantamiento 3D (sentado/brazos naturales), alineación y compositor ModernGL (`curituber swap-video`).
  - [x] **Hito 6.2:** selector interactivo de planos/personajes (`video_picker.py`) + propagación de máscaras multi-personaje (`segmentation.py`, SAM 2.1 Tiny 100 % ONNX).
  - [x] **Hito 6.3:** borrado del personaje manteniendo el fondo en cámara fija y en movimiento (`inpaint.py`: mediana temporal + préstamo por homografía + LaMa FP32 ONNX).
  - [x] **Hito 6.4:** oclusiones de primer plano y orden Z multi-personaje (`occlusion.py`, Depth Anything V2 Small), modo *solo cabeza* refinado con cámara teleobjetivo (`align.py` / `compositor.py`) y tinte ambiental local suavizado (`lighting.py`).
  - [x] **Hito 6.5:** integración limpia en el menú TUI (`menu_video.py`, `menu.py`, `menu_setup.py`) y descarga automática de modelos de video en `assets/models.py`.
- [x] **Hito 7:** gráfica NVIDIA opcional (ONNX Runtime CUDA, activable desde el menú), RAM acotada en video, progreso por fases con cancelación común a importar y video (`core/tasks.py`, `app/progress_ui.py`) y menú homogéneo (mismas piezas en todas las pantallas, `menu_base.py`).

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
- **Probar menú interactivo / tracker / avatar 3D en vivo:**
  ```bash
  ./scripts/menu.sh
  .venv/bin/curituber menu
  .venv/bin/curituber track
  .venv/bin/curituber avatar --show-cam
  .venv/bin/curituber import-avatar ruta/personaje.png
  .venv/bin/curituber import-avatar ruta/hoja_4_vistas.png
  .venv/bin/curituber import-avatar ruta/personaje.png --edit-points
  .venv/bin/curituber avatar --image ruta/personaje.png --show-cam
  .venv/bin/curituber avatar --image ruta/personaje.png --virtual-cam --vcam-bg green
  .venv/bin/curituber avatar --image ruta/personaje.png --headless --virtual-cam --profile
  .venv/bin/curituber avatar --image ruta/personaje.png --bg transparent --borderless
  .venv/bin/curituber stream-setup
  .venv/bin/curituber switch 2            # Cambia al slot 2 en una sesión activa
  .venv/bin/curituber avatar --headless --frames 30 --profile
  .venv/bin/curituber swap-video ruta/clip.mp4 --glb cache/avatars/mi_avatar.glb -o salida.mp4
  ```
- **Convención de commits:** Usar prefijos con barra (`feat/...`, `fix/...`, `refactor/...`, `chore/...`, `test/...`, `docs/...`).
- **Archivos pesados fuera de Git:** `models/`, `cache/`, `.venv/`, `*.onnx`, `*.task`, `*.glb`, `*.vrm` deben permanecer ignorados en `.gitignore`.
