# Curituber

**Character swap 3D en tiempo real desde una sola imagen** (o una hoja de 4 vistas). Pensado para streaming y videollamadas con bajo consumo de RAM y sin exigir GPU dedicada.

**Linux** (Wayland/X11) · **Windows 10/11** · **macOS** (Apple Silicon)

|            Entrada (imagen u hoja de 4 vistas)             |                 Resultado 3D en tiempo real                 |
| :--------------------------------------------------------: | :---------------------------------------------------------: |
| ![Hoja de personaje de 4 vistas](docs/images/example.jpeg) | ![Avatar 3D animado en vivo](docs/images/model_example.png) |

---

## Qué hace

- **Imagen → Avatar 3D (_One-Shot_):** convierte una foto frontal o una hoja de 4 vistas en un `.glb` riggeado y cacheado. Los modelos pesados corren una sola vez y se liberan antes de pasar a vivo.
- **Reemplazar personajes en video (_Modo Curis_):** sustituye una o varias personas/personajes en clips de video (personas reales, anime o videojuegos) con selector visual multi-personaje, borrado limpio del fondo manteniendo sombras y oclusiones de primer plano.
- **Tracking ligero en tiempo real:** cuerpo completo 360° o modo streamer (`stream` / `upper`), manos y dedos individuales, parpadeo y boca sincronizada con cámara + micrófono.
- **Cambio de avatar en vivo:** alterna entre tus modelos en caché (`1`–`9`, `0`, `N`/`P` o `curituber switch`) sin cerrar la cámara ni OBS, descargando el anterior para ahorrar RAM.
- **Listo para OBS, Discord, Meet y Zoom:** salida por **cámara virtual** (incluso con `--headless`) o ventana con **fondo transparente real** / chroma verde.
- **Todo desde una TUI ligera:** menú en terminal con vista previa giratoria, importación pegando rutas, editor visual de puntos y prompts listos para generar hojas con IA.

---

## Instalación rápida

Ejecuta un solo comando según tu sistema para instalarlo automáticamente.

### Windows 10 / 11 (PowerShell)

```powershell
irm https://raw.githubusercontent.com/Antholl73/Curituber/main/scripts/install.ps1 | iex
```

> También puedes bajar el proyecto como ZIP (_Code → Download ZIP_) y hacer **doble clic en `scripts\menu.bat`**. El instalador crea un acceso directo **Curituber** en el Escritorio.

### Linux / macOS (Apple Silicon)

```bash
curl -fsSL https://raw.githubusercontent.com/Antholl73/Curituber/main/scripts/install.sh | bash
```

En **Linux**, instala antes PortAudio y OpenGL/GLES si no los tienes (y `ffmpeg` si usarás edición de video):

```bash
sudo pacman -S --needed portaudio mesa ffmpeg                                # Arch / CachyOS
sudo apt install libportaudio2 libgl1 libegl1 libgles2 libglib2.0-0 ffmpeg  # Ubuntu / Debian
sudo dnf install portaudio mesa-libGL mesa-libEGL mesa-libGLES ffmpeg       # Fedora
```

<details>
<summary><strong>Instalación manual, requisitos y aceleración con GPU NVIDIA (CUDA)</strong></summary>

### Requisitos mínimos

- **Python 3.12** (lo instala `uv` automáticamente), **OpenGL 3.3**, **webcam** y ~2 GB libres (entorno + modelos IA que se descargan la primera vez).
- **`ffmpeg`** (opcional, necesario solo para *Reemplazar en video*): en Windows `winget install --id Gyan.FFmpeg -e`, en macOS `brew install ffmpeg`, o el paquete `ffmpeg` en Linux.
- **Windows:** 64 bits y [Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe) (`install.ps1` lo instala solo si falta).
- **macOS:** Apple Silicon (M1+) y macOS 15+. Da permiso de cámara/micrófono a tu terminal en _Ajustes del Sistema → Privacidad y seguridad_.

### Instalación manual con `git` + `uv`

```bash
git clone https://github.com/Antholl73/Curituber.git
cd Curituber
uv sync
./scripts/menu.sh   # Linux / macOS  |  scripts\menu.bat en Windows
```

### Usar GPU NVIDIA al importar y procesar video (opcional)

El modo en vivo corre en CPU (MediaPipe) + OpenGL. La GPU NVIDIA acelera la importación inicial de imágenes y el reemplazo en video (SAM 2.1 + LaMa + RTMPose + Depth V2), y requiere driver **R580+** (CUDA 13 + cuDNN 9):

```bash
# Opción A: instala CUDA 13 + cuDNN 9 dentro de .venv desde pip
uv sync --no-group cpu --extra cuda     # o ./scripts/install.sh --cuda  |  .\scripts\install.ps1 -Cuda

# Opción B: usa CUDA 13 + cuDNN 9 ya instalados en tu sistema
uv sync --no-group cpu --extra gpu
```

También puedes hacerlo desde el menú: **`[2] Reemplazar en video → [g] Gráfica`** (o **Diagnóstico → Gráfica**) muestra si se está usando la NVIDIA y, si no, la activa con un clic (detecta si ya tienes CUDA 13 + cuDNN 9 y elige la opción A o B).

> **Ojo:** `uv sync` o `uv run` **sin** `--no-group cpu --extra gpu` (o `cuda`) cambian el ONNX Runtime de GPU por el de CPU, y la gráfica deja de usarse sin avisar. Usa `.venv/bin/curituber`, `./scripts/menu.sh` o `uv run --no-sync`; si ya pasó, la pantalla **Gráfica** lo detecta y lo repara.

Para forzar solo CPU en cualquier momento: `--cpu-only`, menú `[6] → GPU` o `[2] → [g] Gráfica → Usar la gráfica: no`.

</details>

---

## Cómo se usa

Abre el menú desde el acceso directo del Escritorio, `./scripts/menu.sh`, `scripts\menu.bat` o `curituber`:

|           Menú principal con vista previa 3D           |                  Importar pegando o escribiendo la ruta                   |
| :----------------------------------------------------: | :-----------------------------------------------------------------------: |
| ![Menú interactivo de Curituber](docs/images/menu.png) | ![Pantalla de importación con vista previa](docs/images/image_import.png) |

1. **Importa tu personaje (`[4]`):** pega o escribe la ruta de tu imagen PNG/JPG/WEBP (si necesitas crear una hoja de 4 vistas, copia un prompt desde **`[5]`**).
2. **Inicia en vivo (`[1]`):** pulsa **`C`** mirando al frente para calibrar tu postura neutra.
3. **Reemplaza en video (`[2]`):** elige un clip, marca uno o varios personajes en el selector visual (cuerpo o solo cabeza) y exporta el MP4 con audio. Antes de empezar verás el tiempo estimado; durante el proceso, una barra por fase con el tiempo restante (**Esc dos veces** o **Ctrl+C** cancela y lo ya calculado queda guardado). **`[v] Vista previa rápida`** procesa solo los primeros 5 s para comprobar el resultado en poco tiempo.
4. **Ajusta si hace falta (`[3] → Editar puntos`):** corrige articulaciones, dedos, ojos o boca en el editor visual (tecla **`M`** para cambiar de modo):

|                                     Cuerpo                                     |                              Cara (ojos y boca)                              |
| :----------------------------------------------------------------------------: | :--------------------------------------------------------------------------: |
|     ![Editor de puntos: cuerpo](docs/images/reference_point_editor_01.png)     | ![Editor de puntos: ojos y boca](docs/images/reference_point_editor_04.png)  |
|                         **Mano izquierda (11 puntos)**                         |                         **Mano derecha (11 puntos)**                         |
| ![Editor de puntos: mano izquierda](docs/images/reference_point_editor_02.png) | ![Editor de puntos: mano derecha](docs/images/reference_point_editor_03.png) |

> **Consejo:** una hoja de **4 vistas** (frente, espalda y perfiles en pose A sobre fondo blanco liso) genera espalda y volumen reales mucho mejores que una sola imagen.

---

## Controles en vivo

|           Tecla           | Acción                                                  |
| :-----------------------: | :------------------------------------------------------ |
|          **`C`**          | Calibrar postura neutra (centro, hombros y cabeza)      |
|          **`F`**          | Cambiar encuadre (`auto` → `stream` → `upper` → `full`) |
|          **`B`**          | Fondo de ventana (`transparent` → `green` → `dark`)     |
|          **`V`**          | Mostrar / ocultar vista previa de webcam (PIP)          |
|          **`O`**          | Fondo de cámara virtual (`green` → `dark` → `blue`)     |
|     **`1`–`9` / `0`**     | Cambiar al avatar en caché `1`–`9` o maniquí base (`0`) |
| **`N` / `]` · `P` / `[`** | Siguiente o anterior avatar disponible                  |
|      **`Q` / `Esc`**      | Salir al menú                                           |

También puedes cambiar de avatar desde fuera de la ventana (atajos globales o modo `--headless`):

```bash
curituber switch 2      # Slot 2 en caché (o 0 / next / prev / nombre)
```

---

## OBS, Discord, Meet y Zoom

Consulta los pasos exactos para tu sistema dentro del menú **`[7] OBS y Cámara Virtual`** o con `curituber stream-setup`.

<details>
<summary><strong>Configuración rápida por sistema operativo</strong></summary>

- **Linux (`v4l2loopback` + OBS):**
  1. Instala `v4l2loopback-dkms` (`pacman`/`apt`) o `v4l2loopback` (`dnf`) y actívalo:
     ```bash
     sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="Curituber" exclusive_caps=1 max_buffers=2
     ```
  2. Activa **Cámara virtual** en el menú `[6]` y elige **"Curituber"** en Discord, Meet, Zoom u OBS.
  3. Para **fondo transparente real en OBS**, usa `Fondo ventana = transparent`, `Sin bordes = sí` y captura la ventana `Curituber` (PipeWire en Wayland / XComposite en X11). En **Niri / Hyprland**, copia la regla lista desde el menú `[7]`.
- **Windows / macOS:**
  1. Instala **[OBS Studio](https://obsproject.com/)** (incluye _OBS Virtual Camera_) y activa **Cámara virtual** en Curituber.
  2. Para **fondo transparente en OBS**, activa `transparent` + `Sin bordes` y captura la ventana `Curituber` (en Windows marca _Permitir transparencia_).

</details>

---

## Comandos CLI y solución de problemas

```bash
curituber import-avatar personaje.png --edit-points                   # Importar y ajustar puntos
curituber avatar --image personaje.png --framing stream --borderless  # Modo streamer para OBS
curituber avatar --image personaje.png --headless --virtual-cam       # Cámara virtual sin ventana
curituber swap-video clip.mp4 --select -o salida.mp4                  # Reemplazar personaje en video
curituber swap-video clip.mp4 --select --preview 5                    # Vista previa de los primeros 5 s
curituber download-models                                             # Descargar modelos IA (models/)
```

<details>
<summary><strong>Problemas frecuentes y desarrollo</strong></summary>

- **Error técnico en el menú:** la pantalla de error explica la causa y permite copiar el reporte completo para consultarlo con una IA (también se guarda en `cache/logs/ultimo_error.txt`; en CLI añade `--debug`).
- **`No se pudo abrir la cámara`:** cierra otras apps que usen la webcam o elige otra en menú `[6] → Cámara (device)` / `--device 1`. En Linux verifica pertenecer al grupo `video`; en Windows/macOS revisa permisos de cámara.
- **`PortAudio` o `libGLESv2.so.2` no encontrada (Linux):** instala el comando de tu distribución en la sección de [Instalación rápida](#linux--macos-apple-silicon).
- **Modelos y caché:** los modelos IA se guardan en `models/` (`CURITUBER_MODELS_DIR`) y los avatares `.glb` en `cache/avatars/` (`CURITUBER_CACHE_DIR`).
- **Pruebas y estilo (desarrollo):**
  ```bash
  .venv/bin/pytest -q
  uvx ruff check
  ```
  Arquitectura interna documentada en [GEMINI.md](GEMINI.md).

</details>
