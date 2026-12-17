# Curituber

Herramienta ligera y multiplataforma de **character swap 3D en tiempo real** a partir de **una sola imagen** (o una hoja de personaje con frente, espalda y perfiles). Pensada para streaming, videollamadas y creación de contenido con bajo consumo de RAM (`< 450–500 MB`) y sin necesidad de equipos de gama alta.

Funciona en **Linux** (Arch/CachyOS, Ubuntu/Debian, Fedora en Wayland y X11), **Windows 10/11** y **macOS** con Apple Silicon.
No necesita GPU dedicada: con una GPU NVIDIA el importador va más rápido, pero todo funciona también en CPU.

---

## Qué incluye

- **De imagen a avatar 3D en un solo paso (*One-Shot*):** importa una imagen frontal o una hoja de 4 vistas (frente, espalda y perfiles) y genera un avatar 3D riggeado y cacheado en `.glb`. Los modelos pesados se ejecutan una sola vez y se liberan antes de pasar a modo en vivo.
- **Seguimiento en tiempo real ligero:** cuerpo completo (360° para bailar o moverse de pie), modo sentado/streamer, manos y dedos individuales, rotación de cabeza, parpadeo y boca sincronizada por cámara + micrófono (*lip-sync*).
- **Encuadres listos para streaming:** `stream` (del abdomen para arriba), `upper` (medio cuerpo), `full` (cuerpo entero) o `auto`.
- **Cambio de avatar en vivo:** alterna entre tus avatares en caché (`1`–`9`, `0`, `N`/`P` o `curituber switch`) sin cerrar la cámara ni OBS, descargando primero el modelo anterior para ahorrar RAM.
- **Salida flexible:**
  - **Cámara virtual** para usar tu avatar como webcam en **Discord, Meet, Zoom u OBS** (incluso sin ventana abierta con `--headless`).
  - **Ventana con fondo transparente real o chroma verde** para capturar directamente en **OBS Studio**.
- **Menú interactivo en terminal:** flechas, recuadros, gestión de caché, editor visual de puntos y prompts listos para copiar y generar hojas de 4 vistas con IA.

---

## Requisitos

### Para todos los sistemas

| Qué | Detalle |
| :--- | :--- |
| **Python 3.12** | Exactamente la 3.12 (`>=3.12,<3.13`). No hace falta instalarlo a mano: `uv` lo descarga si no lo tienes. |
| **[uv](https://docs.astral.sh/uv/)** | Gestor de entornos y dependencias. Instala todo lo de Python con un solo comando. |
| **git** | Para clonar el repositorio. |
| **Webcam** | Obligatoria para el modo en vivo. El micrófono es opcional (*lip-sync* por voz). |
| **OpenGL 3.3** | Cualquier GPU con drivers actuales (integrada vale). Se usa para dibujar el avatar. |
| **Espacio en disco** | Unos 1,5 GB: 1,1 GB del entorno de Python (`.venv`) y 340 MB de modelos. CUDA y cuDNN por pip ocupan bastante más. |
| **Internet** | Solo la primera vez, para instalar paquetes y descargar los modelos. |

La GPU NVIDIA **no es obligatoria**: sin ella todo funciona en CPU (ver [Sin GPU](#sin-gpu-solo-cpu)).

### Linux

- **x86_64** con glibc 2.28 o superior, o **ARM64** con glibc 2.34 o superior (cualquier distribución actual).
- **PortAudio (obligatorio):** el paquete de audio de Python no lo trae en Linux y sin él el modo en vivo no arranca.
- **OpenGL/EGL:** las bibliotecas `libGL` y `libEGL` (Mesa o el driver de NVIDIA). EGL permite dibujar sin ventana (`--headless`).
- **Wayland y X11** funcionan los dos.

Instala lo del sistema según tu distribución:

```bash
# Arch / CachyOS
sudo pacman -S --needed git portaudio mesa

# Ubuntu / Debian
sudo apt install git libportaudio2 libgl1 libegl1 libgles2 libglib2.0-0

# Fedora
sudo dnf install git portaudio mesa-libGL mesa-libEGL mesa-libGLES
```

> Si tienes GPU NVIDIA, el driver propietario ya trae su `libGL` y `libEGL`.
> Para la cámara virtual hace falta además `v4l2loopback` (ver [Cómo usarlo en OBS…](#cómo-usarlo-en-obs-discord-meet-o-zoom)).

### Windows 10 / 11

- **Windows de 64 bits** (x64).
- **[Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)** (x64). Casi todos los equipos ya lo tienen; si ONNX Runtime da error al cargar una DLL, instálalo.
- PortAudio y OpenGL ya vienen incluidos con los paquetes de Python y el driver de vídeo.
- Para la cámara virtual: **[OBS Studio](https://obsproject.com/)** (trae *OBS Virtual Camera*).

### macOS

- **Solo Mac con Apple Silicon (M1 o posterior) y macOS 15 o superior.** MediaPipe 1.3 no publica paquetes
  para Mac con Intel, y OpenCV 5.1 (la versión de `uv.lock`) los publica solo para macOS 15 en adelante.
- No hace falta instalar nada del sistema aparte de git (`xcode-select --install`).
- Da permiso de **cámara** (y micrófono, si lo usas) a tu terminal en *Ajustes del Sistema → Privacidad y seguridad*.
- Para la cámara virtual: **[OBS Studio](https://obsproject.com/)**.

---

## Instalación rápida (1 solo paso)

No necesitas instalar Python ni `git` a mano. El instalador descarga Curituber, instala `uv`, crea el entorno con Python 3.12 (en modo CPU ligero, compatible con cualquier PC) y deja un acceso directo listo.

### Windows 10 / 11 (PowerShell)

Abre **PowerShell** (o **Windows Terminal**) y pega este comando:

```powershell
irm https://raw.githubusercontent.com/Antholl73/Curituber/main/scripts/install.ps1 | iex
```

También puedes descargar el proyecto como **ZIP** desde GitHub (*Code → Download ZIP*), descomprimirlo y hacer **doble clic en `scripts\menu.bat`**: la primera vez instalará todo automáticamente y abrirá el menú.

> El instalador crea un acceso directo **Curituber** en tu Escritorio y usa **Windows Terminal** si está disponible.

### Linux / macOS (Apple Silicon)

```bash
curl -fsSL https://raw.githubusercontent.com/Antholl73/Curituber/main/scripts/install.sh | bash
```

En Linux, si faltan `portaudio` o `mesa`, el instalador te indicará el comando exacto de tu distribución (`pacman`, `apt` o `dnf`).

---

## Instalación manual paso a paso

Si prefieres hacerlo tú mismo con `git` y `uv`:

### 1. Instalar `uv`

**Linux / macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Cierra y vuelve a abrir la terminal para que encuentre el comando `uv`.

### 2. Clonar el repositorio e instalar las dependencias de Python

```bash
git clone https://github.com/Antholl73/Curituber.git
cd Curituber
uv sync
```

`uv sync` crea el entorno `.venv` con Python 3.12 y todo lo que pide [`pyproject.toml`](pyproject.toml),
usando **`onnxruntime` (CPU)** por defecto para que funcione en cualquier PC sin errores de DLLs ni descargas pesadas de CUDA.

Si tienes GPU NVIDIA y quieres acelerar también la importación de imágenes con CUDA 13 + cuDNN 9, usa:
`uv sync --no-group cpu --extra cuda` (ver [Usar la GPU](#usar-la-gpu-nvidia-cuda)).

### 3. Descargar los modelos de IA

```bash
uv run curituber download-models
```

Se guardan en la carpeta [`models/`](models) del repositorio. Si te saltas este paso, Curituber descarga los que
falten la primera vez que los necesita. También puedes hacerlo desde el menú: **`[7] Diagnóstico y modelos IA`
→ `Descargar modelos faltantes`**.

| Archivo | Para qué sirve | Tamaño aprox. | Origen |
| :--- | :--- | ---: | :--- |
| `pose_landmarker_lite.task` | Seguimiento del cuerpo (rápido) | 6 MB | MediaPipe (Google) |
| `pose_landmarker_full.task` | Seguimiento del cuerpo (más preciso) | 9 MB | MediaPipe (Google) |
| `face_landmarker.task` | Cara, ojos y boca | 4 MB | MediaPipe (Google) |
| `hand_landmarker.task` | Manos y dedos | 8 MB | MediaPipe (Google) |
| `isnet-general-use.onnx` | Recortar el fondo al importar | 169 MB | Hugging Face |
| `depth_anything_v2_vits.onnx` | Relieve 3D al importar | 95 MB | Hugging Face |
| `rtmpose-m_humanart_256x192.onnx` | Puntos del cuerpo en dibujos al importar | 52 MB | OpenMMLab |

- `uv run curituber download-models --group tracking` descarga solo los de seguimiento en vivo, y
  `--group oneshot` solo los del importador. `--force` los vuelve a descargar.
- Para guardarlos en otra carpeta, define la variable `CURITUBER_MODELS_DIR`. Los avatares generados se guardan en
  `cache/` (o en `CURITUBER_CACHE_DIR`).
- Sin internet, copia los archivos con esos mismos nombres dentro de `models/`.

### 4. Arrancar Curituber

```bash
uv run curituber
```

Sin argumentos abre el menú interactivo (igual que `uv run curituber menu`, `./scripts/menu.sh` o `scripts\menu.bat`).
Sigue el [flujo recomendado](#flujo-recomendado-la-primera-vez) para importar tu primer personaje.

---

## Usar la GPU (NVIDIA CUDA)

**Para qué se usa:** solo para **importar** un personaje (recortar el fondo con IS-Net y calcular el relieve con
Depth Anything), que es más rápido con CUDA. El seguimiento en vivo (MediaPipe) va siempre en CPU,
y el avatar se dibuja con OpenGL en cualquier GPU. Así que **la GPU NVIDIA es opcional**.

**Qué elige Curituber:** si hay GPU NVIDIA con CUDA y cuDNN, usa CUDA; en macOS usa CoreML (incluido en
`onnxruntime`); en cualquier otro caso, CPU. Si CUDA falla al arrancar, vuelve a la CPU solo. Si hay driver NVIDIA
pero faltan CUDA o cuDNN, lo avisa en la consola.

### Versiones que necesitas

La versión instalada de `onnxruntime-gpu` es la **1.32** (ver `uv.lock`). Desde la 1.27, el paquete de PyPI está
compilado con **CUDA 13** ([requisitos de ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)):

| Componente | Versión |
| :--- | :--- |
| Driver NVIDIA | Rama **R580 o superior** (580.xx o más nuevo) — [descargar driver](https://www.nvidia.com/Download/index.aspx) |
| CUDA Toolkit | **13.x** (13.0 o más nuevo) — [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) |
| cuDNN | **9.x para CUDA 13** (NVIDIA recomienda la 9.29) — [cuDNN](https://developer.nvidia.com/cudnn) |

> **cuDNN 8 no sirve** con este ONNX Runtime, ni CUDA 12. Comprueba en las
> [notas de CUDA 13](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) que tu GPU sigue soportada.
> Para ver tu driver: `nvidia-smi`.

### Opción A (recomendada): CUDA y cuDNN desde pip

Solo necesitas el **driver** NVIDIA (R580+). CUDA 13 y cuDNN 9 se instalan dentro de `.venv` como paquetes `nvidia-*`
(es una descarga grande):

```bash
uv sync --no-group cpu --extra cuda
```

También puedes pasar `-Cuda` al instalador de Windows (`.\scripts\install.ps1 -Cuda`) o `--cuda` en Linux (`./scripts/install.sh --cuda`).
Curituber los encuentra solo (llama a `onnxruntime.preload_dlls()`), sin tocar `PATH` ni `LD_LIBRARY_PATH`.
Usa `./scripts/menu.sh`, `scripts\menu.bat` o `.venv/bin/curituber` para arrancar sin que `uv run` revierta los extras.

### Opción B: CUDA y cuDNN instalados en el sistema

Instala el **CUDA Toolkit 13** y **cuDNN 9 para CUDA 13** desde los enlaces de la tabla, y luego ejecuta:

```bash
uv sync --no-group cpu --extra gpu
```

(En Linux, `./scripts/install.sh` detecta CUDA 13 + cuDNN 9 del sistema automáticamente.)

- **Arch / CachyOS:** `sudo pacman -S cuda cudnn` (hoy los paquetes oficiales son CUDA 13 y cuDNN 9).
- **Ubuntu / Debian / Fedora:** usa el repositorio de NVIDIA que indica la página de descarga de CUDA y de cuDNN
  (elige la versión de cuDNN para CUDA 13). Si las bibliotecas no quedan en una ruta del sistema, añádelas:
  ```bash
  export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
  ```
  cuDNN 9 necesita también `zlib` (ya instalado en casi todas las distribuciones).
- **Windows:** instala CUDA 13 y cuDNN 9 (para CUDA 13) con sus instaladores y asegúrate de que la carpeta `bin`
  de cuDNN está en el `PATH`.

### Comprobar que se usa la GPU

```bash
uv run python -c "from curituber.avatar.onnx_runner import _select_providers; print(_select_providers(True))"
```

Si sale `['CUDAExecutionProvider', 'CPUExecutionProvider']`, el importador usará la GPU. Si sale solo
`['CPUExecutionProvider']`, revisa [Problemas frecuentes](#problemas-frecuentes).

### Otras GPU

- **Windows con AMD o Intel:** el paquete `onnxruntime-gpu` solo trae CUDA, así que el importador usa la CPU.
- **macOS (Apple Silicon):** usa CoreML automáticamente, sin instalar nada.
- **Linux con AMD o Intel:** CPU para el importador; OpenGL usa tu GPU para dibujar.

## Sin GPU (solo CPU)

No hay que instalar nada más: con `uv sync` ya funciona. Sin CUDA, Curituber usa la CPU automáticamente.
Para forzar la CPU aunque tengas GPU (por ejemplo si CUDA da problemas o para ahorrar VRAM):

- En el menú: **`[5] Configurar cámara y vista` → `GPU al importar`** (tecla `g`) → `solo CPU`.
- En la terminal: `uv run curituber import-avatar personaje.png --cpu-only`.

Importar un personaje en CPU tarda más, pero solo se hace una vez:
el avatar queda guardado en caché. El modo en vivo funciona igual con o sin GPU.

---

## Empezar en 1 minuto (Menú interactivo)

La forma más fácil de usar Curituber es abrir su menú en terminal:

- **Linux / macOS:**
  ```bash
  ./scripts/menu.sh
  ```
- **Windows (doble clic o terminal):**
  ```cmd
  scripts\menu.bat
  ```
- **En cualquier sistema (vía `uv`):**
  ```bash
  uv run curituber menu
  ```

### Flujo recomendado la primera vez

1. **(Opcional) Crea tu hoja de 4 vistas:** entra a **`[4] Prompts para hojas IA`**, copia una plantilla con `Enter` y pégala junto a tu personaje en tu IA de imágenes favorita.
2. **Importa tu personaje:** entra a **`[3] Importar nuevo personaje`** → copia tu imagen PNG/JPG/WEBP en el gestor de archivos (`Ctrl+C`) y pégala en la terminal (`Ctrl+Shift+V`), o escribe su ruta (`Tab` completa carpetas y archivos), y pulsa `Enter` (también vale un `.glb` riggeado).
   - Da igual cómo llegue la ruta al pegarla: entre comillas, con `\ ` delante de los espacios, como `file:///...` con `%20` y acentos codificados o con un espacio al final. Si el archivo no existe o no es una imagen admitida, te dice por qué y vuelve a pedirla.
   - La pantalla es compacta: a la izquierda las instrucciones, la ruta (`› ...`) y, debajo, si sirve (`✓ nombre · tamaño`) o por qué no; a la derecha, a la misma altura, una **vista previa pequeña** que aparece sola en cuanto la ruta apunta a una imagen válida (al pegarla o al dejar de escribir), sin pulsar `Enter`. `Enter` la usa, `Esc` vuelve y `Tab` completa la ruta. La imagen se ve nítida en terminales con protocolo de kitty o sixel (kitty, WezTerm, Ghostty, Konsole, foot…); en las demás (Alacritty, por ejemplo) se dibuja con bloques de color de 2×2 píxeles por letra, así que se nota algo pixelada, y sin color, con caracteres ASCII. Si la terminal es demasiado estrecha no se muestra. Para forzar un modo: `CURITUBER_PREVIEW=kitty|sixel|truecolor|256|ascii|off`. En Windows la vista previa sale tras pulsar `Enter`.
   - Si una articulación, dedo, ojo o la boca necesita ajuste, puedes corregirlo desde **`[2] Mis avatares` → `Editar puntos`** (pulsa `M` en el editor para cambiar entre Cuerpo, Manos y Cara). En Cara, los ojos y la boca tienen un recuadro con un punto en el centro: arrastra el punto para moverlo y las asas del borde para ajustar su tamaño; así el personaje parpadea y mueve la boca sobre el mismo modelo, sin imágenes extra.
3. **Elige tu encuadre y cámara:** entra a **`[5] Configurar cámara y vista`** si quieres elegir webcam manualmente (por defecto autodetecta tu cámara física) y pon **Encuadre** en `stream (abdomen arriba)` si vas a grabar/stremear sentado.
4. **Inicia en vivo:** elige **`[1] Iniciar avatar en vivo`** y pulsa `C` mirando al frente para calibrar tu postura neutra.

---

## Controles en vivo (ventana 3D)

| Tecla | Acción |
| :---: | :--- |
| **`C`** | Calibrar postura neutra (centro, hombros y cabeza) |
| **`F`** | Cambiar encuadre (`auto` → `stream` → `upper` → `full`) |
| **`B`** | Cambiar fondo de la ventana (`transparent` → `green` → `dark`) |
| **`V`** | Mostrar / ocultar vista previa de tu webcam (PIP) |
| **`O`** | Cambiar fondo de la cámara virtual (`green` → `dark` → `blue`, si está activa) |
| **`1`–`9` / `0`** | Cambiar al avatar en caché `1`–`9` o al maniquí base (`0`) sin reiniciar la cámara (descarga el modelo previo para ahorrar RAM) |
| **`N` / `]` y `P` / `[`** | Pasar al siguiente o anterior avatar disponible en vivo |
| **`Q` / `Esc`** | Cerrar sesión y volver al menú |

También puedes cambiar de avatar desde fuera de la ventana (por ejemplo en otro terminal, modo `--headless` o atajo global de teclado en tu gestor de ventanas como Niri) sin cortar el stream:

```bash
uv run curituber switch 2      # Cambia al avatar del slot 2 en caché
uv run curituber switch next   # Siguiente avatar (o prev / 0 / nombre parcial)
```

---

## Cómo usarlo en OBS, Discord, Meet o Zoom

Puedes consultar esta misma guía adaptada a tu sistema en cualquier momento con **`[6] Guía OBS y Cámara Virtual`** en el menú o ejecutando:

```bash
uv run curituber stream-setup
```

### Linux (Arch/CachyOS, Ubuntu/Debian, Fedora)

#### Opción A: Cámara virtual (`v4l2loopback`) — Discord, Meet, Zoom y OBS
1. Instala `v4l2loopback` una sola vez según tu distribución:
   - **Arch / CachyOS:** `sudo pacman -S v4l2loopback-dkms`
   - **Ubuntu / Debian:** `sudo apt install v4l2loopback-dkms`
   - **Fedora:** `sudo dnf install v4l2loopback`
2. Activa la cámara virtual (puedes copiar este comando desde el menú `[6]`):
   ```bash
   sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="Curituber" exclusive_caps=1 max_buffers=2
   ```
3. En Curituber activa **`Cámara virtual`** (menú `[5]` o `[6]`) e inicia tu avatar.
4. En **Discord, Meet, Zoom u OBS** selecciona la cámara **"Curituber"**.

#### Opción B: OBS con fondo transparente real (sin pantalla verde)
1. En el menú `[5]` pon **Fondo ventana** = `transparent` y **Sin bordes (OBS)** = `sí`.
2. Si usas **Niri** o **Hyprland**, copia la regla de ventana desde el menú **`[6] Guía OBS y Cámara Virtual`** y pégala en tu archivo de configuración.
3. En **OBS Studio**, añade una fuente **Captura de ventana (PipeWire)** (Wayland) o **XComposite** (X11) y elige la ventana `Curituber`.

---

### Windows 10 / 11

#### Opción A: Cámara virtual — Discord, Meet, Zoom y OBS
1. Instala **[OBS Studio](https://obsproject.com/)** (incluye el driver **OBS Virtual Camera**; alternativamente sirve Unity Capture).
2. En Curituber activa **`Cámara virtual`** (menú `[5]` o `[6]`) e inicia tu avatar.
3. En **Discord, Meet o Zoom** selecciona **"OBS Virtual Camera"**.

#### Opción B: OBS con fondo transparente real
1. Pon **Fondo ventana** = `transparent` y **Sin bordes (OBS)** = `sí`.
2. En **OBS Studio**, agrega una fuente **Captura de ventana** (método *Windows 10/11*), elige `Curituber` y activa **Permitir transparencia**.

---

### macOS

#### Opción A: Cámara virtual — Discord, Meet, Zoom y OBS
1. Instala **[OBS Studio](https://obsproject.com/)** y ábrelo una vez para registrar **OBS Virtual Camera**.
2. Concede permiso de cámara a tu terminal en *Ajustes del Sistema → Privacidad y seguridad → Cámara*.
3. En Curituber activa **`Cámara virtual`** e inicia tu avatar; selecciona **"OBS Virtual Camera"** en tu app de videollamada.

#### Opción B: OBS con fondo transparente real
1. Pon **Fondo ventana** = `transparent` y **Sin bordes (OBS)** = `sí`.
2. En **OBS Studio**, añade **Captura de pantalla de macOS → Captura de ventana** y selecciona `Curituber`.

---

## Comandos rápidos de terminal (CLI)

Si prefieres lanzar Curituber directamente sin abrir el menú:

```bash
# Importar imagen o hoja de 4 vistas (añade --edit-points para ajustar puntos)
uv run curituber import-avatar ruta/personaje.png

# Iniciar en modo streamer (abdomen arriba) con fondo transparente sin bordes para OBS
uv run curituber avatar --image ruta/personaje.png --framing stream --bg transparent --borderless

# Enviar a cámara virtual con chroma verde (añade --headless para correr sin ventana)
uv run curituber avatar --image ruta/personaje.png --framing stream --virtual-cam --vcam-bg green

# Ver guía de OBS y cámara virtual para Linux, Windows o macOS
uv run curituber stream-setup --os auto

# Cambiar de avatar en vivo desde otra terminal o atajo global (sin reiniciar la cámara)
uv run curituber switch 1
uv run curituber switch next

# Probar rendimiento y consumo real de RAM RSS
uv run curituber avatar --headless --frames 60 --profile
```

---

## Consejos para mejores resultados

- **Hoja de 4 vistas > imagen única:** una hoja con frente, espalda y perfiles sobre fondo blanco liso genera volumen y espalda reales.
- **Pose limpia:** personaje de pie en pose A/T (brazos algo separados, palmas abiertas, piernas ligeramente separadas, sin armas ni objetos).
- **Buena iluminación frontal:** ayuda a que el seguimiento de manos y boca sea más estable y con menos latencia.

---

## Problemas frecuentes

**Si algo falla, Curituber te lo explica en palabras claras** (qué pasó y qué puedes hacer) en vez de
un error técnico. Desde esa pantalla del menú puedes:

- **Copiar el error para pasárselo a una IA:** copia al portapapeles una pregunta ya escrita junto con
  el error original completo; pégala en tu IA (ChatGPT, Claude, Gemini…) para que te diga qué falta.
- **Ver el error original:** lo muestra entero en la terminal para seleccionarlo y copiarlo a mano.

El error original también queda guardado en `cache/logs/ultimo_error.txt` (o en
`$CURITUBER_CACHE_DIR/logs/`). En la línea de comandos verás la explicación; añade `--debug` antes del
subcomando para ver también el error original, por ejemplo `uv run curituber --debug import-avatar foto.png`.

**`Could not load library libcudnn...`, `libcudnn.so.9: cannot open shared object file` o `cudnn64_9.dll` no encontrada**
Falta cuDNN 9 para CUDA 13. Lo más fácil es `uv sync --no-group cpu --extra cuda`; o instálalo en el sistema
(ver [Usar la GPU](#usar-la-gpu-nvidia-cuda)). Mientras tanto Curituber sigue funcionando en CPU.

**`libcublasLt.so.13` o `libcudart.so.13` no encontrada / avisa de que usará la CPU aunque tengas NVIDIA**
Falta CUDA 13 o tienes una versión anterior (CUDA 12 no sirve con `onnxruntime-gpu` 1.32). Usa
`uv sync --no-group cpu --extra cuda` o instala CUDA 13. Si lo instalaste en el sistema en Linux, revisa `LD_LIBRARY_PATH`.

**`CUDA driver version is insufficient for CUDA runtime version`**
El driver es demasiado antiguo para CUDA 13. Actualízalo a la rama R580 o superior (`nvidia-smi` muestra la versión).

**Quiero olvidarme de la GPU**
Pon `GPU al importar` en `solo CPU` (menú `[5]`, tecla `g`) o usa `--cpu-only`. Todo funciona igual, solo más lento al importar.

**`OSError: PortAudio library not found` al iniciar el modo en vivo (Linux)**
Instala PortAudio: `sudo pacman -S portaudio` (Arch), `sudo apt install libportaudio2` (Ubuntu/Debian) o
`sudo dnf install portaudio` (Fedora).

**`libGL.so.1` o `libEGL.so.1: cannot open shared object file` (Linux)**
Instala las bibliotecas de OpenGL de tu distribución (ver [Requisitos → Linux](#linux)). En un servidor sin pantalla
usa `--headless`, que dibuja con EGL sin ventana.

**`No se pudo abrir la cámara …`**
- Cierra otras apps que usen la webcam (Discord, Meet, el navegador u OBS) y vuelve a probar.
- Elige la cámara a mano: menú `[5] → Cámara (device)`, o `--device 1` (en Linux también `--device /dev/video0`).
  El mensaje de error lista las cámaras que encontró.
- **Linux:** tu usuario debe tener acceso a `/dev/video*` (normalmente el grupo `video`).
- **macOS:** concede permiso de cámara a tu terminal en *Ajustes del Sistema → Privacidad y seguridad → Cámara*.
- **Windows:** revisa *Configuración → Privacidad y seguridad → Cámara* y permite el acceso a las apps de escritorio.
- Para comprobar la cámara sin avatar: menú `[7] → Probar solo tracker de cámara` o `uv run curituber track`.

**`Aviso: micrófono no disponible …`**
No es un error: el *lip-sync* sigue funcionando solo con la cámara. Para usar el micrófono, revisa los permisos de
micrófono del sistema o elige otro con `--mic-device`. Para no usarlo, `--no-mic`.

**Falla la descarga de modelos**
Comprueba tu conexión y vuelve a lanzar `uv run curituber download-models`. Si un archivo quedó dañado,
`uv run curituber download-models --force`. También puedes copiarlos a mano en `models/` (ver la tabla de modelos).

**La cámara virtual no aparece en Discord, Meet o Zoom**
Sigue los pasos de [Cómo usarlo en OBS, Discord, Meet o Zoom](#cómo-usarlo-en-obs-discord-meet-o-zoom)
(`v4l2loopback` en Linux, OBS Studio en Windows y macOS) y reinicia la app de videollamada.

**`uv sync` falla en Mac con Intel o en macOS 14 o anterior**
Esos sistemas no tienen paquetes de MediaPipe u OpenCV compatibles (ver [Requisitos → macOS](#macos)).

---

## Desarrollo y pruebas

`uv sync` ya instala pytest (grupo `dev`).

```bash
# Ejecutar toda la suite de pruebas
.venv/bin/pytest -q

# Revisar el estilo del código
uvx ruff check
```

La arquitectura interna del proyecto está documentada en [GEMINI.md](GEMINI.md).
