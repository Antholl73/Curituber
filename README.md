# Curituber

**Convierte una imagen de tu personaje en un avatar 3D y úsalo en vivo con tu cámara o en lugar de una persona en un video.** Pensado para streaming y videollamadas: poca RAM y sin necesidad de gráfica dedicada (si tienes una NVIDIA, la aprovecha).

**Linux** (Wayland/X11) · **Windows 10/11** · **macOS** (Apple Silicon)

|            Entrada (imagen u hoja de 4 vistas)             |                 Resultado 3D en tiempo real                 |
| :--------------------------------------------------------: | :---------------------------------------------------------: |
| ![Hoja de personaje de 4 vistas](docs/images/example.jpeg) | ![Avatar 3D animado en vivo](docs/images/model_example.png) |

---

## Qué hace

- **Imagen → avatar 3D:** una foto frontal o una hoja de 4 vistas se convierte en un `.glb` riggeado (cuerpo, dedos, ojos y boca) que se guarda en caché.
- **Modo en vivo:** tu cámara y tu micrófono mueven el avatar (cuerpo 360° o encuadre de streamer, manos y dedos, parpadeo y boca: abre, sonríe, pone morritos, la estira, baja las comisuras o la mueve de lado). Cambias de avatar sin cerrar la cámara ni OBS y lo sacas por **cámara virtual** o en una ventana con **fondo transparente**.
- **Modo video (_Modo Curis_):** reemplaza a una o varias personas o personajes de un clip (gente real, anime o videojuegos) por tus avatares. Borra al original del fondo conservando sombras y lo que pasa por delante, y exporta un MP4 con el audio.
- **Todo desde un menú en terminal:** las mismas pantallas para importar, configurar y generar, con barra de progreso, tiempo estimado y cancelación.

---

## Instalación rápida

### Windows 10 / 11

> [!IMPORTANT]
> Abre PowerShell **como administrador**. Si no, la ventana puede cerrarse sola a mitad de la instalación sin mostrar ningún mensaje.

1. **Abre PowerShell como administrador:**
   - Pulsa **Win + X** y elige **Terminal (Administrador)** (en Windows 10: **Windows PowerShell (Administrador)**).
   - O escribe `PowerShell` en el menú Inicio, haz clic derecho sobre él y elige **Ejecutar como administrador**.
   - Cuando Windows pregunte _«¿Quieres permitir que esta aplicación haga cambios en el dispositivo?»_, pulsa **Sí**. El título de la ventana debe empezar por **Administrador:**.
2. **Copia este comando, pégalo en esa ventana** (clic derecho o `Ctrl + V`) y pulsa **Enter**:

   ```powershell
   Set-ExecutionPolicy Bypass -Scope Process -Force; irm https://raw.githubusercontent.com/Antholl73/Curituber/main/scripts/install.ps1 | iex
   ```

3. **Espera a que termine** (unos minutos la primera vez): instala `uv`, Python 3.12, las dependencias y, si falta, Visual C++. Acaba con **`[OK] Curituber instalado correctamente`** y un acceso directo **Curituber** en el Escritorio.

Después, abre Curituber con ese acceso directo (o con `scripts\menu.bat`); para usarlo **ya no hace falta** el administrador. Para el modo video instala también `ffmpeg`: `winget install --id Gyan.FFmpeg -e`.

<details>
<summary><strong>Qué hace el comando, otras formas de instalar y problemas frecuentes en Windows</strong></summary>

- **`Set-ExecutionPolicy Bypass -Scope Process`** solo afecta a esa ventana: deja que se ejecute el instalador de `uv`, que Windows bloquea con su configuración de serie, sin cambiar nada de tu PC. Al cerrar la ventana todo vuelve a como estaba.
- **Dónde se instala:** en `C:\Users\<tu usuario>\Curituber`. Para elegir otra carpeta, ejecuta antes `$env:CURITUBER_DIR = "D:\Curituber"` en la misma ventana. Con `$env:CURITUBER_CUDA = "1"` instala además el soporte de gráfica NVIDIA (también se puede activar después desde el menú).
- **Sin comandos (ZIP):** en GitHub, _Code → Download ZIP_. Descomprímelo en una carpeta tuya, por ejemplo `C:\Users\<tu usuario>\Curituber` (evita `Archivos de programa` y las carpetas sincronizadas con OneDrive), y haz **doble clic en `scripts\menu.bat`**: la primera vez instala todo solo. Si Windows muestra un aviso de seguridad al abrirlo, elige _Ejecutar_ (o _Más información → Ejecutar de todas formas_), y si pide permiso para instalar Visual C++, acepta.
- **La ventana se cierra sola:** no se abrió como administrador o se pegó solo la parte de `irm`. Repite los pasos 1 y 2 con el comando completo.
- **`irm` o `Set-ExecutionPolicy` «no se reconoce como un comando»:** estás en el Símbolo del sistema (CMD), no en PowerShell. Abre una pestaña de PowerShell en la Terminal o usa **Windows PowerShell (Administrador)**.
- **Tu usuario no es administrador** y Windows pide la contraseña de otra cuenta: Curituber se instalaría en la carpeta de esa otra cuenta. En ese caso usa el ZIP.
- **Algo falla a mitad:** el mensaje en rojo dice en qué paso. Volver a ejecutar el comando es seguro: reutiliza lo que ya se descargó.

</details>

### Linux / macOS (Apple Silicon)

```bash
curl -fsSL https://raw.githubusercontent.com/Antholl73/Curituber/main/scripts/install.sh | bash
```

En **Linux**, instala antes PortAudio, OpenGL/GLES y `ffmpeg` (este solo hace falta para el modo video):

```bash
sudo pacman -S --needed portaudio mesa ffmpeg                                # Arch / CachyOS
sudo apt install libportaudio2 libgl1 libegl1 libgles2 libglib2.0-0 ffmpeg  # Ubuntu / Debian
sudo dnf install portaudio mesa-libGL mesa-libEGL mesa-libGLES ffmpeg       # Fedora
```

El instalador deja el proyecto en `~/Curituber` y crea el comando `curituber` en `~/.local/bin`.

<details>
<summary><strong>Requisitos, instalación manual y gráfica NVIDIA</strong></summary>

### Requisitos

- **Python 3.12** (lo instala `uv`), **OpenGL 3.3**, **webcam** y ~2 GB libres para el entorno y los modelos de IA (se descargan la primera vez; más si activas la gráfica NVIDIA con CUDA).
- **`ffmpeg`** para el modo video: en Windows `winget install --id Gyan.FFmpeg -e`, en macOS `brew install ffmpeg`.
- **Windows:** 64 bits y [Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe) (`install.ps1` lo instala si falta).
- **macOS:** Apple Silicon (M1+) y macOS 15+. Da permiso de cámara y micrófono a tu terminal en _Ajustes del Sistema → Privacidad y seguridad_.

### Instalación manual con `git` + `uv`

```bash
git clone https://github.com/Antholl73/Curituber.git
cd Curituber
uv sync
./scripts/menu.sh   # Linux / macOS  |  scripts\menu.bat en Windows
```

### Gráfica NVIDIA (opcional)

El modo en vivo va en CPU. La gráfica acelera la importación y, sobre todo, el modo video (unas 5 veces más rápido en una RTX 3050). Necesita driver **R580+** (CUDA 13 + cuDNN 9).

Lo más fácil es activarla desde el menú, en **`[7] Gráfica y modelos IA`**: dice en qué estado está y el botón hace justo lo que falta (activarla, repararla o instalar CUDA). No hace falta reiniciar. A mano:

```bash
uv sync --no-group cpu --extra cuda   # Descarga CUDA 13 + cuDNN 9 en .venv (./scripts/install.sh --cuda)
uv sync --no-group cpu --extra gpu    # Usa el CUDA 13 + cuDNN 9 que ya tienes instalado
```

> **Ojo:** cada `uv run` (o `uv sync` sin esas opciones) vuelve a poner el ONNX Runtime de CPU, que tapa al de la gráfica. El menú lo repara solo al arrancar, en unos segundos y sin descargas, pero es mejor abrir Curituber con `./scripts/menu.sh`, `.venv/bin/curituber` o `uv run --no-sync`.

</details>

---

## Cómo se usa

Abre el menú con el acceso directo del Escritorio, `./scripts/menu.sh`, `scripts\menu.bat` o `curituber`. Todas las pantallas funcionan igual: **↑/↓** para moverte, **Enter** para elegir, **←/→** para cambiar un valor, la **tecla entre corchetes** como atajo y **Esc** para volver. A la derecha del menú gira tu avatar activo: nítido en terminales que muestran imágenes (Kitty, Ghostty, WezTerm o foot) y con bloques de color en las demás, incluida la de Windows.

![Menú principal de Curituber con el avatar activo girando](docs/images/menu.png)

| Menú                          | Para qué                                                                        |
| :---------------------------- | :------------------------------------------------------------------------------ |
| **`[1]` Avatar en vivo**      | Mover el avatar activo con la cámara.                                           |
| **`[2]` Reemplazar en video** | Cambiar personajes de un clip por tus avatares (ver [Modo video](#modo-video)). |
| **`[3]` Mis avatares**        | Elegir el activo, editar sus puntos, reconstruirlo o borrarlo.                  |
| **`[4]` Importar personaje**  | Crear un avatar desde una imagen, una hoja de 4 vistas o un `.glb`.             |
| **`[5]` Cámara y vista**      | Cámara, encuadre, fondo, seguimiento y cámara virtual del modo en vivo.         |
| **`[6]` OBS y cámara virtual** | Pasos y comandos listos para copiar según tu sistema.                          |
| **`[7]` Gráfica y modelos IA** | Activar la NVIDIA y descargar modelos.                                         |

Lo que cambies (avatar activo, cámara, encuadre, fondos, seguimiento, cámara virtual y las opciones de video) se guarda solo y sigue igual la próxima vez que abras Curituber. Se guarda en `ajustes.json`, dentro de `~/.config/curituber/` en Linux, `%APPDATA%\Curituber\` en Windows y `~/Library/Application Support/Curituber/` en macOS. Para volver a los valores de fábrica, borra ese archivo.

### Crear tu avatar (`[4]`)

1. **Elegir imagen:** pega la imagen copiada o escribe su ruta (PNG, JPG o WEBP; **Tab** completa la ruta). Al lado ves una vista previa. Si quieres una hoja de 4 vistas y no la tienes, **`[p]`** te da prompts listos para pedírsela a una IA.
2. **Editar puntos** (opcional): corrige articulaciones, dedos, ojos o boca. En la ventana, **`M`** cambia de modo.
3. **Crear avatar 3D:** la barra muestra cada fase y **Esc dos veces** cancela sin dejar nada a medias. Al terminar ves el resultado y sus avisos, y **`[a]`** lo abre en vivo.

En **Opciones** puedes forzar el recorte de fondo con IA (**`[4]`**) o reconstruir un avatar que ya existe (**`[5]`**), y en **`[6]`** traer un `.glb` ya riggeado.

|                       Elegir imagen (pegar o escribir la ruta)                       |                          Avatar creado, con sus avisos                           |
| :----------------------------------------------------------------------------------: | :------------------------------------------------------------------------------: |
| ![Elegir imagen con vista previa de la hoja de 4 vistas](docs/images/image_import.png) | ![Pantalla de importar con el avatar ya creado](docs/images/import_result.png) |

**Editor de puntos:** arrastra cada punto con el ratón; la rueda (o `+`/`-`) hace zoom, **Espacio + arrastrar** o las flechas mueven la vista, **`R`** la centra y **Enter** guarda. Con clic derecho marcas un punto como oculto (o un ojo o la boca como ausentes).

|                                     Cuerpo                                     |                              Cara (ojos y boca)                              |
| :----------------------------------------------------------------------------: | :--------------------------------------------------------------------------: |
|     ![Editor de puntos: cuerpo](docs/images/reference_point_editor_01.png)     | ![Editor de puntos: ojos y boca](docs/images/reference_point_editor_04.png)  |
|                         **Mano izquierda (11 puntos)**                         |                         **Mano derecha (11 puntos)**                         |
| ![Editor de puntos: mano izquierda](docs/images/reference_point_editor_02.png) | ![Editor de puntos: mano derecha](docs/images/reference_point_editor_03.png) |

> **Consejo:** una hoja de **4 vistas** (frente, espalda y perfiles en pose A sobre fondo blanco liso) da una espalda y un volumen mucho mejores que una sola imagen.

### Modo en vivo (`[1]`)

Pulsa **`C`** mirando al frente y con la cara seria para calibrar tu postura neutra: tu cara en reposo pasa a ser la del avatar, así que no se queda sonriendo ni con morritos si MediaPipe te los marca sin hacerlos.

|           Tecla           | Acción                                                         |
| :-----------------------: | :------------------------------------------------------------- |
|          **`C`**          | Calibrar postura neutra (centro, hombros, cabeza y cara seria) |
|          **`F`**          | Cambiar encuadre (automático → stream → medio cuerpo → entero) |
|          **`B`**          | Fondo de la ventana (transparente → verde → oscuro)            |
|          **`V`**          | Mostrar u ocultar la cámara en una esquina (PIP)               |
|          **`O`**          | Fondo de la cámara virtual (verde → oscuro → azul)             |
|     **`1`–`9` / `0`**     | Cambiar al avatar `1`–`9` de tu caché o al maniquí (`0`)       |
| **`N` / `]` · `P` / `[`** | Siguiente o anterior avatar                                    |
|      **`Q` / `Esc`**      | Volver al menú                                                 |

Desde fuera de la ventana (atajos globales o `--headless`): `curituber switch 2` (o `0`, `next`, `prev` o un nombre).

---

## Modo video

Reemplaza personajes de un clip corto (mejor de menos de 30 s) por tus avatares, con su movimiento, su tamaño y la luz de la escena. Desde **`[2]`**:

1. **Elegir clip** (`.mp4`, `.mkv`, `.mov` o `.webm`): los cortes de plano se detectan automáticamente.
2. **Seleccionar personajes:** en el selector, haz clic sobre cada personaje que quieras cambiar. Puedes elegir, para cada uno, el avatar y si se cambia el **cuerpo** entero o solo la **cabeza**.
3. **Vista previa rápida** (opcional): genera solo los primeros 5 s para comprobar el resultado.
4. **Generar video:** antes de empezar ves el tiempo estimado; luego, una barra por fase con lo que falta. **Esc dos veces** o **Ctrl+C** cancela, y lo ya calculado queda guardado. **`[a]`** abre el MP4.

![Pantalla del modo video con sus pasos y opciones](docs/images/video_menu.png)

| En el selector               | Acción                                                     |
| :--------------------------- | :--------------------------------------------------------- |
| **Clic izquierdo / derecho** | Marcar el personaje / excluir una zona                     |
| **Espacio · ←/→ · rueda**    | Reproducir · avanzar frames (Shift: rápido)                |
| **↑/↓**                      | Plano anterior / siguiente                                 |
| **`N` · `Tab` · `Supr`**     | Otro personaje · cambiar de personaje · quitarlo           |
| **`M` · `A` · `1`–`9`**      | Cuerpo o cabeza · siguiente avatar · avatar de ese número  |
| **`Z` · `S`**                | Deshacer · vaciar el plano                                 |
| **Enter · Esc dos veces**    | Guardar la selección · salir sin guardar                   |

En **Opciones** eliges el **modo** (cuerpo o cabeza), si se borra al personaje original del **fondo** y si se respetan las **oclusiones** (lo que pasa por delante). En **Más opciones** están el archivo de salida, los pasos de análisis (más rápido o más preciso), el tinte de la escena, el margen de tamaño y el **movimiento de boca**: cada avatar abre y cierra la boca como su personaje en el video (se lee su cara, así que la música o las voces de otros no la mueven). Sin cara visible (de espaldas, muy lejos o un dibujo que no se reconoce) la boca queda cerrada.

> Lo pesado (máscaras, fondo y poses) se guarda por clip: cambiar después de avatar o de modo solo repite la composición, en segundos. Con la gráfica activada (`[7]`), todo va varias veces más rápido.

---

## OBS, Discord, Meet y Zoom

En **`[6]` OBS y cámara virtual** (o con `curituber stream-setup`) tienes los pasos exactos para tu sistema y los comandos listos para copiar.

<details>
<summary><strong>Resumen por sistema</strong></summary>

- **Linux (`v4l2loopback`):** instala `v4l2loopback-dkms` (`pacman`/`apt`) o `v4l2loopback` (`dnf`), cárgalo y activa **Cámara virtual** en `[5]`:
  ```bash
  sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="Curituber" exclusive_caps=1 max_buffers=2
  ```
  Luego elige **«Curituber»** como cámara en Discord, Meet, Zoom u OBS.
- **Windows / macOS:** instala **[OBS Studio](https://obsproject.com/)** (trae _OBS Virtual Camera_) y activa **Cámara virtual** en `[5]`.
- **Fondo transparente en OBS:** en `[5]` pon **Fondo ventana: transparente** y **Sin bordes: sí**, y captura la ventana `Curituber` (PipeWire en Wayland, XComposite en X11; en Windows marca _Permitir transparencia_). En **Niri** o **Hyprland**, copia la regla de ventana desde `[6]`.

</details>

---

## Comandos CLI y solución de problemas

```bash
curituber import-avatar personaje.png --edit-points                   # Importar y ajustar puntos
curituber avatar --image personaje.png --framing stream --borderless  # Modo streamer para OBS
curituber avatar --image personaje.png --headless --virtual-cam       # Cámara virtual sin ventana
curituber swap-video clip.mp4 --select -o salida.mp4                  # Modo video con el selector
curituber swap-video clip.mp4 --select --preview 5                    # Solo los primeros 5 s
curituber download-models                                             # Descargar los modelos de IA
```

En Windows, si el comando `curituber` no existe, usa `.venv\Scripts\curituber.exe` dentro de la carpeta de Curituber.

<details>
<summary><strong>Problemas frecuentes y desarrollo</strong></summary>

- **Algo falla en el menú:** la pantalla de error explica la causa y deja copiar el informe completo para consultarlo con una IA (también queda en `cache/logs/ultimo_error.txt`; en el CLI añade `--debug`).
- **La instalación en Windows se cierra o falla:** mira [los problemas frecuentes de Windows](#windows-10--11).
- **`No se pudo abrir la cámara`:** cierra otras apps que usen la webcam o elige otra en `[5] → Cámara` (`--device 1` en el CLI). En Linux comprueba que tu usuario está en el grupo `video`; en Windows y macOS, los permisos de cámara.
- **Falta `PortAudio` o `libGLESv2.so.2` (Linux):** instala los paquetes de tu distribución de la [Instalación rápida](#linux--macos-apple-silicon).
- **El avatar del menú no se ve o sale con bloques:** tu terminal no muestra imágenes. Funciona igual; `CURITUBER_PREVIEW=off` lo oculta y `CURITUBER_PREVIEW=kitty`, `sixel` o `truecolor` fuerza un modo.
- **Modelos y caché:** los modelos van en `models/` (`CURITUBER_MODELS_DIR`) y los avatares y videos procesados en `cache/` (`CURITUBER_CACHE_DIR`).
- **Pruebas y estilo:**
  ```bash
  .venv/bin/pytest -q
  uvx ruff check
  ```
  La arquitectura interna está en [GEMINI.md](GEMINI.md).

</details>
