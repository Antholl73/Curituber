# Curituber

Herramienta ligera y multiplataforma de **character swap 3D en tiempo real** a partir de **una sola imagen** (o una hoja de personaje con frente, espalda y perfiles). Pensada para streaming, videollamadas y creación de contenido con bajo consumo de RAM (`< 450–500 MB`) y sin necesidad de equipos de gama alta.

Funciona en **Linux** (Arch/CachyOS, Ubuntu/Debian, Fedora en Wayland y X11), **Windows 10/11** y **macOS**.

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

- **Python 3.12** y **[uv](https://docs.astral.sh/uv/)** (gestor rápido de entornos).
- Una **webcam** (y opcionalmente un micrófono para *lip-sync*).
- GPU opcional (CUDA en Linux/Windows, DirectML en Windows, CoreML en macOS) con respaldo automático a CPU.

---

## Instalación rápida

### 1. Instalar `uv` (si aún no lo tienes)

**Linux / macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clonar el repositorio e instalar dependencias

```bash
git clone https://github.com/Antholl73/Curituber.git
cd Curituber
uv sync
```

> Los modelos de IA necesarios se descargan automáticamente la primera vez que usas el tracker o importas un personaje (también puedes descargarlos antes desde el menú o con `uv run curituber download-models`).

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
2. **Importa tu personaje:** entra a **`[3] Importar nuevo personaje`** → pega o arrastra tu imagen PNG/JPG/WEBP (o un `.glb` riggeado).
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

## Desarrollo y pruebas

```bash
# Ejecutar toda la suite de pruebas
.venv/bin/pytest -v
```

La arquitectura interna del proyecto está documentada en [GEMINI.md](GEMINI.md).
