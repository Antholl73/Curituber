#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/Antholl73/Curituber.git"
TAR_URL="https://github.com/Antholl73/Curituber/archive/refs/heads/main.tar.gz"

INSTALL_DIR="${CURITUBER_DIR:-$HOME/Curituber}"
MODE="auto"
INSTALL_BIN=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda) MODE="cuda"; shift ;;
    --gpu) MODE="gpu"; shift ;;
    --cpu) MODE="cpu"; shift ;;
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    --no-bin) INSTALL_BIN=0; shift ;;
    -h|--help)
      echo "Uso: install.sh [--cpu | --gpu | --cuda] [--dir RUTA] [--no-bin]"
      exit 0
      ;;
    *)
      echo "Opción desconocida: $1" >&2
      exit 1
      ;;
  esac
done

step() { printf '\n==> %s\n' "$1"; }
ok()   { printf '[OK] %s\n' "$1"; }
warn() { printf '[AVISO] %s\n' "$1"; }

refresh_path() {
  for d in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
    if [[ -d "$d" && ":$PATH:" != *":$d:"* ]]; then
      export PATH="$d:$PATH"
    fi
  done
}

check_platform() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  if [[ "$os" == "Darwin" && "$arch" != "arm64" ]]; then
    echo "[ERROR] En macOS, Curituber requiere Apple Silicon (M1 o posterior)." >&2
    exit 1
  fi
  if [[ "$os" == "Darwin" ]] && ! command -v ffmpeg >/dev/null 2>&1; then
    warn "Falta 'ffmpeg' (opcional, necesario para exportar video MP4): brew install ffmpeg"
  fi
  if [[ "$os" == "Linux" ]]; then
    check_linux_libs
  fi
}

has_shared_lib() {
  local pattern="$1"
  if command -v ldconfig >/dev/null 2>&1; then
    ldconfig -p 2>/dev/null | grep -q "$pattern" && return 0
  fi
  for dir in /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu; do
    if compgen -G "$dir/$pattern*" >/dev/null 2>&1; then
      return 0
    fi
  done
  return 1
}

check_linux_libs() {
  local missing=()
  has_shared_lib "libportaudio.so" || missing+=("portaudio")
  has_shared_lib "libGL.so.1" || missing+=("libGL")
  has_shared_lib "libGLESv2.so.2" || missing+=("libGLESv2")
  if [[ ${#missing[@]} -eq 0 ]]; then
    ok "Bibliotecas del sistema detectadas (PortAudio, OpenGL y GLESv2)."
  else
    warn "Faltan bibliotecas del sistema: ${missing[*]}"
    if command -v pacman >/dev/null 2>&1; then
      echo "  Instálalas con: sudo pacman -S --needed portaudio mesa"
    elif command -v apt-get >/dev/null 2>&1; then
      echo "  Instálalas con: sudo apt install -y libportaudio2 libgl1 libegl1 libgles2 libglib2.0-0"
    elif command -v dnf >/dev/null 2>&1; then
      echo "  Instálalas con: sudo dnf install -y portaudio mesa-libGL mesa-libEGL mesa-libGLES"
    fi
  fi
  if ! command -v ffmpeg >/dev/null 2>&1; then
    warn "Falta 'ffmpeg' (opcional, necesario para reemplazar personajes en video)."
  fi
}

resolve_project_dir() {
  if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
    local script_dir parent_dir
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    parent_dir="$(cd "$script_dir/.." && pwd)"
    if [[ -f "$parent_dir/pyproject.toml" ]]; then
      printf '%s\n' "$parent_dir"
      return
    fi
  fi
  if [[ -f "$PWD/pyproject.toml" ]] && grep -q 'name = "curituber"' "$PWD/pyproject.toml"; then
    printf '%s\n' "$PWD"
    return
  fi
  printf '%s\n' "$INSTALL_DIR"
}

ensure_source_code() {
  local target="$1"
  if [[ -f "$target/pyproject.toml" ]]; then
    ok "Código encontrado en $target"
    return
  fi
  step "Descargando Curituber en $target"
  if command -v git >/dev/null 2>&1; then
    git clone "$REPO_URL" "$target"
    ok "Repositorio clonado con git."
    return
  fi
  local tmp_dir
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' RETURN
  curl -fsSL "$TAR_URL" | tar -xz -C "$tmp_dir"
  mkdir -p "$(dirname "$target")"
  mv "$tmp_dir/Curituber-main" "$target"
  ok "Código descargado sin git en $target"
}

ensure_uv() {
  refresh_path
  if command -v uv >/dev/null 2>&1; then
    ok "uv disponible: $(uv --version)"
    return
  fi
  step "Instalando uv (gestor de Python y dependencias)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  refresh_path
  if ! command -v uv >/dev/null 2>&1; then
    echo "[ERROR] No se encontró 'uv' tras instalarlo. Abre una nueva terminal y vuelve a intentarlo." >&2
    exit 1
  fi
  ok "uv instalado: $(uv --version)"
}

choose_sync_mode() {
  if [[ "$MODE" != "auto" ]]; then
    printf '%s\n' "$MODE"
    return
  fi
  if [[ "$(uname -s)" == "Linux" ]] && has_shared_lib "libcublasLt.so.13" && has_shared_lib "libcudnn.so.9"; then
    printf 'gpu\n'
    return
  fi
  printf 'cpu\n'
}

install_bin_launcher() {
  local target="$1"
  [[ "$INSTALL_BIN" -eq 1 ]] || return 0
  mkdir -p "$HOME/.local/bin"
  local launcher="$HOME/.local/bin/curituber"
  cat > "$launcher" <<EOF
#!/usr/bin/env bash
exec "$target/.venv/bin/curituber" "\$@"
EOF
  chmod +x "$launcher"
  ok "Comando creado en $launcher"
}

printf '========================================\n'
printf '  Instalador automático de Curituber\n'
printf '========================================\n'

check_platform
PROJECT_DIR="$(resolve_project_dir)"
ensure_source_code "$PROJECT_DIR"
ensure_uv

SYNC_MODE="$(choose_sync_mode)"
step "Instalando Python 3.12 y dependencias en $PROJECT_DIR (modo: $SYNC_MODE)"
cd "$PROJECT_DIR"
case "$SYNC_MODE" in
  cuda) uv sync --no-group cpu --extra cuda ;;
  gpu)  uv sync --no-group cpu --extra gpu ;;
  *)    uv sync ;;
esac

install_bin_launcher "$PROJECT_DIR"

printf '\n'
ok "Curituber instalado correctamente en: $PROJECT_DIR"
echo "Para abrir el menú:"
echo "  $PROJECT_DIR/scripts/menu.sh"
if [[ "$INSTALL_BIN" -eq 1 ]]; then
  echo "  o simplemente: curituber  (si ~/.local/bin está en tu PATH)"
fi
if [[ "$SYNC_MODE" == "cpu" && "$(uname -s)" == "Linux" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  printf '\n'
  echo "Nota: se detectó GPU NVIDIA. Para acelerar también la importación y edición de video:"
  echo "  cd \"$PROJECT_DIR\" && uv sync --no-group cpu --extra cuda"
fi
