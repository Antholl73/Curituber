param(
    [string]$InstallDir = $(if ($env:CURITUBER_DIR) { $env:CURITUBER_DIR } else { Join-Path $env:USERPROFILE "Curituber" }),
    [switch]$Cuda = ($env:CURITUBER_CUDA -eq "1"),
    [switch]$Gpu = ($env:CURITUBER_GPU -eq "1"),
    [switch]$NoShortcut = ($env:CURITUBER_NO_SHORTCUT -eq "1")
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$RepoUrl = "https://github.com/Antholl73/Curituber.git"
$ZipUrl = "https://github.com/Antholl73/Curituber/archive/refs/heads/main.zip"

function Write-Step([string]$Msg) {
    Write-Host "`n==> $Msg" -ForegroundColor Cyan
}

function Write-Ok([string]$Msg) {
    Write-Host "[OK] $Msg" -ForegroundColor Green
}

function Write-Warn([string]$Msg) {
    Write-Host "[AVISO] $Msg" -ForegroundColor Yellow
}

function Refresh-UvPath {
    $candidates = @(
        (Join-Path $env:USERPROFILE ".local\bin"),
        (Join-Path $env:USERPROFILE ".cargo\bin")
    )
    foreach ($dir in $candidates) {
        if ((Test-Path $dir) -and ($env:Path -notlike "*$dir*")) {
            $env:Path = "$dir;$env:Path"
        }
    }
}

function Resolve-ProjectDir([string]$DefaultDir) {
    if ($PSScriptRoot) {
        $parent = Split-Path -Parent $PSScriptRoot
        if (Test-Path (Join-Path $parent "pyproject.toml")) {
            return $parent
        }
    }
    $cwdPyproject = Join-Path (Get-Location) "pyproject.toml"
    if ((Test-Path $cwdPyproject) -and (Select-String -Path $cwdPyproject -Pattern 'name\s*=\s*"curituber"' -Quiet)) {
        return (Get-Location).Path
    }
    return $DefaultDir
}

function Ensure-SourceCode([string]$TargetDir) {
    if (Test-Path (Join-Path $TargetDir "pyproject.toml")) {
        Write-Ok "Codigo encontrado en $TargetDir"
        return
    }
    Write-Step "Descargando Curituber en $TargetDir"
    $git = Get-Command git -ErrorAction SilentlyContinue
    if ($git) {
        & git clone $RepoUrl $TargetDir
        if ($LASTEXITCODE -ne 0) {
            throw "git clone fallo con codigo $LASTEXITCODE"
        }
        Write-Ok "Repositorio clonado con git."
        return
    }

    Write-Host "git no esta instalado; descargando paquete ZIP desde GitHub..."
    $tmpZip = Join-Path $env:TEMP "curituber-main.zip"
    $tmpExtract = Join-Path $env:TEMP "curituber-extract"
    if (Test-Path $tmpZip) { Remove-Item $tmpZip -Force }
    if (Test-Path $tmpExtract) { Remove-Item $tmpExtract -Recurse -Force }

    Invoke-WebRequest -Uri $ZipUrl -OutFile $tmpZip -UseBasicParsing
    Expand-Archive -Path $tmpZip -DestinationPath $tmpExtract -Force

    $extracted = Join-Path $tmpExtract "Curituber-main"
    if (-not (Test-Path $extracted)) {
        throw "No se encontro la carpeta Curituber-main dentro del ZIP descargado."
    }
    $parentDir = Split-Path -Parent $TargetDir
    if ($parentDir -and -not (Test-Path $parentDir)) {
        New-Item -ItemType Directory -Path $parentDir -Force | Out-Null
    }
    if (Test-Path $TargetDir) {
        Copy-Item -Path (Join-Path $extracted "*") -Destination $TargetDir -Recurse -Force
    } else {
        Move-Item -Path $extracted -Destination $TargetDir
    }
    Remove-Item $tmpZip -Force -ErrorAction SilentlyContinue
    Remove-Item $tmpExtract -Recurse -Force -ErrorAction SilentlyContinue
    Write-Ok "Codigo descargado en $TargetDir (sin necesitar git)."
}

function Ensure-VcRedist {
    $dll = Join-Path $env:SystemRoot "System32\vcruntime140_1.dll"
    if (Test-Path $dll) {
        Write-Ok "Microsoft Visual C++ Redistributable detectado."
        return
    }
    Write-Step "Instalando Microsoft Visual C++ Redistributable (x64)"
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        try {
            & winget install --id Microsoft.VCRedist.2015+.x64 --silent --accept-package-agreements --accept-source-agreements
            if (Test-Path $dll) {
                Write-Ok "Visual C++ Redistributable instalado."
                return
            }
        } catch {
            Write-Warn "No se pudo instalar automaticamente con winget: $_"
        }
    }
    Write-Warn "Si ONNX Runtime da error de DLL, instala: https://aka.ms/vs/17/release/vc_redist.x64.exe"
}

function Ensure-Uv {
    Refresh-UvPath
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        Write-Ok "uv disponible: $(uv --version)"
        return
    }
    Write-Step "Instalando uv (gestor de Python y dependencias)"
    # El instalador oficial de uv hace `exit 1` si falla (por ejemplo, con la politica de
    # ejecucion "Restricted" que trae Windows). Con `irm ... | iex` ese `exit` cerraria la
    # ventana del usuario sin dejar ver el error: por eso va en otro proceso de PowerShell.
    $uvInstall = "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; " +
        "Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -Command $uvInstall
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo instalar uv (codigo $LASTEXITCODE). Revisa el mensaje de arriba."
    }
    Refresh-UvPath
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "No se encontro 'uv' tras instalarlo. Cierra y vuelve a abrir PowerShell e intenta de nuevo."
    }
    Write-Ok "uv instalado: $(uv --version)"
}

function Test-Admin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Create-DesktopShortcut([string]$TargetDir) {
    if ($NoShortcut) {
        return
    }
    try {
        $desktop = [Environment]::GetFolderPath("Desktop")
        if (-not $desktop -or -not (Test-Path $desktop)) {
            return
        }
        $shortcutPath = Join-Path $desktop "Curituber.lnk"
        $batPath = Join-Path $TargetDir "scripts\menu.bat"
        $shell = New-Object -ComObject WScript.Shell
        $sc = $shell.CreateShortcut($shortcutPath)
        $sc.TargetPath = $batPath
        $sc.WorkingDirectory = $TargetDir
        $sc.Description = "Curituber - Avatar 3D en tiempo real"
        $sc.Save()
        Write-Ok "Acceso directo creado en el Escritorio: Curituber"
    } catch {
        Write-Warn "No se pudo crear el acceso directo en el Escritorio: $_"
    }
}

Write-Host "========================================" -ForegroundColor Magenta
Write-Host "  Instalador automatico de Curituber" -ForegroundColor Magenta
Write-Host "========================================" -ForegroundColor Magenta

if (-not [Environment]::Is64BitOperatingSystem) {
    throw "Curituber requiere Windows de 64 bits (x64)."
}

if (-not (Test-Admin)) {
    Write-Warn "PowerShell no se abrio como administrador. Si Windows pide permiso para instalar Visual C++, acepta."
    Write-Warn "Si la instalacion falla, abre 'Terminal (Administrador)' con Win + X y vuelve a instalar."
}

$projectDir = Resolve-ProjectDir $InstallDir
Ensure-SourceCode $projectDir
Ensure-VcRedist
Ensure-Uv

Write-Step "Instalando Python 3.12 y dependencias en $projectDir"
Push-Location $projectDir
try {
    if ($Cuda) {
        Write-Host "Modo seleccionado: GPU NVIDIA con CUDA 13 + cuDNN 9 desde pip (--extra cuda)"
        & uv sync --no-group cpu --extra cuda
    } elseif ($Gpu) {
        Write-Host "Modo seleccionado: GPU NVIDIA con CUDA 13 del sistema (--extra gpu)"
        & uv sync --no-group cpu --extra gpu
    } else {
        Write-Host "Modo seleccionado: CPU (ligero y compatible con cualquier PC)"
        & uv sync
    }
    if ($LASTEXITCODE -ne 0) {
        throw "uv sync fallo con codigo $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

Create-DesktopShortcut $projectDir

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warn "Falta 'ffmpeg' (opcional, necesario para exportar video MP4): winget install --id Gyan.FFmpeg -e"
}

Write-Host ""
Write-Ok "Curituber instalado correctamente en: $projectDir"
Write-Host "Para abrirlo:"
Write-Host "  - Haz doble clic en el acceso directo 'Curituber' del Escritorio"
Write-Host "  - O ejecuta: $projectDir\scripts\menu.bat"
if (-not $Cuda -and -not $Gpu -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Host ""
    Write-Host "Nota: se detecto GPU NVIDIA. El modo en vivo ya usa tu GPU con OpenGL;" -ForegroundColor DarkGray
    Write-Host "si quieres acelerar tambien la importacion y edicion de video, ejecuta:" -ForegroundColor DarkGray
    Write-Host "  cd `"$projectDir`"; uv sync --no-group cpu --extra cuda" -ForegroundColor DarkGray
}
