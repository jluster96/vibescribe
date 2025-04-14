# VibeScribe_Install.ps1
# This script installs OpenAI's Whisper and all its dependencies on Windows
# Requires: PowerShell 5.1 or later, Administrator privileges
# Author: Jeff Luster
# Version: 1.0.0

[CmdletBinding()]
param (
    [switch]$SkipPythonCheck,
    [string]$VenvPath = "vibescribe_venv",
    [ValidateSet("3.8", "3.9", "3.10", "3.11")]
    [string]$PythonVersion = "3.11"
)

# Script configuration
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$RequiredPythonMinVer = "3.8"
$RequiredPythonMaxVer = "3.11"

# Logging functions
function Write-Step {
    param([string]$Message)
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Write-Success {
    param([string]$Message)
    Write-Host $Message -ForegroundColor Green
}

function Write-Warning {
    param([string]$Message)
    Write-Host "WARNING: $Message" -ForegroundColor Yellow
}

# Utility functions
function Test-CommandExists {
    param ($command)
    $oldPreference = $ErrorActionPreference
    $ErrorActionPreference = 'stop'
    try { if (Get-Command $command) { return $true } }
    catch { return $false }
    finally { $ErrorActionPreference = $oldPreference }
}

function Update-Environment {
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
}

function Test-AdminPrivileges {
    $isAdmin = ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $isAdmin) {
        throw "This script requires Administrator privileges. Please run PowerShell as Administrator."
    }
}

function Install-Chocolatey {
    if (-not (Test-CommandExists choco)) {
        Write-Step "Installing Chocolatey package manager..."
        try {
            Set-ExecutionPolicy Bypass -Scope Process -Force
            [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.ServicePointManager]::SecurityProtocol -bor 3072
            Invoke-Expression ((New-Object System.Net.WebClient).DownloadString('https://chocolatey.org/install.ps1'))
            Update-Environment
            Write-Success "Chocolatey installed successfully"
        }
        catch {
            throw "Failed to install Chocolatey: $_"
        }
    }
}

function Install-Dependencies {
    Write-Step "Installing system dependencies..."
    
    # Install FFmpeg
    if (-not (Test-CommandExists ffmpeg)) {
        Write-Host "Installing FFmpeg..."
        choco install ffmpeg -y
        Update-Environment
    }

    # Install Rust (for tiktoken)
    if (-not (Test-CommandExists rustc)) {
        Write-Host "Installing Rust..."
        choco install rust -y
        Update-Environment
    }
}

function Install-Python {
    if (-not (Test-CommandExists python) -or $SkipPythonCheck) {
        Write-Step "Installing Python $PythonVersion..."
        choco install python${PythonVersion//./} -y
        Update-Environment
    } else {
        $pythonVersion = python --version
        Write-Host "Python version detected: $pythonVersion"
        $version = $pythonVersion -replace "Python "
        $majorMinor = [version]$version
        if ($majorMinor.Major -ne 3 -or $majorMinor.Minor -lt $RequiredPythonMinVer -or $majorMinor.Minor -gt $RequiredPythonMaxVer) {
            Write-Warning "Incompatible Python version. Installing Python $PythonVersion..."
            choco install python${PythonVersion//./} -y
            Update-Environment
        }
    }
}

function Initialize-VirtualEnvironment {
    Write-Step "Setting up virtual environment..."
    if (-not (Test-Path $VenvPath)) {
        python -m venv $VenvPath
        Write-Success "Created new virtual environment at $VenvPath"
    } else {
        Write-Host "Using existing virtual environment at $VenvPath"
    }
    
    & ".\$VenvPath\Scripts\Activate.ps1"
}

function Install-PythonPackages {
    Write-Step "Installing Python packages..."
    
    python -m pip install --upgrade pip
    pip install wheel setuptools setuptools-rust
    
    Write-Host "Installing PyTorch..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    
    Write-Host "Installing Whisper..."
    pip install --upgrade --force-reinstall git+https://github.com/openai/whisper.git
    
    if (Test-Path "requirements.txt") {
        Write-Host "Installing additional requirements..."
        pip install -r requirements.txt
    }
}

function Show-WhisperInfo {
    Write-Step "Installation Complete!"
    
    Write-Host "`nAvailable Whisper models:"
    @(
        "- tiny    (39M parameters,  ~1GB VRAM, fastest)",
        "- base    (74M parameters,  ~1GB VRAM, fast)",
        "- small   (244M parameters, ~2GB VRAM, balanced)",
        "- medium  (769M parameters, ~5GB VRAM, accurate)",
        "- large   (1550M parameters, ~10GB VRAM, most accurate)",
        "- turbo   (809M parameters, ~6GB VRAM, optimized for speed)"
    ) | ForEach-Object { Write-Host $_ }
    
    Write-Host "`nNote: Add '.en' suffix for English-only models (tiny.en, base.en, small.en, medium.en)"
    
    Write-Host "`nTo use Whisper in the future:"
    Write-Host "1. Open PowerShell"
    Write-Host "2. Navigate to this directory: cd $PWD"
    Write-Host "3. Activate the virtual environment: .\$VenvPath\Scripts\Activate.ps1"
    
    Write-Host "`nExample commands:"
    Write-Host "whisper audio.mp3 --model tiny"
    Write-Host "whisper japanese.wav --language Japanese"
    Write-Host "whisper audio.mp3 --model medium.en  # English-optimized model"
    Write-Host "whisper audio.wav --language Japanese --task translate  # Translate to English"
    
    Write-Host "`nTo deactivate the virtual environment when done:"
    Write-Host "deactivate"
}

# Main execution
try {
    Test-AdminPrivileges
    Install-Chocolatey
    Install-Python
    Initialize-VirtualEnvironment
    Install-Dependencies
    Install-PythonPackages
    Show-WhisperInfo
}
catch {
    Write-Host "`nError: $_" -ForegroundColor Red
    Write-Host "Installation failed. Please check the error message above." -ForegroundColor Red
    exit 1
}

python vibescribe.py