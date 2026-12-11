# -*- mode: python ; coding: utf-8 -*-
# Build the app for the OS you run this on:  pyinstaller VibeScribe.spec
#   Windows: dist/VibeScribe/VibeScribe.exe (a folder build; zip it to distribute)
#   macOS:   dist/VibeScribe.app (for the machine's architecture)
# Models are not bundled; each one downloads on first use, then works offline.

import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

MACOS = sys.platform == "darwin"
VERSION = re.search(
    r'__version__ = "([^"]+)"', Path("vibescribe/__init__.py").read_text(encoding="utf-8")
).group(1)

datas = [("vibescribe/assets", "vibescribe/assets")]
datas += collect_data_files("faster_whisper")  # Silero VAD model
# huggingface_hub only uses hf_xet (faster model downloads) if its package
# metadata is present, and imports it lazily, so PyInstaller misses both.
datas += copy_metadata("hf_xet")

binaries = collect_dynamic_libs("ctranslate2")

hiddenimports = (
    collect_submodules("pynput")
    + collect_submodules("pystray")
    + collect_submodules("keyring.backends")
    + ["hf_xet"]
)

a = Analysis(
    ["vibescribe.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "torchaudio", "torchvision", "transformers"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VibeScribe",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    # PyInstaller converts the PNG to .icns with Pillow on macOS.
    icon=["vibescribe/assets/vibescribe.png" if MACOS else "vibescribe/assets/vibescribe.ico"],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VibeScribe",
)

if MACOS:
    app = BUNDLE(
        coll,
        name="VibeScribe.app",
        icon="vibescribe/assets/vibescribe.png",
        bundle_identifier="io.github.jluster96.vibescribe",
        version=VERSION,
        info_plist={
            "CFBundleDisplayName": "VibeScribe",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "LSApplicationCategoryType": "public.app-category.productivity",
            "NSHighResolutionCapable": True,
            # Without this, macOS denies the microphone without asking.
            "NSMicrophoneUsageDescription": (
                "VibeScribe records your voice while you hold the push-to-talk key "
                "so it can transcribe it."
            ),
            # Without this, macOS won't ask for System Audio Recording (process taps).
            "NSAudioCaptureUsageDescription": (
                "VibeScribe records what your Mac plays when you pick Speaker or Call "
                "as the source, so it can transcribe it."
            ),
        },
    )
