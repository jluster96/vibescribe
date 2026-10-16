# -*- mode: python ; coding: utf-8 -*-
# Build the Windows app:  pyinstaller VibeScribe.spec
# Output: dist/VibeScribe/VibeScribe.exe (a folder build; zip it to distribute).
# Models are not bundled; each one downloads on first use, then works offline.

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

datas = [("vibescribe/assets", "vibescribe/assets")]
datas += collect_data_files("faster_whisper")  # Silero VAD model

binaries = collect_dynamic_libs("ctranslate2")

hiddenimports = (
    collect_submodules("pynput")
    + collect_submodules("pystray")
    + collect_submodules("keyring.backends")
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
    icon=["vibescribe/assets/vibescribe.ico"],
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
