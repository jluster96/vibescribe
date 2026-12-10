# VibeScribe Rust prototype

A throwaway prototype for [#19](https://github.com/jluster96/VibeScribe/issues/19): would a
rewrite in Rust (whisper.cpp through [`whisper-rs`](https://crates.io/crates/whisper-rs)) make
VibeScribe smaller and faster enough to be worth it?

It covers the core loop only. Hold a hotkey, speak, release, and the text is pasted where the
cursor is, and the clipboard is put back afterwards. It runs in a terminal, with no window, tray,
overlay, settings or history. It uses the same transcription settings as the Python app (beam 5,
VAD, English, no conditioning on previous text, 4 CPU threads) and the same 0.15 s hold delay,
so the numbers are comparable.

| Piece | Crate |
|---|---|
| Transcription | `whisper-rs` 0.16 (whisper.cpp), Metal on macOS |
| Microphone | `cpal` |
| Global hotkey | `rdev` |
| Paste | `arboard` (clipboard) + `enigo` (Ctrl+V / Cmd+V) |

## Set up (Windows)

whisper.cpp is C++, so the build needs a C++ compiler, CMake, and libclang (to generate the Rust
bindings), as well as Rust 1.88 or newer with the MSVC toolchain.

1. **Rust through rustup.** The Chocolatey `rust` package targets GNU and is too old (1.85).
   Remove it, so its `cargo` doesn't shadow rustup's:

   ```powershell
   choco uninstall rust
   winget install Rustlang.Rustup
   rustup default stable-x86_64-pc-windows-msvc
   ```

2. **CMake and LLVM:**

   ```powershell
   winget install Kitware.CMake LLVM.LLVM
   ```

3. **C++ compiler:** Visual Studio 2022 with the **Desktop development with C++** workload
   (Visual Studio Installer → Modify). It has to be a *complete* install: CMake and clang ignore
   one whose setup is paused or broken, even if `cl.exe` is on disk. Check with
   `vswhere -all -format text` (in `C:\Program Files (x86)\Microsoft Visual Studio\Installer`):
   the instance should show `isComplete: 1`.

Open a new terminal so the `PATH` changes apply, then check `cargo --version` (1.88 or newer)
and `cmake --version`.

[`.cargo/config.toml`](.cargo/config.toml) names the CMake generator (Visual Studio 17 2022).
Without it, the `cmake` crate replaces CMake's release flags with ones that have no `/O2`, and
whisper.cpp comes out unoptimized and about 7× slower. With another Visual Studio version,
change the generator there. After changing it, delete `target\release\build\whisper-rs-sys`,
because CMake refuses to reuse a build folder made with a different generator.

On macOS: `xcode-select --install`, `brew install cmake`, and rustup from
[rustup.rs](https://rustup.rs). Metal is on by default.

## Build

```powershell
cd prototype-rs
cargo build --release
```

The binary is `target\release\vibescribe-rs.exe`. The first build compiles whisper.cpp and takes
a few minutes.

## Try it

Download a model and the VAD model into `prototype-rs\models\` (ignored by git):

```powershell
mkdir models
curl.exe -L -o models\ggml-base.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin
curl.exe -L -o models\ggml-silero-v5.1.2.bin https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin
```

Then hold **Right Ctrl** (**Right Option** on macOS), speak, and release:

```powershell
target\release\vibescribe-rs.exe run --model models\ggml-base.bin --vad models\ggml-silero-v5.1.2.bin --save-wav models\last.wav
```

`--save-wav` keeps the last recording to use for the benchmark. Run with no arguments to see all
the options (`--prompt`, `--language`, `--hotkey`, `--threads`, `--cpu`). On macOS the terminal
needs Accessibility, Input Monitoring and Microphone permission.

## Compare with the Python app

From the repo root (downloads the models the first time):

```powershell
uv run python prototype-rs/bench/compare.py prototype-rs/models/last.wav --model base
```

It runs each engine in its own process and prints a table: time from launch until ready, time
to transcribe the WAV, and app size. For the Python app's size, build it first with
`uv run pyinstaller --noconfirm VibeScribe.spec`. Try `--model turbo` too, and
`--ggml ggml-base-q8_0.bin`: faster-whisper runs int8 models, while the default whisper.cpp
files are f16. A quantized file is the closer match.

The **Rust prototype** workflow builds the binary on Windows and macOS for every PR that changes
this folder and reports its size in the run summary. It also runs this comparison on a macOS
runner's CPU.

## What #19 asked

- [x] **`initial_prompt`** (vocabulary): `FullParams::set_initial_prompt`. With
      `no_context` on (the app's `condition_on_previous_text=False`), whisper.cpp still applies
      the prompt to the first window, like faster-whisper.
- [x] **Language selection**: `set_language`, including `"auto"`.
- [x] **VAD**: built into whisper.cpp (Silero, `enable_vad` + `set_vad_model_path`). It needs a
      separate small model file, about 1 MB.
- [x] **Binary size**, **startup time** and **CPU transcription speed**: see Results.
- [x] **macOS CPU speed**: see Results (macOS).
- [ ] **Metal on an Apple Silicon Mac**: not measured yet. It needs a real Mac, because the CI
      runner's GPU is emulated.
- [ ] **Effort to reach feature parity**: not estimated yet.

## Results

Windows 11, Intel Core i9-13900H, CPU only, 4 threads, the `base` model (the app's default).
The audio is 14.9 s of Windows text-to-speech, and both engines transcribed it word for word.

| | Python (faster-whisper, int8) | Rust (whisper.cpp, f16) | Rust (whisper.cpp, q8_0) |
|---|---|---|---|
| Startup to ready | 5.3–5.8 s | 2.3 s | 2.0 s |
| Transcription (median of 3) | **1.41–1.49 s** | 2.67 s | 2.29 s |
| Real-time factor | 0.10 | 0.18 | 0.15 |
| Program size | ~265 MB (PyInstaller) | **1.7 MB** | **1.7 MB** |
| Model size | ~145 MB | 148 MB | 82 MB |

- **Size:** a Rust build is about 150× smaller. The CI builds are about the same size on macOS
  with Metal.
- **Startup:** Rust is ready 3× sooner. Most of its 2 s is the warm-up pass over silence, which
  a real app would run in the background with the window already up. The model itself loads in
  0.2–0.3 s.
- **Speed:** on the CPU, faster-whisper (CTranslate2) is about **1.5× faster** than whisper.cpp,
  even with the 8-bit model. A rewrite doesn't make Windows CPU transcription faster.

### Why faster-whisper is faster on the CPU

The cause isn't beam search. With greedy decoding (`--beam 1`) the gap is about the same
(0.56 s against 0.95 s) as with beam 5 (1.49 s against 2.29 s). CTranslate2 runs Whisper's
matrix multiplies as int8 through Intel's oneDNN and fuses the model's layers into optimized
kernels. ggml's generic CPU kernels are slower at the same work on an Intel chip. More threads
don't help: past the 6 performance cores of the i9-13900H, extra threads land on the slower
efficiency cores.

### GPU (RTX 3050 Laptop, 4 GB, driver 555.99)

Same clip, `base`. faster-whisper uses CUDA float16, as the app does; whisper.cpp uses the q8_0
model.

| | faster-whisper, CUDA | whisper.cpp, CUDA 12.5 | whisper.cpp, Vulkan |
|---|---|---|---|
| Transcription, beam 5 (the app) | **0.35–0.57 s** | 0.53 s | 1.42 s |
| Transcription, greedy | 0.26–0.28 s | 0.33 s | 0.56 s |
| Startup to ready | 3.6–4.2 s | **0.8 s** | 1.5–3.0 s |
| Binary | (Python app) | 112 MB | 55 MB |
| GPU libraries the user needs | cuBLAS + cuDNN, ~1.3 GB download (#36) | cuBLAS + cudart, ~550 MB | none: `vulkan-1.dll` comes with the driver |

- **CUDA** almost matches faster-whisper (1.2–1.5× slower) and starts 4× sooner, but it doesn't
  remove #36's problem. It still needs NVIDIA's cuBLAS (`cublasLt64_12.dll` alone is 456 MB),
  and it runs only on NVIDIA cards.
- **Vulkan** needs nothing beyond the graphics driver and works on NVIDIA, AMD and Intel GPUs.
  With beam 5 it's slow, though: whisper.cpp runs each beam as a separate decode, and on the GPU
  that overhead is larger than the math. Greedy decoding on Vulkan (0.56 s) is close to CUDA.
- **Vulkan didn't see the RTX at first.** This PC's NVIDIA driver hadn't registered its Vulkan
  driver (`VulkanDriverName` empty in the display adapter's registry key), so whisper.cpp
  silently ran on the Intel iGPU. The numbers above set `VK_DRIVER_FILES` to the driver's
  `nv-vk64.json` to work around it, and reinstalling the driver should fix it properly. A
  shipped Vulkan build would need to show which GPU it's using, since this failure is silent.

### macOS (CI runner)

The workflow's `bench-macos` job runs `compare.py` on GitHub's Apple Silicon runner: an
**M1 virtual machine with 3 cores**. It uses the same sentence spoken by macOS `say` (12.1 s),
`base`, whisper.cpp's q8_0 model and 3 threads each. Results are in the run summary.

| CPU | faster-whisper (int8) | whisper.cpp (q8_0) |
|---|---|---|
| Transcription, beam 5 | 0.98 s | **0.85 s** |
| Transcription, greedy | 0.75 s | **0.63 s** |
| Startup to ready | 3.1–3.3 s | **1.1 s** |

- **On Apple Silicon, whisper.cpp is about 15% faster on the CPU**, the reverse of the Intel
  PC. faster-whisper's lead there comes from Intel's oneDNN int8 kernels, which it doesn't
  have on ARM.
- **Accuracy in this run:** with beam 5, faster-whisper misheard two words ("Pushed to
  talk", "a sentence are two"), while whisper.cpp only added a comma. With greedy decoding,
  both wrote "Pushed to talk". It's one synthetic clip, so treat it as a hint.
- **Metal isn't measurable on the runner:** 89 s for 12 s of audio, because the VM's GPU is
  emulated. On a real Mac, Metal is where the biggest gain is expected, since faster-whisper
  can't use the Mac GPU at all (#37).

### Building the GPU versions on Windows

- **Vulkan:** install the Vulkan SDK (`winget install KhronosGroup.VulkanSDK`), then
  `cargo build --release --features vulkan --target-dir C:\v`. The short target folder is
  needed: the Vulkan backend builds a shader generator so deep inside `target\` that MSBuild
  hits Windows' 260-character path limit. `subst` doesn't help, because MSBuild resolves it back
  to the long path. Enabling long paths in Windows might.
- **CUDA:** install a CUDA Toolkit your driver supports. `nvidia-smi` shows the newest CUDA
  version (12.5 for driver 555, `winget install Nvidia.CUDA --version 12.5`). In a terminal
  opened after the install (so `CUDA_PATH_V12_5` is set), run
  `cargo build --release --features cuda --target-dir C:\v\cu`. It takes about 13 minutes. To
  run it, put `%CUDA_PATH%\bin` on `PATH` for the cuBLAS DLLs.
- Run `bench/compare.py --gpu --exe <path to the GPU build>` to compare it with
  faster-whisper on CUDA.

## Notes from building it

- **macOS:** `rdev::listen` has to run on the main thread, or it crashes on recent macOS. The
  prototype listens on the main thread and hands work to other threads. A real app would need a
  UI toolkit (Tauri) that's also happy sharing the main thread, the same problem the Python app
  has with Tk and AppKit.
- **Windows:** a low-level keyboard hook that's slow to return gets removed silently, so the
  listener only forwards events to a recorder thread.
- **Models:** whisper.cpp uses GGML files, not faster-whisper's CTranslate2 ones, so a rewrite
  means existing users download their models again.
- **Not covered:** system audio (Speaker/Call), live transcription while recording, the cloud
  engine, the UI. These are where most of the porting effort would go.
