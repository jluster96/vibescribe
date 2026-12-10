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

`bench/dataset.py` downloads a test set of 44 dictation-length clips (4–20 s, 6.5 min in
all) with reference transcripts into `models\dataset\`:

- **LibriSpeech test-clean**: clean read speech.
- **LibriSpeech test-other**: harder read speech, with accents and noisier recordings.
- **Earnings-22**: spontaneous speech from earnings calls, with fillers, accents and
  phone-quality audio. It's the closest to dictation.

`bench/compare.py --dataset` then transcribes every clip with both engines. Each engine runs in
its own process and loads the model once, like push-to-talk. The script reports startup time,
mean time per clip, real-time factor, and word error rate (WER) for each source. WER is computed
after Whisper's English text normalizer, so case, punctuation, numbers and fillers don't count.

```powershell
uv run python prototype-rs/bench/dataset.py
uv run --with whisper-normalizer python prototype-rs/bench/compare.py --dataset --model base --ggml ggml-base-q8_0.bin
```

Options: `--model turbo --ggml ggml-large-v3-turbo-q8_0.bin`, `--beam 1` (greedy), `--gpu`
(faster-whisper on CUDA, and the Rust build's GPU backend), `--exe` (a GPU build), `--threads`.
WAV files instead of `--dataset` (e.g. your own, saved with `run --save-wav`) give speed only.
Each run's transcripts are saved in `models\results\`. Use quantized whisper.cpp models
(`q8_0`): faster-whisper runs int8 on the CPU.

The **Rust prototype** workflow builds the binary on Windows and macOS for every PR that changes
this folder and reports its size. It also runs this comparison on a macOS runner's CPU.

## What #19 asked

- [x] **`initial_prompt`** (vocabulary): `FullParams::set_initial_prompt`. With
      `no_context` on (the app's `condition_on_previous_text=False`), whisper.cpp still applies
      the prompt to the first window, like faster-whisper.
- [x] **Language selection**: `set_language`, including `"auto"`.
- [x] **VAD**: built into whisper.cpp (Silero, `enable_vad` + `set_vad_model_path`). It needs a
      separate small model file, about 1 MB.
- [x] **Size, startup, speed and accuracy** on Windows (CPU, CUDA, Vulkan) and on the macOS
      CPU: see Results.
- [ ] **Metal on an Apple Silicon Mac**: not measured yet. It needs a real Mac, because the CI
      runner's GPU is emulated.
- [ ] **Effort to reach feature parity**: not estimated yet.

## Results

All results use the 44-clip test set: beam 5 unless noted, VAD, English, and whisper.cpp's
`q8_0` models unless noted. "Per clip" is the mean time to transcribe one clip, the wait after
releasing the key for a dictation of that length. WER is over all 44 clips (lower is better).
Earnings-22 alone is about 20–28% for every engine, because its references keep repeated words
that Whisper drops.

**Size:** 1.7 MB for the Rust binary (CPU build; 2.3 MB on macOS with Metal), against about
265 MB for the PyInstaller app. GPU builds: 55 MB (Vulkan) and 112 MB (CUDA, plus about 550 MB
of NVIDIA's cuBLAS DLLs). Models are separate in both, and similar in size.

### Windows: Intel Core i9-13900H, 4 CPU threads

| | faster-whisper | whisper.cpp |
|---|---|---|
| `base`: per clip | **0.60 s** | 1.68 s |
| `base`: WER | **11.0%** | 12.1% |
| `base`: startup | 3.7 s | **1.1 s** |
| `turbo`: per clip | **9.9 s** | 26.7 s |
| `turbo`: WER | **8.1%** | 8.6% |
| `turbo`: startup | **12.9 s** | 25.6 s |

### Windows GPU: RTX 3050 Laptop (4 GB)

faster-whisper uses CUDA float16, as the app does.

| | faster-whisper, CUDA | whisper.cpp, CUDA | whisper.cpp, Vulkan |
|---|---|---|---|
| `base`: per clip | **0.26 s** | 0.38 s | 0.92 s |
| `base`: WER | **10.8%** | 11.4% | 13.2% |
| `base`: startup | 3.3 s | **0.8 s** | 1.6 s |
| `turbo`: per clip | **1.17 s** | 1.82 s | 4.73 s |
| `turbo`: per clip, greedy | **1.18 s** | 1.75 s | 4.08 s |
| `turbo`: WER | 8.0% | 8.6% (`q5_0`: **7.6%**, but 3.0 s per clip) | 9.0% |
| `turbo`: startup | 5.3 s | **3.1 s** | 7.7 s |

### macOS CPU: GitHub's M1 runner (a VM, 3 cores, 3 threads)

| | faster-whisper | whisper.cpp |
|---|---|---|
| `base`: per clip | **1.24 s** | 1.39 s |
| `base`: per clip, greedy | 0.99 s | 1.02 s |
| `base`: WER | **11.7%** | 12.3% |
| `base`: startup | 6.0 s | **1.7 s** |
| `turbo`: per clip | **10.7 s** | 12.4 s |
| `turbo`: per clip, greedy | 11.0 s | **9.7 s** |
| `turbo`: WER | 8.0% | 8.0% |
| `turbo`: startup | 25.4 s | **14.9 s** |

### What the results say

- **Accuracy is about the same.** whisper.cpp's WER is within about 0.5–1 point of
  faster-whisper everywhere except Vulkan with `base`. `turbo` cuts WER from about 11% to 8%
  with either engine.
- **On Windows, faster-whisper is faster at everything except startup.** On the CPU it's 2.7–2.8×
  faster; on CUDA, 1.5× faster; on Vulkan, 3.5–4× faster. On these short clips the gap is wider
  than on the single 15 s clip measured earlier (1.5× on the CPU): whisper.cpp pays a larger
  fixed cost per transcription.
- **On the Mac CPU it's close to even.** faster-whisper is 10–15% faster with beam 5, and
  whisper.cpp about 10% faster with `turbo` and greedy. The earlier single-clip result
  (whisper.cpp 15% faster) didn't hold up on the test set. Metal, where whisper.cpp should win
  clearly, still needs a real Mac.
- **Beam search isn't the cause.** Greedy decoding barely changes either engine's time on CUDA
  with `turbo`. The cost is in the encoder, which runs a full 30 s window for every clip.
- **Quantization:** with whisper.cpp on CUDA, `q5_0` had the best WER here (7.6%) but was 1.6×
  slower than `q8_0` on this GPU.
- **Startup:** whisper.cpp starts 2–4× faster with `base`. With `turbo` on the PC CPU it's slower,
  because its warm-up pass over silence makes the big model write invented text. A real app
  would warm up differently, or in the background.
- **The subgen benchmark** (Tesla P4, `turbo`) found whisper.cpp 1.3× faster than faster-whisper
  int8. That card is Pascal, where faster-whisper can't use float16. On this RTX card, with
  tensor cores and float16, faster-whisper is ahead, as the subgen author expected.

### Why faster-whisper is faster on Intel CPUs

The cause isn't beam search: with greedy decoding the gap is about the same. CTranslate2 runs
Whisper's matrix multiplies as int8 through Intel's oneDNN and fuses the model's layers into
optimized kernels. ggml's generic CPU kernels are slower at the same work on an Intel chip, and
on ARM (the Mac) neither engine has that advantage. More threads don't help: past the 6
performance cores of the i9-13900H, extra threads land on the slower efficiency cores.

### GPU notes

- **CUDA** still needs NVIDIA's cuBLAS (`cublasLt64_12.dll` alone is 456 MB) and only runs on
  NVIDIA cards, so it doesn't remove #36's download.
- **Vulkan** needs nothing beyond the graphics driver and works on NVIDIA, AMD and Intel GPUs,
  but it was the slowest GPU option here.
- **Vulkan didn't see the RTX at first.** This PC's NVIDIA driver hadn't registered its Vulkan
  driver (`VulkanDriverName` empty in the display adapter's registry key), so whisper.cpp
  silently ran on the Intel iGPU. The numbers above set `VK_DRIVER_FILES` to the driver's
  `nv-vk64.json` to work around it, and reinstalling the driver should fix it properly. A
  shipped Vulkan build would need to show which GPU it's using.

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
