# VibeScribe

**Hold a key, speak, let go, and your words are typed wherever your cursor is.**

VibeScribe is a push-to-talk dictation app for Windows and macOS. It runs OpenAI's Whisper speech recognition model locally on your computer (via [faster-whisper](https://github.com/SYSTRAN/faster-whisper)), so it works offline and your audio never leaves your machine. If you'd rather use a cloud API, you can bring your own key.

<!-- Add a demo GIF here: docs/demo.gif -->

## Features

- **Push-to-talk anywhere.** Hold **Right Ctrl** (**Right Option** on a Mac) in any app, speak, release. The transcription is copied to the clipboard, and with auto-paste on, typed into the app you're in.
- **Private and offline.** Transcription runs on your computer: on the CPU, or on the GPU if you turn that on (an NVIDIA card, or an Apple Silicon Mac's). After a model's one-time download, no internet connection is needed.
- **Fast on ordinary laptops.** faster-whisper with int8 quantization; models from `tiny` to `large-v3`, including `turbo`.
- **Accurate with your vocabulary.** Add names and jargon ("PostgreSQL, Kubernetes") so Whisper spells them right.
- **Optional cloud transcription.** Use your own API key with OpenAI, Groq or any OpenAI-compatible endpoint. Keys are stored in Windows Credential Manager or the macOS Keychain, never in a file.
- **See that it's hearing you.** A live waveform and timer while you record, so a muted or wrong microphone shows up right away. When the window is minimized, a small floating pill does the same, fades back while idle, and shows **✓ Inserted** once the text is in: drag it wherever it's out of the way.
- **History that sticks around.** Past transcriptions are kept between sessions, grouped by day and searchable, each with Copy and Delete (with Undo). Turn saving off in Settings if you'd rather not keep them.
- **Keeps your clipboard.** After auto-pasting, whatever you had copied before is put back.
- **Stays out of the way.** System tray icon (the Dock on a Mac).
- **Transcribe what your computer plays.** On Windows and macOS 14.2 or later, flip the **Mic | Speaker** switch to transcribe a meeting, video or podcast instead of your voice, and flip it back to dictate.
- **Call transcripts.** On Windows and macOS 14.2 or later, **Call** records your microphone and your speakers together and gives a transcript with timestamped turns labelled **You**, **Speaker 1**, **Speaker 2**… (rename them to real names), which you can copy or export as `.txt` or `.md`.
- **Configurable.** Any hotkey, microphone, language (or auto-detect), and model.

## Install

### Download (recommended)

From [Releases](https://github.com/jluster96/vibescribe/releases), download the latest:

- **Windows:** `VibeScribe-…-windows.zip`. Unzip it anywhere and run `VibeScribe.exe`. The build is not code-signed yet, so Windows SmartScreen may warn you the first time. Choose **More info → Run anyway**.
- **Mac (Apple Silicon):** `VibeScribe-…-macos-arm64.zip`. Unzip it and drag `VibeScribe.app` to Applications. It isn't signed with an Apple Developer ID yet, so macOS blocks it the first time: open it, choose **Done**, then go to **System Settings → Privacy & Security** and click **Open Anyway**. Or run `xattr -dr com.apple.quarantine /Applications/VibeScribe.app` once in Terminal. Intel Macs: run from source for now.

### From source

Requires Python 3.10 to 3.13. Pick either path.

**With [uv](https://docs.astral.sh/uv/):**

```bash
git clone https://github.com/jluster96/vibescribe
cd vibescribe
uv run vibescribe
```

**With pip:**

```bash
git clone https://github.com/jluster96/vibescribe
cd vibescribe
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m vibescribe
```

On a Mac, use `source .venv/bin/activate` instead of `.venv\Scripts\activate`. If you use Homebrew's Python, install Tk support first with `brew install python-tk`.

You can also `pip install .` to get a `vibescribe` command.

### GPU acceleration (NVIDIA)

On Windows, turn on **Settings → Use NVIDIA GPU** to run the local model on an NVIDIA graphics card. The bigger the model, the more it helps. Timed on a 92-second recording, on a laptop with an i9-13900H CPU and an RTX 3050 laptop GPU (4 GB):

| Model | CPU | GPU | GPU is | GPU memory |
| --- | --- | --- | --- | --- |
| `base` | 3.9 s | 1.9 s | 2× faster | 0.4 GB |
| `small` | 11.7 s | 3.9 s | 3× faster | 0.8 GB |
| `turbo` | 40.6 s | 6.1 s | 6.6× faster | 1.9 GB |
| `large-v3` | 67.5 s | 16.0 s | 4.2× faster | 3.6 GB |

GPU memory is the most each model used on that GPU, including what CUDA itself takes. `tiny` needs about 0.3 GB and `medium` about 1.9 GB. **Settings → Model** shows these figures too.

Times are for transcription only, after the model has loaded. The RTX 3050 is an entry-level card, so results on other GPUs will differ.

It needs a recent NVIDIA driver and NVIDIA's CUDA 12 cuBLAS library, which isn't included with VibeScribe, to keep the download small. The first time you turn the switch on, VibeScribe offers to download it: a one-time download of about 553 MB from PyPI (771 MB on disk), saved in the `cuda` folder inside the data folder and checked against a fixed hash. Dictation keeps working on the CPU while it downloads, and the GPU is used as soon as it's done. **Remove the GPU libraries** under the switch deletes that copy again.

Nothing is downloaded if VibeScribe finds cuBLAS already on the computer. It looks in this order:

1. a copy it downloaded before;
2. NVIDIA's pip packages, when running from source: `uv sync --extra cuda`, then `uv run --extra cuda vibescribe` (with pip: `pip install nvidia-cublas-cu12`);
3. the [CUDA Toolkit 12](https://developer.nvidia.com/cuda-downloads), on `PATH` or under `CUDA_PATH`.

cuDNN isn't needed: CTranslate2 doesn't use it for Whisper.

RTX cards run the model in float16. Older cards that can't, such as the GTX 10-series, run it in int8 (or float32 on the oldest), which is still faster than the CPU; Settings shows which under the switch, for example **Running on the GPU (int8_float32)**.

If the GPU can't be used (no NVIDIA GPU, a failed download, an old driver), VibeScribe runs the model on the CPU instead, and Settings says why under the switch. The log (`vibescribe.log` in the data folder) has the details. Apple Silicon Macs have a GPU switch of their own: see the next section.

### GPU acceleration (Apple Silicon)

On an Apple Silicon Mac, turn on **Settings → Model → Use the GPU (Apple Silicon)** to run the local model on the Mac's GPU. faster-whisper has no GPU support on macOS, so with the switch on VibeScribe runs [whisper.cpp](https://github.com/ggml-org/whisper.cpp) with Metal instead. It helps most with the bigger models, such as `turbo` and `large-v3`. Intel Macs don't have the switch. CPU and GPU timings will be added here once they've been measured on Apple Silicon hardware.

whisper.cpp isn't included with VibeScribe. The first time you turn the switch on, VibeScribe asks before downloading it: a one-time download of about 4 MB from PyPI ([pywhispercpp](https://pypi.org/project/pywhispercpp/)'s wheel for the app's Python), saved in the `whisper-cpp` folder inside the data folder and checked against a fixed hash. Choose **No** and the switch goes back off, with nothing downloaded. **Remove the Apple Silicon engine** under the switch deletes that copy again.

whisper.cpp uses its own model files, so each model is downloaded once more the first time you use it on the GPU, from [whisper.cpp's model repository](https://huggingface.co/ggerganov/whisper.cpp) on Hugging Face, into `models/whisper.cpp`. They're about the same size as the CPU models. Deleting a model in **Settings → Model** deletes both copies. Silence is filtered out before whisper.cpp hears it, with the same voice detector the CPU uses, so a silent recording gives no text rather than a made-up "Thank you."

When running from source, `uv sync --extra metal` installs pywhispercpp into the environment, and VibeScribe uses that instead, without asking. Run it with `uv run --extra metal vibescribe` (with pip: `pip install pywhispercpp`).

If the GPU can't be used (a failed download, no Metal device, an error loading a model), VibeScribe runs the model on the CPU with faster-whisper instead, and Settings says why under the switch. The log has the details.

### macOS

The first time, macOS asks for two permissions. With the downloaded app they're granted to VibeScribe; when running from source they go to the app you launched it from (Terminal, iTerm, VS Code...):

- **Accessibility**, so the push-to-talk key works in other apps and auto-paste can press ⌘V. VibeScribe asks macOS to show its prompt, but macOS doesn't always show it (for example when an older version is still in the list). Until it's allowed, the main window says so, with an **Open Accessibility Settings** button: switch VibeScribe on there, and the hotkey starts working within a couple of seconds, without a restart. If the key still does nothing, quit and reopen VibeScribe, and if needed also allow it under **Input Monitoring**.
- **Microphone**, asked the first time you record.

Recording what the Mac plays (the **Speaker** or **Call** source) asks for a third, **System Audio Recording**, the first time. If a Speaker recording says "Nothing was playing" while something was, allow it in **System Settings → Privacy & Security → Screen & System Audio Recording**, under **System Audio Recording Only**. This needs macOS 14.2 or later. On older versions there's no Speaker source; a device or app that passes system audio to VibeScribe as a microphone works instead.

Because the downloaded app isn't signed with a Developer ID, macOS treats each new version as a different app: after updating, remove VibeScribe from the Accessibility list (and from System Audio Recording, if you use it) and allow it again.

There's no menu bar icon on macOS. Minimize the window (⌘M) to get the floating pill, which shows the waveform while you dictate in other apps, on every Space and over full-screen apps. Use the Dock icon to bring the window back, **VibeScribe → Settings…** (⌘,) for settings, and ⌘Q (or closing the window) to quit.

The **fn** (Globe) key can't be used as a hotkey. macOS uses it for its own shortcuts, and many keyboards, such as Logitech's, never send it to the Mac. Right Option is the default; F13–F19 or a combination like Option+D also work.

## Usage

1. Start VibeScribe. The first launch downloads the default `base` model (~145 MB); the status line shows progress.
2. Click into any text field, **hold Right Ctrl** (**Right Option** on a Mac), speak, and release.
3. The text is typed into the app you're in, and added to VibeScribe's history. With **auto-paste** off in Settings (⚙), it's copied to the clipboard instead.

Long dictations are transcribed while you speak: every few seconds, what you've said so far is cut at a pause and sent to the model, so when you release the key only the last few seconds are left to do.

You can also click the round **Record** button in the window, then click it again to stop. That transcription is copied to the clipboard rather than pasted, since VibeScribe has the focus. **Play** replays the last recording and **Transcribe again** (↻) runs it through the model once more. While a transcription is running, **Cancel** discards it.

The **Mic | Speaker** switch next to Settings picks what the next recording listens to: your microphone, or whatever your speakers or headphones are playing. It's there on Windows and on macOS 14.2 or later, where Speaker records everything the Mac plays except VibeScribe's own **Play**. Hover over either side to see which device it will use. While the window is minimized, the round button on the left of the floating pill does the same, and the tray menu has it under **Listen to**. The switch is locked while recording or transcribing, and your choice is kept after a restart.

### Calls

Choose **Call** on the same switch to record both sides of a call: your microphone as **You**, and what the speakers play as the other side. Start and stop it with the hotkey or the Record button, as usual. While it records, the waveform shows you on the left in blue and the others on the right in pink. When it stops, both sides are transcribed and merged into turns, one paragraph per turn, each with its time. The people on the other side are told apart by their voices:

```
[00:00:03] You:
Hi, thanks for joining. Can everyone hear me?

[00:00:07] Speaker 1:
Yes, loud and clear.

[00:00:09] Speaker 2:
Same here. Should we start with the roadmap?
```

The transcript is saved in history, marked **Call**, and copied to the clipboard. It is never pasted into the app you're in. A call card shows the first few lines; **Show all** expands it, and the export button (or **E**) saves it as `.txt` or `.md`.

To put names to the speakers, use the people button on the call's card (or **R**): type a name for each, such as "Speaker 1" → "Alex". The names apply to the whole transcript and its exports, and are kept in history. If one person was split into two speakers, give both the same name to merge them; Ctrl+Z (⌘Z) undoes a rename.

Speakers are told apart on your computer, with a small voice model (26 MB, downloaded once on the first call) and no account or key. It works best when people take turns; with very similar voices, or people talking over each other, it can merge two people or split one. Turn it off with **Tell apart the people on the other side of a call** in Settings, and the other side is labelled **Others** as before.

Use headphones: sound from speakers reaches the microphone too. VibeScribe drops your side's text when it's a quieter copy of what the others just said, but headphones avoid the echo in the first place. Recording other people may require their consent.

Calls of an hour or more work too. Both sides are transcribed in chunks of about 25 seconds while the call goes on (the status row shows **Transcript ready to 38:00**), so the transcript is ready a few seconds after you stop. If a chunk can't be transcribed, even after trying again, the transcript says so for that stretch (`[transcription failed 00:12:30–00:13:00]`) and keeps the rest. **Play** and **Transcribe again** work on the whole call; the audio is kept in memory as 16-bit, about 230 MB for an hour, until the next recording.

With the cloud engine, call mode needs a model that returns timestamps (`whisper-1` on OpenAI, or Groq's Whisper models); others show an error.

In the history list, Tab to a transcription and use ↑ and ↓ to move between them, **C** or Enter to copy, and Delete to remove one. Ctrl+Z (⌘Z) undoes a delete.

Right Ctrl was chosen because holding it alone does nothing in Windows or common apps. Mac laptop keyboards have no Right Ctrl, so on macOS the default is Right Option, which is just as inert when held alone. Recording starts after you've held it for a moment, so shortcuts like Right Ctrl+C still work normally. Any other key or combination can be set in Settings.

The middle mouse button and the side buttons (back and forward) can be the hotkey too, alone or with a modifier such as Option: click **Change** in Settings and press the button. Hold it to dictate, or tap it with tapping on. Left and right click can't be used, and a double-click isn't a trigger, since those are needed for everything else. VibeScribe can't stop the click from also reaching the app under the pointer, so a middle click still opens a link in a new tab and the side buttons still go back and forward in a browser. On a Mac, mouse software such as Logi Options+ can instead map a button to a key like F13, and F13 can be the hotkey.

### Tap instead of hold

For long dictation, turn on **Settings → Recording → Tap the key to start and stop**. Then tap Right Ctrl once to start recording, and tap it again to stop and transcribe. A tap is a press of the key alone shorter than half a second; Right Ctrl+C doesn't count. Holding the key still works as before: it records until you let go. A dictation started with a tap stops by itself after 30 seconds without speech, in case you forget the second tap; speaker recordings and calls don't.

With tapping on, **Type the text while I speak** (experimental) types each part of a long dictation into the app as soon as it's transcribed: after each pause of a moment, or every few seconds if you talk without one, instead of all at once at the end. It types the text rather than pasting it, so your clipboard isn't touched. If you switch to another window while it's typing, it stops, and the rest is copied to the clipboard when you finish. Cancelling stops the typing but can't take back what's already typed. Calls are never typed. This needs tapping because while a key is held down, typed letters would turn into shortcuts (Ctrl+H, Ctrl+E…): if you hold the key instead, the text is typed when you let go. It works whether auto-paste is on or off. It's experimental: punctuation where one part meets the next may be off.

## Settings

Settings (⚙) has a section for each group of settings, listed on the left. Every change applies right away.

| Section | Setting | What it does |
| --- | --- | --- |
| General | Paste into the active app | Types the transcription where your cursor is, as well as copying it |
| | Put back the clipboard | After pasting, puts back what you had copied before |
| | Keep history | Saves transcriptions between sessions (see [Privacy](#privacy-and-offline-use)) |
| | Start VibeScribe when I log in | Starts VibeScribe when you log in to Windows or macOS. It reads the setting from the system, so turning it off in Task Manager shows here too |
| | Data folder | **Open** shows where settings, history, logs and models are kept |
| Recording | Push-to-talk key | Click **Change** and press the key or combination you want (Esc cancels) |
| | Tap the key to start and stop | Tap to start and tap again to stop; holding the key still works. See [Tap instead of hold](#tap-instead-of-hold) |
| | Type the text while I speak (experimental) | With tapping on: types each part of a long dictation as it's transcribed |
| | Microphone | The microphone to dictate with, or **Default microphone**. If the saved one is gone, the default is used |
| | Speaker (Windows, macOS 14.2+) | The speakers or headphones whose sound is transcribed when the switch is on **Speaker**. **Default speakers** follows whatever Windows is playing to when a recording starts, so plugging in headphones needs no change here. If the saved one is gone, the default speakers are used. On a Mac there's one choice, **All sound on this Mac** |
| Calls (Windows, macOS 14.2+) | Tell apart the people on the other side of a call | Labels the other side's turns Speaker 1, Speaker 2… by voice. Off: one **Others** label |
| Transcription | Engine | **Local (offline)** or **Cloud API (your key)** |
| | Language | A specific language, or auto-detect |
| | Custom words | Names and terms Whisper should spell correctly |
| Model (local) | Model | `tiny`, `base`, `small`, `medium`, `turbo`, `large-v3`. Bigger is more accurate but slower. The list shows each model's download size, how much graphics memory it needs on an NVIDIA GPU, and whether it's on this computer |
| | Delete (🗑) | Deletes a downloaded model to free disk space. The model in use can't be deleted: pick another one first. A deleted model downloads again if you pick it later |
| | Use NVIDIA GPU (Windows) | Runs the model on an NVIDIA graphics card, falling back to the CPU. The first time, offers to download NVIDIA's GPU libraries (553 MB); **Remove the GPU libraries** deletes them. See [GPU acceleration](#gpu-acceleration-nvidia) |
| | Use the GPU (Apple Silicon) | Runs the model on the Mac's GPU with whisper.cpp, falling back to the CPU. The first time, offers to download whisper.cpp (4 MB); **Remove the Apple Silicon engine** deletes it. See [GPU acceleration (Apple Silicon)](#gpu-acceleration-apple-silicon) |
| Model (cloud) | Provider, URL, model, key | Presets for OpenAI and Groq, or any OpenAI-compatible endpoint |

Settings, transcription history (`history.jsonl`), logs and models are stored per user in `%APPDATA%\VibeScribe` on Windows and `~/Library/Application Support/VibeScribe` on macOS. **Settings → Data folder → Open** shows the exact location.

> If you run from source with the **Microsoft Store** version of Python, Windows silently redirects that folder to `%LOCALAPPDATA%\Packages\PythonSoftwareFoundation.Python.3.x_…\LocalCache\Roaming\VibeScribe`. `uv run` avoids this by using its own Python; with pip, a Python from python.org does too.

## Privacy and offline use

- **Local engine (default):** audio is recorded into memory and transcribed on your computer. Nothing is sent anywhere, and recordings are never written to disk.
- **History:** the text of each transcription and call transcript (not the audio) is saved in `history.jsonl` in the data folder, up to the last 500. Turn off **Keep transcription history on this computer** in Settings to stop saving, and use **Clear all** to delete what's there.
- **Models:** each model is downloaded once from Hugging Face the first time you select it (the speaker model, the first time you record a call) and saved to the `models` folder inside the data folder above. After that VibeScribe loads it from disk without contacting the network. For a computer with no internet access, copy that `models` folder from a machine where the model has already been downloaded.
- **GPU libraries (Windows):** downloaded from PyPI only if you turn on **Use NVIDIA GPU** and agree to the download, and saved to the `cuda` folder inside the data folder.
- **whisper.cpp (Apple Silicon):** downloaded from PyPI only if you turn on **Use the GPU (Apple Silicon)** and agree to the download, and saved to the `whisper-cpp` folder inside the data folder. Its models are then downloaded from Hugging Face once each, the first time each is used on the GPU.
- **Cloud engine (opt-in):** recordings are sent to the provider you configure and billed to your key. If the request fails, VibeScribe shows an error; it never falls back to sending audio somewhere you didn't choose.

## How it works

```mermaid
flowchart LR
    K[Global hotkey<br/>pynput] -->|hold / release| UI[Tk main thread]
    UI -->|start / stop| R[Recorder<br/>16 kHz mono, in memory]
    R -->|chunks cut at pauses,<br/>while recording| W[Transcription worker]
    W -->|local| FW[faster-whisper<br/>int8 on CPU, or NVIDIA GPU]
    W -->|local, Apple Silicon GPU| WC[whisper.cpp<br/>Metal]
    W -->|optional| API[OpenAI-compatible API]
    W -->|text| UI
    UI --> C[Clipboard + auto-paste]
```

Tk is only touched on the main thread. The hotkey listener, the transcription worker and the tray icon (Windows and Linux only; macOS requires AppKit on the main thread, which Tk owns) run on their own threads and hand results back through a queue, so the window never freezes while a model loads or transcribes.

```
vibescribe/
  app.py            entry point: logging, DPI awareness, main loop
  audio.py          recording, playback, resampling
  mac_audio.py      system audio on macOS: a Core Audio process tap
  chunker.py        cutting a recording into chunks at pauses, while it's made
  live.py           feeding a recording to the transcriber in chunks
  levels.py         mic loudness and waveform bar heights
  calls.py          call transcripts: merging turns, bleed filter, formats, renaming
  speakers.py       telling call speakers apart: voice fingerprints and grouping
  history.py        transcription history (history.jsonl)
  transcriber.py    background worker and chunked streams
  engines/          speech engines behind one interface: faster-whisper (local), whisper.cpp
                    (Apple Silicon GPU), cloud API
  gpu_options.py    the GPU switch per platform, and what turning it on needs
  cuda_libs.py      finding NVIDIA's GPU libraries (Windows)
  apple_gpu.py      finding whisper.cpp for the Apple Silicon GPU
  downloads.py      optional add-ons and models: pinned, hash-checked downloads
  model_files.py    where downloaded models are kept
  cloud.py          optional OpenAI-compatible API client
  hotkeys.py        push-to-talk state machine + pynput keyboard and mouse listeners
  settings.py       settings dataclass, load/save, migration
  models.py         model and language choices
  ui/               main window, settings dialog, floating waveform, history list, theme
tests/              unit tests (no microphone or GPU needed)
```

## Development

```bash
uv sync                      # or: pip install -r requirements.txt pytest ruff
uv run pytest                # tests
uv run ruff check .          # lint
uv run ruff format .         # format
uv run pyinstaller VibeScribe.spec   # build the app for this OS, in dist/
```

CI runs lint and tests on Windows, macOS and Linux for every pull request. It checks the plain-pip install on Windows and macOS when the dependency lists change, and builds the Windows and macOS apps when packaging files change, checking that each one starts (`scripts/smoke_test.py`). After merging, `main` runs lint, the Linux tests and both app builds. Changes that only touch docs skip the tests. Pushing a tag like `v0.4.0` tests, builds and publishes a release with both zipped builds.

After changing dependencies in `pyproject.toml`, refresh the lockfile and `requirements.txt`:

```bash
uv lock
uv export --format requirements-txt --no-dev --no-hashes --no-emit-project -o requirements.txt
```

## Roadmap

- A signed and notarized macOS app, and an Intel Mac build

## Credits

VibeScribe downloads these models the first time they're needed; they aren't bundled with the app.

- **Speech recognition:** OpenAI's [Whisper](https://github.com/openai/whisper) models (MIT), run with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT) in the CTranslate2 format SYSTRAN publishes. On the Apple Silicon GPU, run with [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT) through [pywhispercpp](https://github.com/absadiki/pywhispercpp) (MIT), in the GGML format whisper.cpp publishes.
- **Telling call speakers apart:** [WeSpeaker](https://github.com/wenet-e2e/wespeaker)'s ResNet34 speaker model ([Apache-2.0](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34)), trained on the [VoxCeleb](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/) dataset, run with [ONNX Runtime](https://onnxruntime.ai/) (MIT).

## License

[MIT](LICENSE)
