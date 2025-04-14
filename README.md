# VibeScribe

VibeScribe is a voice recording and transcription application that allows you to quickly record, play, and transcribe audio using OpenAI's Whisper speech recognition model.

## Features

- Modern dark-themed UI
- Voice recording with audio playback
- Automatic transcription using OpenAI's Whisper model
- Global hotkey support to start/stop recording from any application
- System tray integration
- Auto-paste option to automatically paste transcriptions
- Multiple Whisper model options (tiny, base, small, medium, large)
- Audio device selection
- Customizable hotkeys

## Requirements

- Python 3.7+
- Required packages (install using `pip install -r requirements.txt` or `uv run vibescribe.py`)

## Installation

1. Clone or download this repository
2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```
   (for uv users, go to next step)
3. Run the application:
   ```
   python vibescribe.py
   ```
   For uv users:
   ```
   uv run vibescribe.py
   ```

For Windows users, you can also use the installation script:
```
powershell -ExecutionPolicy Bypass -File vibescribe_install.ps1
```

## Usage

1. Click "Record" to start recording audio
2. Click "Stop Recording" to stop recording
3. Click "Play" to listen to the recorded audio
4. Click "Transcribe" to transcribe the audio to text
5. The transcription will appear in the text box and be copied to your clipboard
6. If auto-paste is enabled, the transcription will automatically be pasted

### Hotkeys

By default, pressing Ctrl+Space will start recording, and releasing it will stop recording and automatically transcribe. You can customize this hotkey in the settings.

## Settings

Click the gear icon (⚙) to access settings:

- **Enable Auto-Paste**: Automatically paste transcriptions when completed
- **Shortcut Key**: Customize the global hotkey for recording
- **Audio Input Device**: Select your preferred microphone/speaker
- **Whisper Model**: Choose the Whisper model to use for transcription:
  - **tiny**: 39M parameters, ~1GB VRAM, fastest
  - **base**: 74M parameters, ~1GB VRAM, fast
  - **small**: 244M parameters, ~2GB VRAM, balanced
  - **medium**: 769M parameters, ~5GB VRAM, accurate
  - **large**: 1550M parameters, ~10GB VRAM, most accurate

## Project Structure

- `vibescribe.py` - Main entry point
- `vibescribe/` - Package directory
  - `__init__.py` - Package initialization
  - `app.py` - Main application class
  - `components.py` - UI components like ToggleSwitch
  - `styles.py` - UI styling code
  - `utils.py` - Helper functions
- `toggleon.png` and `toggleoff.png` - Toggle switch images
- `settings.json` - User settings file (created on first run)
- `vibescribe_icon` - Application icon

## License

MIT License 