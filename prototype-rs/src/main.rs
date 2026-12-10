//! VibeScribe Rust prototype (issue #19): hold a key, speak, release, and the
//! text is pasted where the cursor is. Transcription is whisper.cpp through
//! `whisper-rs`.
//!
//! This exists to measure binary size, startup time and transcription speed
//! against the Python app, not to ship. See README.md.
//!
//! Threads: the keyboard listener runs on the main thread (rdev needs that on
//! macOS) and only forwards key events, since Windows drops a low-level hook
//! that is slow to return. The recorder thread owns the microphone stream and
//! the push-to-talk state; the transcriber thread owns the model and pastes.

use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SizedSample};
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

const SAMPLE_RATE: u32 = 16_000;
/// Same as `HOLD_DELAY_SECONDS` in vibescribe/hotkeys.py: a shorter hold, or
/// another key pressed during the hold (a shortcut like Right Ctrl+C), is not
/// a dictation.
const HOLD_DELAY: Duration = Duration::from_millis(150);

const USAGE: &str = "\
VibeScribe Rust prototype

USAGE:
  vibescribe-rs run   --model <ggml.bin> [options]   push-to-talk: hold the hotkey, speak, release
  vibescribe-rs bench --model <ggml.bin> [options] <audio.wav>...
  vibescribe-rs bench --model <ggml.bin> --ready-only        load and warm up, then exit

OPTIONS:
  --model <path>      whisper.cpp model (GGML), e.g. ggml-base.bin
  --vad <path>        Silero VAD model for whisper.cpp, e.g. ggml-silero-v5.1.2.bin
  --prompt <text>     initial prompt (vocabulary)
  --language <code>   language code, or 'auto' (default: en)
  --threads <n>       CPU threads (default: 4)
  --beam <n>          beam size; 1 decodes greedily (default: 5, as in the app)
  --cpu               don't use the GPU, even if the build has a GPU backend
  --hotkey <key>      right-ctrl, right-alt, right-shift or right-cmd
                      (default: right-alt on macOS, right-ctrl elsewhere)
  --save-wav <path>   run: also save each recording as 16 kHz WAV (for bench)
  --runs <n>          bench: transcriptions to time (default: 3)
  --json              bench: print one line of JSON
";

#[derive(Clone)]
struct Options {
    model: Option<String>,
    vad: Option<String>,
    prompt: Option<String>,
    language: String,
    threads: i32,
    beam: i32,
    cpu: bool,
    hotkey: rdev::Key,
    save_wav: Option<String>,
    runs: usize,
    json: bool,
    ready_only: bool,
    files: Vec<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            model: None,
            vad: None,
            prompt: None,
            language: "en".into(),
            threads: 4,
            beam: 5,
            cpu: false,
            hotkey: if cfg!(target_os = "macos") {
                rdev::Key::AltGr
            } else {
                rdev::Key::ControlRight
            },
            save_wav: None,
            runs: 3,
            json: false,
            ready_only: false,
            files: Vec::new(),
        }
    }
}

fn parse_args(argv: &[String]) -> Result<Options> {
    let mut o = Options::default();
    let mut i = 0;
    let value = |i: &mut usize, name: &str| -> Result<String> {
        *i += 1;
        argv.get(*i)
            .cloned()
            .ok_or_else(|| anyhow!("{name} needs a value"))
    };
    while i < argv.len() {
        match argv[i].as_str() {
            "--model" => o.model = Some(value(&mut i, "--model")?),
            "--vad" => o.vad = Some(value(&mut i, "--vad")?),
            "--prompt" => o.prompt = Some(value(&mut i, "--prompt")?),
            "--language" => o.language = value(&mut i, "--language")?,
            "--threads" => o.threads = value(&mut i, "--threads")?.parse()?,
            "--beam" => o.beam = value(&mut i, "--beam")?.parse()?,
            "--cpu" => o.cpu = true,
            "--hotkey" => {
                o.hotkey = match value(&mut i, "--hotkey")?.as_str() {
                    "right-ctrl" => rdev::Key::ControlRight,
                    "right-alt" | "right-option" => rdev::Key::AltGr,
                    "right-shift" => rdev::Key::ShiftRight,
                    "right-cmd" | "right-win" => rdev::Key::MetaRight,
                    other => bail!("unknown hotkey {other:?}"),
                }
            }
            "--save-wav" => o.save_wav = Some(value(&mut i, "--save-wav")?),
            "--runs" => o.runs = value(&mut i, "--runs")?.parse()?,
            "--json" => o.json = true,
            "--ready-only" => o.ready_only = true,
            flag if flag.starts_with("--") => bail!("unknown option {flag}\n\n{USAGE}"),
            file => o.files.push(file.to_string()),
        }
        i += 1;
    }
    Ok(o)
}

fn main() {
    let started = Instant::now();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let result = match argv.first().map(String::as_str) {
        Some("run") => parse_args(&argv[1..]).and_then(|o| run(o, started)),
        Some("bench") => parse_args(&argv[1..]).and_then(|o| bench(o, started)),
        _ => {
            print!("{USAGE}");
            Ok(())
        }
    };
    if let Err(e) = result {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------- engine

struct Engine {
    state: WhisperState,
    options: Options,
}

impl Engine {
    fn load(options: &Options) -> Result<Self> {
        let model = options.model.as_deref().context("--model is required")?;
        // Route whisper.cpp's own logging away from the console.
        whisper_rs::install_logging_hooks();
        let mut params = WhisperContextParameters::default();
        params.use_gpu(!options.cpu);
        let ctx = WhisperContext::new_with_params(model, params)
            .with_context(|| format!("loading {model}"))?;
        let state = ctx.create_state().context("creating the model state")?;
        Ok(Self {
            state,
            options: options.clone(),
        })
    }

    /// The same settings as `FasterWhisperEngine._options` in the Python app.
    fn transcribe(&mut self, audio: &[f32], use_vad: bool) -> Result<String> {
        let mut p = FullParams::new(if self.options.beam > 1 {
            SamplingStrategy::BeamSearch {
                beam_size: self.options.beam,
                patience: -1.0,
            }
        } else {
            SamplingStrategy::Greedy { best_of: 1 }
        });
        p.set_n_threads(self.options.threads);
        p.set_language(Some(&self.options.language));
        p.set_no_context(true); // condition_on_previous_text=False
        p.set_print_special(false);
        p.set_print_progress(false);
        p.set_print_realtime(false);
        p.set_print_timestamps(false);
        if let Some(prompt) = &self.options.prompt {
            p.set_initial_prompt(prompt);
        }
        if let (true, Some(vad)) = (use_vad, &self.options.vad) {
            p.set_vad_model_path(Some(vad));
            p.enable_vad(true);
        }
        self.state.full(p, audio).context("transcribing")?;
        let mut text = String::new();
        for segment in self.state.as_iter() {
            text.push_str(&segment.to_str_lossy().context("reading a segment")?);
        }
        Ok(text.trim().to_string())
    }

    /// Like the Python app's warm-up, so the first dictation isn't slower.
    fn warm_up(&mut self) -> Result<()> {
        // 0.5 s of silence, as in FasterWhisperEngine._open and bench/compare.py.
        self.transcribe(&vec![0.0; SAMPLE_RATE as usize / 2], false)?;
        Ok(())
    }
}

// ---------------------------------------------------------------- audio

/// Downmixed samples to 16 kHz by averaging each output sample's window: a
/// crude low-pass, good enough for speech from a 44.1/48 kHz microphone.
fn to_16k(samples: &[f32], rate: u32) -> Vec<f32> {
    if rate == SAMPLE_RATE || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = f64::from(rate) / f64::from(SAMPLE_RATE);
    let n = (samples.len() as f64 / ratio) as usize;
    (0..n)
        .map(|i| {
            let start = (i as f64 * ratio) as usize;
            let end = (((i + 1) as f64 * ratio) as usize).clamp(start + 1, samples.len());
            let window = &samples[start..end];
            window.iter().sum::<f32>() / window.len() as f32
        })
        .collect()
}

fn read_wav(path: &str) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("opening {path}"))?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    };
    let channels = usize::from(spec.channels.max(1));
    let mono: Vec<f32> = samples
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
        .collect();
    Ok(to_16k(&mono, spec.sample_rate))
}

fn write_wav(path: &str, audio: &[f32]) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in audio {
        writer.write_sample((s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

struct Recording {
    _stream: cpal::Stream,
    buffer: Arc<Mutex<Vec<f32>>>,
    rate: u32,
    /// When the hotkey went down, not when the stream started: opening the
    /// microphone takes a moment, which counts toward the hold.
    pressed: Instant,
}

impl Recording {
    /// Stops the stream (by dropping it) and returns the audio at 16 kHz.
    fn finish(self) -> Vec<f32> {
        let rate = self.rate;
        let buffer = Arc::clone(&self.buffer);
        drop(self);
        let samples = std::mem::take(&mut *buffer.lock().unwrap());
        to_16k(&samples, rate)
    }
}

fn start_recording(pressed: Instant) -> Result<Recording> {
    let device = cpal::default_host()
        .default_input_device()
        .context("no microphone found")?;
    let config = device.default_input_config()?;
    let channels = usize::from(config.channels());
    let rate = config.sample_rate().0;
    let buffer = Arc::new(Mutex::new(Vec::new()));
    let stream_config: cpal::StreamConfig = config.clone().into();
    let b = Arc::clone(&buffer);
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => input_stream::<f32>(&device, &stream_config, channels, b),
        cpal::SampleFormat::I16 => input_stream::<i16>(&device, &stream_config, channels, b),
        cpal::SampleFormat::I32 => input_stream::<i32>(&device, &stream_config, channels, b),
        cpal::SampleFormat::U16 => input_stream::<u16>(&device, &stream_config, channels, b),
        other => bail!("unsupported sample format {other:?}"),
    }?;
    stream.play()?;
    Ok(Recording {
        _stream: stream,
        buffer,
        rate,
        pressed,
    })
}

fn input_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    buffer: Arc<Mutex<Vec<f32>>>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            let mut buf = buffer.lock().unwrap();
            for frame in data.chunks(channels) {
                let sum: f32 = frame.iter().map(|&s| s.to_sample::<f32>()).sum();
                buf.push(sum / channels as f32);
            }
        },
        |err| eprintln!("audio error: {err}"),
        None,
    )?;
    Ok(stream)
}

// ---------------------------------------------------------------- paste

/// Copies the text, sends Ctrl+V (Cmd+V on macOS), then puts back what was on
/// the clipboard, like the Python app.
fn paste(text: &str) -> Result<()> {
    use enigo::{Direction, Enigo, Key, Keyboard, Settings};

    let mut clipboard = arboard::Clipboard::new()?;
    let previous = clipboard.get_text().ok();
    clipboard.set_text(text.to_owned())?;
    std::thread::sleep(Duration::from_millis(50));

    let mut enigo = Enigo::new(&Settings::default())?;
    let (modifier, v) = if cfg!(target_os = "macos") {
        (Key::Meta, Key::Unicode('v'))
    } else if cfg!(windows) {
        (Key::Control, Key::Other(0x56)) // VK_V, whatever the keyboard layout
    } else {
        (Key::Control, Key::Unicode('v'))
    };
    enigo.key(modifier, Direction::Press)?;
    enigo.key(v, Direction::Click)?;
    enigo.key(modifier, Direction::Release)?;

    std::thread::sleep(Duration::from_millis(500));
    // Only if it still holds the transcription: something copied during the
    // wait stays.
    if let Some(previous) = previous {
        if clipboard.get_text().ok().as_deref() == Some(text) {
            clipboard.set_text(previous)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- commands

enum KeyEvent {
    Press(rdev::Key),
    Release(rdev::Key),
}

fn run(options: Options, started: Instant) -> Result<()> {
    let (audio_tx, audio_rx) = mpsc::channel::<Vec<f32>>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
    let opts = options.clone();
    std::thread::spawn(move || transcriber(opts, ready_tx, audio_rx));
    ready_rx.recv()??;
    println!(
        "Ready in {:.2} s. Hold {:?}, speak, release to paste. Ctrl+C in this window quits.",
        started.elapsed().as_secs_f64(),
        options.hotkey
    );

    let (key_tx, key_rx) = mpsc::channel::<KeyEvent>();
    let (hotkey, save_wav) = (options.hotkey, options.save_wav.clone());
    std::thread::spawn(move || recorder(hotkey, save_wav, key_rx, audio_tx));

    rdev::listen(move |event| {
        let message = match event.event_type {
            rdev::EventType::KeyPress(k) => KeyEvent::Press(k),
            rdev::EventType::KeyRelease(k) => KeyEvent::Release(k),
            _ => return,
        };
        let _ = key_tx.send(message);
    })
    .map_err(|e| {
        anyhow!(
            "the keyboard listener failed: {e:?} \
             (on macOS, allow this terminal under Accessibility and Input Monitoring)"
        )
    })
}

enum Hold {
    Idle,
    Recording(Recording),
    /// Another key was pressed during the hold: wait for the hotkey's release.
    Ignoring,
}

/// The push-to-talk state machine. Recording starts as soon as the hotkey goes
/// down (so no speech is lost) and is thrown away if it turns out to be a tap
/// or a shortcut.
fn recorder(
    hotkey: rdev::Key,
    save_wav: Option<String>,
    keys: mpsc::Receiver<KeyEvent>,
    audio: mpsc::Sender<Vec<f32>>,
) {
    let mut state = Hold::Idle;
    for event in keys {
        state = match (state, event) {
            (Hold::Idle, KeyEvent::Press(k)) if k == hotkey => match start_recording(Instant::now()) {
                Ok(recording) => Hold::Recording(recording),
                Err(e) => {
                    eprintln!("can't record: {e:#}");
                    Hold::Ignoring
                }
            },
            // Key repeat while holding.
            (s @ Hold::Recording(_), KeyEvent::Press(k)) if k == hotkey => s,
            (Hold::Recording(_), KeyEvent::Press(_)) => Hold::Ignoring,
            (Hold::Recording(recording), KeyEvent::Release(k)) if k == hotkey => {
                let held = recording.pressed.elapsed();
                let samples = recording.finish();
                if held >= HOLD_DELAY {
                    if let Some(path) = &save_wav {
                        match write_wav(path, &samples) {
                            Ok(()) => println!("saved {path}"),
                            Err(e) => eprintln!("can't save {path}: {e:#}"),
                        }
                    }
                    let _ = audio.send(samples);
                }
                Hold::Idle
            }
            (Hold::Ignoring, KeyEvent::Release(k)) if k == hotkey => Hold::Idle,
            (s, _) => s,
        };
    }
}

fn transcriber(options: Options, ready: mpsc::Sender<Result<()>>, audio: mpsc::Receiver<Vec<f32>>) {
    let mut engine = match Engine::load(&options).and_then(|mut e| e.warm_up().map(|()| e)) {
        Ok(engine) => {
            let _ = ready.send(Ok(()));
            engine
        }
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    for samples in audio {
        let seconds = samples.len() as f64 / f64::from(SAMPLE_RATE);
        let t = Instant::now();
        match engine.transcribe(&samples, true) {
            Ok(text) if text.is_empty() => println!("{seconds:.1} s recorded: no speech"),
            Ok(text) => {
                let took = t.elapsed().as_secs_f64();
                println!("{seconds:.1} s recorded, transcribed in {took:.2} s: {text}");
                if let Err(e) = paste(&text) {
                    eprintln!("can't paste: {e:#}");
                }
            }
            Err(e) => eprintln!("{e:#}"),
        }
    }
}

fn bench(options: Options, started: Instant) -> Result<()> {
    let t = Instant::now();
    let mut engine = Engine::load(&options)?;
    let load_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    engine.warm_up()?;
    let warmup_s = t.elapsed().as_secs_f64();
    let ready_s = started.elapsed().as_secs_f64();

    // Each file: its length in seconds, the time of each run, and the text.
    let mut results: Vec<(f64, Vec<f64>, String)> = Vec::new();
    if !options.ready_only {
        if options.files.is_empty() {
            bail!("bench needs a WAV file");
        }
        for wav in &options.files {
            let audio = read_wav(wav)?;
            let audio_s = audio.len() as f64 / f64::from(SAMPLE_RATE);
            let (mut runs, mut text) = (Vec::new(), String::new());
            for _ in 0..options.runs.max(1) {
                let t = Instant::now();
                text = engine.transcribe(&audio, true)?;
                runs.push(t.elapsed().as_secs_f64());
            }
            results.push((audio_s, runs, text));
        }
    }

    if options.json {
        let files: Vec<String> = results
            .iter()
            .map(|(audio_s, runs, text)| {
                let runs: Vec<String> = runs.iter().map(|r| format!("{r:.3}")).collect();
                format!(
                    "{{\"audio_s\": {audio_s:.3}, \"runs_s\": [{}], \"text\": {}}}",
                    runs.join(", "),
                    json_string(text)
                )
            })
            .collect();
        println!(
            "{{\"load_s\": {load_s:.3}, \"warmup_s\": {warmup_s:.3}, \"ready_s\": {ready_s:.3}, \
             \"files\": [{}]}}",
            files.join(", ")
        );
    } else {
        println!("load {load_s:.2} s, warm-up {warmup_s:.2} s, ready {ready_s:.2} s after start");
        for (wav, (audio_s, runs, text)) in options.files.iter().zip(&results) {
            for (i, r) in runs.iter().enumerate() {
                println!("{wav} run {}: {r:.2} s for {audio_s:.1} s of audio", i + 1);
            }
            if !text.is_empty() {
                println!("{text}");
            }
        }
    }
    Ok(())
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
