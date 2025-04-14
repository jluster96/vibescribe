import tkinter as tk
from tkinter import ttk, messagebox
import sounddevice as sd
import scipy.io.wavfile as wav
import numpy as np
import whisper
import threading
import queue
import time
import os
import keyboard
import pystray
from PIL import ImageFont


from vibescribe.components import ToggleSwitch
from vibescribe.utils import load_settings, save_settings, create_gradient_text, create_tray_icon, create_center_icon

class VibeScribeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("VibeScribe")
        self.root.geometry("800x600")  # Increased window size for better layout
        
        # Variables
        self.is_recording = False
        self.is_playing = False
        self.audio_queue = queue.Queue()
        self.recording_thread = None
        self.sample_rate = 44100  # Increased for better quality
        self.channels = 1
        self.whisper_model = None
        self.current_audio_file = None
        self.hotkey = 'ctrl+shift+r'  # Default hotkey
        self.auto_paste = False  # New variable for auto-paste setting
        self.recording_started_with_hotkey = False  # Track if recording was started with hotkey
        self.recording_hotkey = False  # Add this new variable
        self.selected_model = 'base'  # Added for model selection
        self.selected_device_id = None  # Store the selected device ID
        self.toggle_on_image = tk.PhotoImage(file='toggleon.png')
        self.toggle_off_image = tk.PhotoImage(file='toggleoff.png')
        
        # Center icon
        self.center_icon = None
        
        # Load settings
        self.load_settings()
        
        # Initialize tkinter variables
        self.auto_paste_var = tk.BooleanVar(value=self.auto_paste)
        self.hotkey_var = tk.StringVar(value=self.hotkey)
        self.device_var = tk.StringVar()
        self.model_var = tk.StringVar(value=self.selected_model)
        
        # Get list of audio devices
        self.input_devices = sd.query_devices()
        self.default_input_device = sd.query_devices(kind='input')

        # Initialize device_var with a valid device
        self.initialize_device_var()
        
        # Create GUI elements
        self.create_widgets()
        
        # Load Whisper model
        self.load_model_thread = threading.Thread(target=self.load_whisper_model)
        self.load_model_thread.daemon = True  # Make thread daemon so it exits when main thread exits
        self.load_model_thread.start()
        
        # Create system tray icon
        self.create_tray_icon()
        
        # Setup hotkey handler
        self.setup_hotkey()
        
        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Create center icon (initially hidden)
        self.center_icon = create_center_icon(self.root, self.show_window, self.quit_app)
        
        # Add event to detect window minimization
        self.root.bind("<Unmap>", self.on_window_minimize)
        
        # Track whether the window is minimized
        self.is_minimized = False

    def create_widgets(self):
        # Main container with padding
        main_container = ttk.Frame(self.root, padding="30")
        main_container.pack(fill="both", expand=True)
        
        # Header container
        header_container = ttk.Frame(main_container)
        header_container.pack(fill="x", pady=(0, 30))
        
        # Center the title and subtitle
        self.title_frame = ttk.Frame(header_container)
        self.title_frame.pack(fill="x")

        # Create gradient title using PIL
        title_text = "VibeScribe"
        title_width = 400
        title_height = 60
        blue_color = (74, 158, 255)  # #4a9eff
        pink_color = (255, 105, 180)  # #ff69b4

        # Try to use Segoe UI or fall back to a default font
        try:
            # Try to ensure the font is available
            test_font = ImageFont.truetype("segoeui.ttf", 28)
            title_font = ("segoeui.ttf", 28)
        except Exception:
            # Fallback to default font
            title_font = (ImageFont.load_default().path, 28)

        # Create the gradient title image
        self.title_img = create_gradient_text(
            title_text, title_font, title_width, title_height, 
            blue_color, pink_color
        )

        # Create a label to display the gradient title image
        self.title_label = ttk.Label(self.title_frame, image=self.title_img)
        self.title_label.pack(anchor="center", padx=0, pady=(0, 0))

        # Subtitle
        self.subtitle_var = tk.StringVar(value="Voice Recording & Transcription")
        self.subtitle_label = ttk.Label(
            self.title_frame,
            textvariable=self.subtitle_var,
            font=("Segoe UI", 10),
            foreground="#808080"
        )
        self.subtitle_label.pack(anchor="center", padx=0, pady=(0, 5))

        # Center the entire title frame
        self.title_frame.pack_configure(anchor="center")
        
        # Main content area
        content_area = ttk.Frame(main_container)
        content_area.pack(fill="both", expand=True)

        # Recording controls with modern layout
        controls_frame = ttk.Frame(content_area)
        controls_frame.pack(fill="x", pady=(0, 20))
        
        # Status and timer area
        status_frame = ttk.Frame(controls_frame)
        status_frame.pack(fill="x", pady=(0, 15))
        self.status_label = ttk.Label(status_frame, text="Ready to Record",
                                    font=("Segoe UI", 12))
        # Center the status label instead of left-aligning it
        status_frame.pack_propagate(False)  # Prevent the frame from shrinking to fit label
        status_frame.configure(height=30)   # Set a fixed height for the frame
        self.status_label.pack(side="top", fill="x", expand=True)
        self.status_label.configure(anchor="center")  # Center the text within the label

        # Recording controls in a modern layout
        controls_container = ttk.Frame(controls_frame)
        controls_container.pack(fill="x")

        # Create a centered frame for the three main buttons
        buttons_frame = ttk.Frame(controls_container)
        buttons_frame.pack(side="top", pady=5, anchor="center")

        self.record_button = ttk.Button(buttons_frame, text="Record", 
                                      command=self.toggle_recording,
                                      style="Accent.TButton",
                                      width=15)
        self.record_button.pack(side="left")

        self.play_button = ttk.Button(buttons_frame, text="Play", 
                                    command=self.play_audio,
                                    state="disabled",
                                    width=15)
        self.play_button.pack(side="left", padx=10)

        self.transcribe_button = ttk.Button(buttons_frame, text="Transcribe", 
                                          command=self.transcribe_current,
                                          state="disabled",
                                          width=15)
        self.transcribe_button.pack(side="left")

        # Add settings button right next to the transcribe button
        settings_button = ttk.Button(buttons_frame, text="⚙", width=3,
                                   command=self.show_settings,
                                   style="Settings.TButton")
        settings_button.pack(side="left", padx=(10, 0))

        # Transcription output with modern styling
        output_frame = ttk.LabelFrame(content_area, text="Transcription", padding="20")
        output_frame.pack(fill="both", expand=True)

        # Create a frame for the text widget and scrollbar
        text_container = ttk.Frame(output_frame)
        text_container.pack(fill="both", expand=True)
        text_container.grid_columnconfigure(0, weight=1)
        text_container.grid_rowconfigure(0, weight=1)

        self.transcription_text = tk.Text(text_container, wrap="word",
                                        font=("Segoe UI", 11),
                                        relief="flat",
                                        padx=10, pady=10)
        self.transcription_text.grid(row=0, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(text_container, orient="vertical", 
                                command=self.transcription_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.transcription_text.configure(yscrollcommand=scrollbar.set)

    def create_tray_icon(self):
        menu = (
            pystray.MenuItem("Show", self.show_window),
            pystray.MenuItem("Exit", self.quit_app)
        )
        
        # Use the utility function to create the tray icon
        self.tray_icon = create_tray_icon("VibeScribe", menu)
        self.tray_thread = threading.Thread(target=self.tray_icon.run)
        self.tray_thread.daemon = True
        self.tray_thread.start()

    def load_settings(self):
        settings = load_settings()
        self.hotkey = settings.get('hotkey', self.hotkey)
        self.auto_paste = settings.get('auto_paste', False)
        self.selected_model = settings.get('model', 'base')
        self.selected_device_id = settings.get('device_id', None)

    def save_settings(self):
        # Get the current device ID if available
        current_device_id = self.get_selected_device_id()
        if current_device_id is not None:
            self.selected_device_id = current_device_id
        
        settings = {
            'hotkey': self.hotkey,
            'auto_paste': self.auto_paste,
            'model': self.selected_model,  # Save the selected model
            'device_id': self.selected_device_id  # Save the selected device ID
        }
        save_settings(settings)

    def update_hotkey(self):
        new_hotkey = self.hotkey_var.get().lower()  # Convert to lowercase for consistency
        try:
            # Validate hotkey format
            keys = new_hotkey.split('+')
            if len(keys) < 1:
                raise ValueError("Invalid hotkey format")
                
            # If successful, update the hotkey
            self.hotkey = new_hotkey
            self.setup_hotkey()
            self.save_settings()
            messagebox.showinfo("Success", f"Hotkey updated to {new_hotkey}")
        except Exception as e:
            messagebox.showerror("Error", f"Invalid hotkey combination: {str(e)}")
            self.hotkey_var.set(self.hotkey)

    def setup_hotkey(self):
        try:
            # Remove any existing hotkeys first
            try:
                keyboard.unhook_all()  # Clean up all previous hooks for this hotkey
            except:
                pass
            
            # Parse the hotkey combination
            keys = self.hotkey.split('+')
            # The last key is the main key, others are modifiers
            main_key = keys[-1]
            self.modifiers = keys[:-1]  # Store modifiers for checking
            
            # Register handlers without suppressing by default
            keyboard.on_press_key(main_key, self.on_hotkey_press, suppress=False)
            keyboard.on_release_key(main_key, self.on_hotkey_release, suppress=False)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to register hotkey: {str(e)}")

    def on_hotkey_press(self, event):
        # Check if all modifier keys in the hotkey are pressed
        all_modifiers_pressed = all(keyboard.is_pressed(mod) for mod in self.modifiers)
        
        if all_modifiers_pressed and not self.is_recording:
            self.recording_started_with_hotkey = True
            self.start_recording()
            return True
        return False

    def on_hotkey_release(self, event):
        if self.is_recording and self.recording_started_with_hotkey:
            self.recording_started_with_hotkey = False
            self.stop_recording()
            self.transcribe_current()
            return True
        return False

    def show_window(self):
        # Hide the center icon if it exists
        if self.center_icon:
            self.center_icon.withdraw()
            
        self.root.deiconify()
        self.root.lift()

    def hide_window(self):
        self.root.withdraw()
        
        # Show the center icon if it exists
        if self.center_icon:
            self.center_icon.deiconify()

    def quit_app(self):
        try:
            # Stop any ongoing recording
            if self.is_recording:
                self.stop_recording()
            
            # Remove the tray icon immediately
            if hasattr(self, 'tray_icon'):
                self.tray_icon.visible = False
                self.tray_icon.stop()
                
            # Destroy the center icon if it exists
            if self.center_icon:
                self.center_icon.destroy()
            
            # Clean up audio resources
            sd.stop()
            
            # Unhook keyboard listeners
            keyboard.unhook_all()
            
            # Clear Whisper model
            self.whisper_model = None
            
            # Force garbage collection
            import gc
            gc.collect()
            
            # Destroy root window
            self.root.destroy()
            
            # Exit immediately
            os._exit(0)
            
        except Exception as e:
            print(f"Error during cleanup: {e}")
            os._exit(1)

    def on_closing(self):
        self.quit_app()

    def safe_update_status(self, text):
        """Thread-safe method to update status label"""
        try:
            self.root.after(0, lambda: self.status_label.config(text=text))
        except:
            pass  # Ignore if window is destroyed or not ready

    def safe_show_error(self, title, message):
        """Thread-safe method to show error dialog"""
        try:
            self.root.after(0, lambda: messagebox.showerror(title, message))
        except:
            pass  # Ignore if window is destroyed or not ready

    def load_whisper_model(self):
        try:
            self.safe_update_status("Loading model...")
            self.whisper_model = whisper.load_model(self.model_var.get())
            self.safe_update_status("Model loaded")
        except Exception as e:
            self.safe_show_error("Error", f"Failed to load Whisper model: {str(e)}")
            self.safe_update_status("Model loading failed")

    def get_selected_device_id(self):
        try:
            device_str = self.device_var.get()
            if device_str:
                return int(device_str.split(':')[0])
            
            # If no device is selected, try to use the saved device ID
            if self.selected_device_id is not None:
                return self.selected_device_id
            
            # If no saved device, use the default input device
            if hasattr(self, 'default_input_device') and self.default_input_device:
                return self.default_input_device['index']
            
            # As a last resort, just use the first available input device
            for i, device in enumerate(self.input_devices):
                if device['max_input_channels'] > 0:
                    return i
                
            # If we still don't have a device, raise an error
            raise ValueError("No valid input device found")
        except Exception as e:
            messagebox.showerror("Error", f"Error selecting audio input device: {str(e)}")
            return None

    def audio_callback(self, indata, frames, time, status):
        if status:
            print(status)
        self.audio_queue.put(indata.copy())

    def toggle_recording(self):
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self):
        if not self.is_recording:  # Add check to prevent multiple recordings
            self.is_recording = True
            self.root.after(0, lambda: self.record_button.configure(text="Stop Recording", style="Recording.TButton"))
            self.safe_update_status("Recording...")
            self.audio_queue = queue.Queue()
            
            # If center icon exists, change its color to pink
            if self.center_icon:
                try:
                    self.center_icon.update_mic_color('#ff69b4')  # Pink color
                except Exception as e:
                    print(f"Error updating icon color: {e}")
            
            self.recording_thread = threading.Thread(target=self.record_audio)
            self.recording_thread.daemon = True
            self.recording_thread.start()

    def record_audio(self):
        try:
            device_id = self.get_selected_device_id()
            if device_id is None:
                self.safe_show_error("Error", "No input device selected. Please check your audio settings.")
                self.is_recording = False
                self.root.after(0, lambda: self.record_button.configure(text="Record", style="Accent.TButton"))
                self.safe_update_status("Ready")
                return

            # Verify the device exists and has input channels
            try:
                device_info = sd.query_devices(device_id, 'input')
                if device_info['max_input_channels'] < self.channels:
                    self.safe_show_error("Error", "Selected device doesn't support mono input")
                    self.is_recording = False
                    self.root.after(0, lambda: self.record_button.configure(text="Record", style="Accent.TButton"))
                    self.safe_update_status("Ready")
                    return
            except Exception as e:
                self.safe_show_error("Error", f"Invalid audio device: {str(e)}")
                self.is_recording = False
                self.root.after(0, lambda: self.record_button.configure(text="Record", style="Accent.TButton"))
                self.safe_update_status("Ready")
                return

            # Configure the input stream with high-quality settings
            with sd.InputStream(
                device=device_id,
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype=np.float32,  # Back to float32 for better quality
                callback=self.audio_callback,
                blocksize=2048,  # Increased block size
                latency='low'  # Back to low latency
            ):
                while self.is_recording:
                    time.sleep(0.1)
        except Exception as e:
            self.safe_show_error("Error", f"Recording failed: {str(e)}")
            self.stop_recording()

    def stop_recording(self):
        if self.is_recording:  # Add check to prevent multiple stops
            self.is_recording = False
            self.recording_started_with_hotkey = False  # Reset the flag
            self.root.after(0, lambda: self.record_button.configure(text="Record", style="Accent.TButton"))
            self.safe_update_status("Processing...")
            
            # If center icon exists, change its color back to blue
            if self.center_icon:
                try:
                    self.center_icon.update_mic_color('#4a9eff')  # Blue color
                except Exception as e:
                    print(f"Error updating icon color: {e}")

            # Convert queue to numpy array
            audio_data = []
            while not self.audio_queue.empty():
                audio_data.append(self.audio_queue.get())
            
            if audio_data:
                audio_data = np.concatenate(audio_data, axis=0)
                
                # Convert to float32 and normalize
                audio_data = audio_data.astype(np.float32)
                if audio_data.max() > 1.0:
                    audio_data = audio_data / 32768.0  # Normalize 16-bit integer to float
                
                # Apply simple noise reduction by removing low amplitude noise
                noise_threshold = 0.005  # Reduced threshold
                audio_data[np.abs(audio_data) < noise_threshold] = 0

                # Save audio to file
                if self.current_audio_file:
                    try:
                        os.remove(self.current_audio_file)
                    except:
                        pass
                
                self.current_audio_file = "current_recording.wav"
                wav.write(self.current_audio_file, self.sample_rate, (audio_data * 32768).astype(np.int16))
                
                # Enable playback and transcribe buttons
                self.root.after(0, lambda: self.play_button.config(state="normal"))
                self.root.after(0, lambda: self.transcribe_button.config(state="normal"))
            
            self.safe_update_status("Ready")

    def play_audio(self):
        if not self.current_audio_file or not os.path.exists(self.current_audio_file):
            messagebox.showerror("Error", "No recording available to play")
            return
        
        if self.is_playing:
            sd.stop()
            self.is_playing = False
            self.play_button.config(text="Play Recording")
            return

        try:
            self.status_label.config(text="Playing...")
            self.play_button.config(text="Stop Playback")
            self.is_playing = True
            
            # Read the audio file
            sample_rate, audio_data = wav.read(self.current_audio_file)
            
            # Convert to float32 for playback
            audio_data = audio_data.astype(np.float32) / 32768.0
            
            # Play the audio
            sd.play(audio_data, sample_rate)
            sd.wait()  # Wait until the audio is done playing
            
            self.is_playing = False
            self.play_button.config(text="Play Recording")
            self.status_label.config(text="Ready")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to play audio: {str(e)}")
            self.is_playing = False
            self.play_button.config(text="Play Recording")
            self.status_label.config(text="Ready")

    def toggle_auto_paste(self, is_on):
        self.auto_paste = is_on
        self.save_settings()

    def transcribe_current(self):
        if not self.current_audio_file or not os.path.exists(self.current_audio_file):
            messagebox.showerror("Error", "No recording available to transcribe")
            return
        
        self.transcribe_audio(self.current_audio_file)

    def transcribe_audio(self, audio_file):
        try:
            if self.whisper_model is None:
                self.safe_show_error("Error", "Whisper model not loaded")
                return

            self.safe_update_status("Transcribing...")
            result = self.whisper_model.transcribe(
                audio_file,
                language="en",
                initial_prompt="This is a voice recording transcription.",
                condition_on_previous_text=False,
                fp16=False
            )
            
            transcribed_text = result["text"].strip()
            
            # Update the transcription text box
            self.root.after(0, lambda: self.transcription_text.insert("end", transcribed_text + "\n\n"))
            self.root.after(0, lambda: self.transcription_text.see("end"))
            
            # Always copy to clipboard, but only auto-paste if enabled
            self.root.clipboard_clear()
            self.root.clipboard_append(transcribed_text)
            
            # Only auto-paste if the setting is enabled
            if self.auto_paste and self.auto_paste_var.get():
                keyboard.send('ctrl+v')
            
            self.safe_update_status("Ready")
        except Exception as e:
            self.safe_show_error("Error", f"Transcription failed: {str(e)}")
            self.safe_update_status("Ready")

    def start_hotkey_recording(self):
        """Start recording a new hotkey combination"""
        if self.recording_hotkey:
            return
        
        self.recording_hotkey = True
        self.set_hotkey_button.configure(text="Press keys...")
        self.hotkey_var.set("...")
        
        # Unhook existing hotkeys temporarily
        try:
            keyboard.unhook_all()
        except:
            pass
        
        # Start a thread to listen for the new hotkey
        threading.Thread(target=self.record_hotkey, daemon=True).start()

    def record_hotkey(self):
        """Record the actual hotkey combination"""
        try:
            # Wait for key presses
            pressed_keys = set()
            while self.recording_hotkey:
                events = keyboard.read_event()
                if events.event_type == keyboard.KEY_DOWN:
                    key_name = events.name.lower()
                    # Skip if the key is already pressed (avoid duplicates)
                    if key_name in pressed_keys:
                        continue
                    # Add the key to our set
                    pressed_keys.add(key_name)
                    # Update the display
                    if pressed_keys:
                        new_hotkey = '+'.join(sorted(pressed_keys))
                        self.root.after(0, lambda: self.hotkey_var.set(new_hotkey))
                elif events.event_type == keyboard.KEY_UP:
                    # If any key is released, finalize the hotkey
                    if pressed_keys:
                        final_hotkey = '+'.join(sorted(pressed_keys))
                        self.root.after(0, self.finalize_hotkey, final_hotkey)
                        break
        except Exception as e:
            self.safe_show_error("Error", f"Failed to record hotkey: {str(e)}")
        finally:
            self.recording_hotkey = False
            self.root.after(0, lambda: self.set_hotkey_button.configure(text="Record Hotkey"))

    def finalize_hotkey(self, new_hotkey):
        """Finalize and apply the new hotkey"""
        try:
            if new_hotkey and new_hotkey != self.hotkey:
                self.hotkey = new_hotkey
                self.setup_hotkey()
                self.save_settings()
                messagebox.showinfo("Success", f"Hotkey updated to {new_hotkey}")
        except Exception as e:
            messagebox.showerror("Error", f"Invalid hotkey combination: {str(e)}")
            self.hotkey_var.set(self.hotkey)
        finally:
            self.recording_hotkey = False
            self.set_hotkey_button.configure(text="Record Hotkey")

    def on_model_change(self):
        """Handle model selection change - only updates the selected model"""
        self.selected_model = self.model_var.get()
        self.save_settings()

    def apply_model_changes(self):
        """Apply the selected model changes and load the new model"""
        self.load_whisper_model()
        messagebox.showinfo("Success", "Model changes applied successfully")

    def create_settings_popup(self):
        # Create a new top-level window
        self.settings_window = tk.Toplevel(self.root)
        self.settings_window.title("Settings")
        self.settings_window.iconbitmap("vibescribe_icon.ico")
        self.settings_window.geometry("400x500")
        self.settings_window.configure(bg='#1e1e1e')
        self.settings_window.transient(self.root)  # Make it float on top of main window
        
        # Remove borders
        self.settings_window.overrideredirect(False)  # Keep the title bar but customize appearance
        
        # Center the window relative to main window
        x = self.root.winfo_x() + (self.root.winfo_width() // 2) - (400 // 2)
        y = self.root.winfo_y() + (self.root.winfo_height() // 2) - (500 // 2)
        self.settings_window.geometry(f"+{x}+{y}")
        
        # Container with padding
        settings_container = ttk.Frame(self.settings_window, padding="20", style="NoBorder.TFrame")
        settings_container.pack(fill="both", expand=True)
        
        # Auto-paste toggle
        autopaste_toggle = ToggleSwitch(settings_container, 
                                        initial_state=self.auto_paste,
                                        command=self.toggle_auto_paste,
                                        label_text="Enable Auto-Paste")
        autopaste_toggle.pack(anchor="w", pady=(0, 20))
        
        # Hotkey section
        ttk.Label(settings_container, text="Shortcut Key").pack(anchor="w")
        hotkey_container = ttk.Frame(settings_container)
        hotkey_container.pack(fill="x", pady=(5, 20))
        
        self.hotkey_entry = ttk.Entry(hotkey_container, textvariable=self.hotkey_var, 
                                    width=15, state="readonly")
        self.hotkey_entry.pack(side="left", fill="x", expand=True, padx=(0, 5))
        
        self.set_hotkey_button = ttk.Button(hotkey_container, text="Change", 
                                          command=self.start_hotkey_recording,
                                          width=10)
        self.set_hotkey_button.pack(side="right")

        # Device selection
        ttk.Label(settings_container, text="Audio Input Device").pack(anchor="w", pady=(0, 5))
        device_menu = ttk.Combobox(settings_container, textvariable=self.device_var, state="readonly")
        device_menu['values'] = [f"{i}: {device['name']}" for i, device in enumerate(self.input_devices) 
                               if device['max_input_channels'] > 0]
        device_menu.pack(fill="x", pady=(0, 20))
        
        # Set default or previously saved device
        device_found = False
        if self.selected_device_id is not None:
            for device_str in device_menu['values']:
                if device_str.startswith(f"{self.selected_device_id}:"):
                    device_menu.set(device_str)
                    device_found = True
                    break

        # If no saved device or saved device not found, use system default
        if not device_found:
            for device_str in device_menu['values']:
                if str(self.default_input_device['name']) in device_str:
                    device_menu.set(device_str)
                    break

        # Add callback to save settings when device is changed
        device_menu.bind("<<ComboboxSelected>>", lambda e: self.save_settings())

        # Model selection
        ttk.Label(settings_container, text="Whisper Model").pack(anchor="w", pady=(0, 5))
        models = [
            ("tiny", "39M parameters,  ~1GB VRAM, fastest"),
            ("base", "74M parameters,  ~1GB VRAM, fast"),
            ("small", "244M parameters, ~2GB VRAM, balanced"),
            ("medium", "769M parameters, ~5GB VRAM, accurate"),
            ("large", "1550M parameters, ~10GB VRAM, most accurate")
        ]
        
        # Create a frame to hold the dropdown and info label
        model_frame = ttk.Frame(settings_container)
        model_frame.pack(fill="x", pady=(0, 20))
        
        # Create dropdown menu for model selection
        model_menu = ttk.Combobox(model_frame, textvariable=self.model_var, state="readonly", width=10)
        model_menu['values'] = [model[0] for model in models]
        model_menu.pack(side="left")
        model_menu.bind("<<ComboboxSelected>>", lambda e: self.on_model_change())
        
        # Add apply button for model changes
        model_apply_button = ttk.Button(model_frame, text="Apply", 
                                      command=self.apply_model_changes,
                                      width=8)
        model_apply_button.pack(side="left", padx=(5, 0))
        
        # Apply styling to remove borders
        model_menu.configure(background='#2d2d2d', foreground='#ffffff')
        
        # Set current model in dropdown
        model_menu.set(self.selected_model)
        
        # Create label to display model info
        self.model_info_label = ttk.Label(model_frame, background='#1e1e1e', foreground='#ffffff', font=("Segoe UI", 9), padding=(10, 0))
        self.model_info_label.pack(side="left", padx=(10, 0))
        
        # Ensure no frame borders
        model_frame.configure(style="NoBorder.TFrame")
        
        # Update info label with current model info
        for model, info in models:
            if model == self.selected_model:
                self.model_info_label.configure(text=info)
                break
        
        # Update model info when dropdown selection changes
        def update_model_info(event=None):
            selected = self.model_var.get()
            for model, info in models:
                if model == selected:
                    self.model_info_label.configure(text=info)
                    break
        
        model_menu.bind("<<ComboboxSelected>>", lambda e: (update_model_info(e), self.on_model_change()))

        # Close button
        ttk.Button(settings_container, text="Close", 
                   command=self.settings_window.destroy).pack(side="bottom", pady=(20, 0))

        # Make window modal
        self.settings_window.grab_set()
        self.settings_window.focus_set()

    def show_settings(self):
        if hasattr(self, 'settings_window') and self.settings_window.winfo_exists():
            self.settings_window.focus_set()
        else:
            self.create_settings_popup()

    def initialize_device_var(self):
        # First try to use the saved device ID
        if self.selected_device_id is not None:
            # Find the device in the list
            for i, device in enumerate(self.input_devices):
                if i == self.selected_device_id and device['max_input_channels'] > 0:
                    self.device_var.set(f"{i}: {device['name']}")
                    return
        
        # If saved device not found or none saved, use the default device
        if self.default_input_device and 'index' in self.default_input_device:
            default_index = self.default_input_device['index']
            self.device_var.set(f"{default_index}: {self.default_input_device['name']}")
            return
        
        # As a last resort, use the first available input device
        for i, device in enumerate(self.input_devices):
            if device['max_input_channels'] > 0:
                self.device_var.set(f"{i}: {device['name']}")
                return 

    def on_window_minimize(self, event):
        # This event fires when the window is minimized or withdrawn
        # We need to check if it's actually a minimize operation
        
        # Check if this is our main window 
        if not hasattr(event, 'widget') or event.widget != self.root:
            return
        
        # Wait a moment and check if the window is in iconic state (minimized)
        # We use after to give the window manager time to set the window state
        self.root.after(100, self._check_window_state)
    
    def _check_window_state(self):
        # Only show the center icon if the window is actually minimized, not just hidden
        if self.root.state() == 'iconic':
            # The window is minimized, show our icon 
            # But DON'T withdraw it to keep it in the system tray
            if self.center_icon:
                # Simple deiconify without animations
                self.center_icon.deiconify()