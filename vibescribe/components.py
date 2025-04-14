import tkinter as tk
from PIL import Image, ImageTk

class ToggleSwitch(tk.Frame):
    def __init__(self, parent, initial_state=False, command=None, label_text="", *args, **kwargs):
        super().__init__(parent, *args, **kwargs)
        self.is_on = initial_state
        
        # Load and resize images with transparency
        self.on_image = ImageTk.PhotoImage(Image.open('toggleon.png').convert("RGBA").resize((40, 40)))  # Resize to 40x40
        self.off_image = ImageTk.PhotoImage(Image.open('toggleoff.png').convert("RGBA").resize((40, 40)))  # Resize to 40x40
        
        self.command = command
        
        self.configure(bg='#1e1e1e')
        # Create a frame for the toggle and label
        toggle_frame = tk.Frame(self, bg='#1e1e1e', bd=0, highlightthickness=0)
        toggle_frame.pack(side="left", padx=(0, 10))  # Add padding to the right of the toggle frame
        
        self.button = tk.Button(toggle_frame, image=self.on_image if self.is_on else self.off_image, bd=0, bg='#1e1e1e', activebackground='#1e1e1e', command=self.toggle, width=40, height=40)  # Set button size
        self.button.pack(side="left")  # Pack the button to the left of the frame
        
        self.button.configure(bg='#1e1e1e')  # Set button background to match parent frame
        
        # Create and pack the label next to the toggle
        self.label = tk.Label(self, text=label_text, bg='#1e1e1e', fg='#ffffff', font=("Segoe UI", 9), padx=0, pady=0, bd=0, highlightthickness=0)  # Ensure label background matches
        self.label.pack(side="left")  # Pack the label to the left of the toggle frame

    def toggle(self):
        self.is_on = not self.is_on
        if self.is_on:
            self.button.config(image=self.on_image)
        else:
            self.button.config(image=self.off_image)
        if self.command:
            self.command(self.is_on) 