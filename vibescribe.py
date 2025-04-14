import tkinter as tk
import sys
import os

# Add the current directory to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from vibescribe.app import VibeScribeApp
from vibescribe.styles import apply_styles

if __name__ == "__main__":
    try:
        # Initialize the tk root window
        root = tk.Tk()
        root.iconbitmap("vibescribe_icon.ico")
        # Apply the styles
        apply_styles(root)
        
        # Create the app instance
        app = VibeScribeApp(root)
        
        # Start the main loop
        root.mainloop()
    except Exception as e:
        print(f"Error: {e}")
    finally:
        # Force kill the process
        os._exit(0) 