from PIL import Image, ImageDraw, ImageFont, ImageTk
import pystray
import os
import json
import tkinter as tk

def load_settings():
    """Load application settings from file."""
    settings = {
        'hotkey': 'ctrl+shift+r',
        'auto_paste': False,
        'model': 'base',
        'device_id': None
    }
    
    try:
        if os.path.exists('settings.json'):
            with open('settings.json', 'r') as f:
                loaded_settings = json.load(f)
                settings.update(loaded_settings)
    except:
        pass
        
    return settings

def save_settings(settings):
    """Save application settings to file."""
    try:
        with open('settings.json', 'w') as f:
            json.dump(settings, f)
    except Exception as e:
        print(f"Error saving settings: {e}")

def create_gradient_text(text, font, width, height, color1, color2):
    """Create an image with gradient text from color1 to color2"""
    # Create a new image with transparent background
    img = Image.new('RGBA', (width, height), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    
    # Get the size of the text
    try:
        # Try newer PIL version method first
        font_obj = ImageFont.truetype(font[0], font[1])
        text_bbox = draw.textbbox((0, 0), text, font=font_obj)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
    except AttributeError:
        # Fall back to older method
        font_obj = ImageFont.truetype(font[0], font[1])
        text_width, text_height = draw.textsize(text, font=font_obj)
    
    # Calculate the position to center the text
    position = ((width - text_width) // 2, (height - text_height) // 2)
    
    # Draw each character with its own gradient color
    x_offset = 0
    for i, char in enumerate(text):
        # Calculate the ratio of progress through the text
        ratio = i / (len(text) - 1) if len(text) > 1 else 0.5
        
        # Interpolate between color1 and color2
        r = int(color1[0] * (1 - ratio) + color2[0] * ratio)
        g = int(color1[1] * (1 - ratio) + color2[1] * ratio)
        b = int(color1[2] * (1 - ratio) + color2[2] * ratio)
        
        # Get the size of this character
        try:
            char_bbox = draw.textbbox((0, 0), char, font=font_obj)
            char_width = char_bbox[2] - char_bbox[0]
        except AttributeError:
            char_width, _ = draw.textsize(char, font=font_obj)
        
        # Draw the character
        draw.text(
            (position[0] + x_offset, position[1]), 
            char, 
            font=font_obj, 
            fill=(r, g, b, 255)
        )
        
        # Increment the x offset for the next character
        x_offset += char_width
    
    # Convert to PhotoImage
    photo_img = ImageTk.PhotoImage(img)
    return photo_img

def create_tray_icon(title, menu_items, icon_callback=None):
    """Create a system tray icon with the specified menu items."""
    # Create a modern, circular icon with a microphone symbol
    icon_size = 64
    icon_image = Image.new('RGBA', (icon_size, icon_size), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(icon_image)
    
    # Draw dark circular background
    padding = 2
    draw.ellipse([padding, padding, icon_size-padding, icon_size-padding], 
                fill='#2b2b2b')
    
    # Draw microphone symbol
    mic_color = '#4a9eff'  # Modern blue color
    # Main mic body
    mic_width = 20
    mic_height = 28
    x1 = (icon_size - mic_width) // 2
    y1 = 12
    draw.rounded_rectangle([x1, y1, x1 + mic_width, y1 + mic_height], 
                         radius=5, fill=mic_color)
    
    # Mic stand
    stand_width = 4
    stand_height = 12
    x2 = (icon_size - stand_width) // 2
    y2 = y1 + mic_height
    draw.rectangle([x2, y2, x2 + stand_width, y2 + stand_height], 
                  fill=mic_color)
    
    # Mic base
    base_width = 24
    base_height = 4
    x3 = (icon_size - base_width) // 2
    y3 = y2 + stand_height - base_height // 2
    draw.rectangle([x3, y3, x3 + base_width, y3 + base_height], 
                  fill=mic_color)
    
    # Create and return the icon
    icon = pystray.Icon(title, icon_image, title, menu_items)
    
    # If a callback is provided, let it know when the icon is ready
    if icon_callback:
        icon_callback(icon)
        
    return icon 

def create_center_icon(root, on_click_callback=None, on_exit_callback=None):
    """
    Create a small floating icon that appears at the bottom center of the screen when the app is minimized.
    The icon can be clicked to restore the main application window.
    
    Parameters:
    - root: The main application's root window (to get screen dimensions)
    - on_click_callback: Function to call when the icon is clicked
    - on_exit_callback: Function to call when exit is selected from the context menu
    
    Returns:
    - The toplevel window containing the icon
    """
    # Create a toplevel window without decorations
    icon_window = tk.Toplevel(root)
    icon_window.overrideredirect(True)  # Remove window decorations
    icon_window.attributes('-topmost', True)  # Keep on top of other windows
    icon_window.attributes('-alpha', 0.9)  # Slightly transparent
    
    # Size and style
    icon_size = 64  # Increased size for better visibility
    icon_window.geometry(f"{icon_size}x{icon_size}")
    
    # Get screen dimensions up front so they're available to all functions
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    
    # Create default blue microphone icon
    def create_mic_icon(color='#4a9eff'):  # Default blue color
        icon_image = Image.new('RGBA', (icon_size, icon_size), color=(0, 0, 0, 0))
        draw = ImageDraw.Draw(icon_image)
        
        # Draw dark circular background
        padding = 2
        draw.ellipse([padding, padding, icon_size-padding, icon_size-padding], 
                    fill='#2b2b2b')
        
        # Draw microphone symbol
        mic_color = color  # Use the provided color
        # Main mic body
        mic_width = int(icon_size * 0.3)
        mic_height = int(icon_size * 0.4)
        x1 = (icon_size - mic_width) // 2
        y1 = int(icon_size * 0.2)
        draw.rounded_rectangle([x1, y1, x1 + mic_width, y1 + mic_height], 
                             radius=3, fill=mic_color)
        
        # Mic stand
        stand_width = int(icon_size * 0.06)
        stand_height = int(icon_size * 0.18)
        x2 = (icon_size - stand_width) // 2
        y2 = y1 + mic_height
        draw.rectangle([x2, y2, x2 + stand_width, y2 + stand_height], 
                      fill=mic_color)
        
        # Mic base
        base_width = int(icon_size * 0.38)
        base_height = int(icon_size * 0.06)
        x3 = (icon_size - base_width) // 2
        y3 = y2 + stand_height - base_height // 2
        draw.rectangle([x3, y3, x3 + base_width, y3 + base_height], 
                      fill=mic_color)
        
        return icon_image
    
    # Create the initial icon (blue)
    icon_image = create_mic_icon()
    
    # Convert to PhotoImage for Tkinter
    photo_image = ImageTk.PhotoImage(icon_image)
    
    # Create a label with the icon
    icon_label = tk.Label(icon_window, image=photo_image, bg='#2b2b2b', 
                         cursor="hand2")  # Hand cursor to indicate clickability
    icon_label.image = photo_image  # Keep a reference to prevent garbage collection
    icon_label.pack(fill="both", expand=True)
    
    # Create context menu
    context_menu = tk.Menu(icon_window, tearoff=0)
    context_menu.add_command(label="Open VibeScribe", 
                            command=on_click_callback if on_click_callback else lambda: None)
    
    if on_exit_callback:
        context_menu.add_separator()
        context_menu.add_command(label="Exit", command=on_exit_callback)
    
    # Show context menu on right-click
    def show_context_menu(event):
        context_menu.tk_popup(event.x_root, event.y_root)
    
    icon_label.bind("<Button-3>", show_context_menu)  # Right-click
    
    # Add left-click event for main action
    if on_click_callback:
        icon_label.bind("<Button-1>", lambda e: on_click_callback())
    
    # Position at the bottom center of screen
    def position_window():
        # Calculate position (bottom center)
        x = (screen_width - icon_size) // 2
        y = screen_height - icon_size - 50  # 50px from bottom
        
        # Set position
        icon_window.geometry(f"{icon_size}x{icon_size}+{x}+{y}")
    
    # Position it
    position_window()
    
    # Function to update the microphone color (can be called from outside)
    def update_mic_color(color):
        # Create a new icon with the specified color
        new_icon_image = create_mic_icon(color)
        
        # Convert to PhotoImage
        new_photo_image = ImageTk.PhotoImage(new_icon_image)
        
        # Update the label's image
        icon_label.configure(image=new_photo_image)
        icon_label.image = new_photo_image  # Keep a reference
    
    # Add the update_mic_color function as an attribute of the window so it can be called later
    icon_window.update_mic_color = update_mic_color
    
    # Hide initially
    icon_window.withdraw()
    
    return icon_window 