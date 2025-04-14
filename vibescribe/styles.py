import tkinter as tk
from tkinter import ttk

def apply_styles(root):
    """Apply the modern dark theme styles to the application."""
    
    # Configure modern dark theme
    root.configure(bg='#1e1e1e')  # Darker background
    style = ttk.Style()
    style.theme_use('clam')
    
    # Configure colors
    style.configure('.',
        background='#1e1e1e',
        foreground='#ffffff',
        fieldbackground='#2d2d2d',
        troughcolor='#2d2d2d',
        selectbackground='#4a9eff',
        selectforeground='#ffffff')
    
    # Configure custom toggle switch style
    style.layout('Toggle.TCheckbutton',
                [('Checkbutton.padding',
                  {'children': [('Checkbutton.indicator',
                               {'side': 'left', 'sticky': ''}),
                              ('Checkbutton.label',
                               {'side': 'left', 'sticky': ''})],
                   'sticky': 'nswe'})])
    
    style.configure('Toggle.TCheckbutton',
        background='#1e1e1e',
        foreground='#ffffff',
        font=("Segoe UI", 9),
        indicatorwidth=40,
        indicatorheight=20,
        indicatormargin=8,
        indicatorbackground='#2d2d2d',
        indicatorforeground='#4a9eff')
    style.map('Toggle.TCheckbutton',
        indicatorbackground=[('selected', '#4a9eff'), ('!selected', '#2d2d2d')],
        background=[('active', '#1e1e1e')],
        foreground=[('active', '#ffffff')])
    
    # Configure frames
    style.configure('TLabelframe', 
        background='#1e1e1e',
        foreground='#ffffff',
        borderwidth=0,
        bordercolor='#1e1e1e',
        relief='flat')
    style.configure('TLabelframe.Label',
        background='#1e1e1e',
        foreground='#ffffff',
        font=("Segoe UI", 9))
    style.configure('TFrame',
        background='#1e1e1e',
        borderwidth=0)
    # Special frameless style
    style.configure('NoBorder.TFrame',
        background='#1e1e1e',
        borderwidth=0,
        highlightthickness=0,
        relief='flat')
    
    # Configure regular buttons
    style.configure('TButton',
        background='#2d2d2d',
        foreground='#ffffff',
        borderwidth=0,
        focuscolor='none',
        padding=10,
        font=("Segoe UI", 9),
        relief='flat')
    style.map('TButton',
        background=[('active', '#3d3d3d'), ('pressed', '#2d2d2d')],
        relief=[('pressed', 'flat'), ('!pressed', 'flat')])
        
    # Configure accent (primary) button
    style.configure('Accent.TButton',
        background='#4a9eff',
        foreground='#ffffff',
        borderwidth=0,
        focuscolor='none',
        padding=10,
        font=("Segoe UI", 9, "bold"))
    style.map('Accent.TButton',
        background=[('active', '#5abaff'), ('pressed', '#3a8eef')],
        relief=[('pressed', 'flat'), ('!pressed', 'flat')])
        
    # Configure settings button
    style.configure('Settings.TButton',
        background='#1e1e1e',
        foreground='#888888',
        borderwidth=0,
        focuscolor='none',
        padding=5,
        font=("Segoe UI", 14))
    style.map('Settings.TButton',
        background=[('active', '#1e1e1e'), ('pressed', '#1e1e1e')],
        foreground=[('active', '#ffffff'), ('pressed', '#4a9eff')],
        relief=[('pressed', 'flat'), ('!pressed', 'flat')])
        
    # Configure labels
    style.configure('TLabel',
        background='#1e1e1e',
        foreground='#ffffff',
        font=("Segoe UI", 9))
        
    # Configure entry fields
    style.configure('TEntry',
        fieldbackground='#2d2d2d',
        foreground='#ffffff',
        borderwidth=1,
        bordercolor='#383838',
        padding=8,
        font=("Segoe UI", 9))
        
    # Configure combobox
    style.configure('TCombobox',
        background='#2d2d2d',
        fieldbackground='#2d2d2d',
        foreground='#ffffff',
        arrowcolor='#4a9eff',
        borderwidth=0,
        bordercolor='#2d2d2d',
        padding=8,
        font=("Segoe UI", 9))
    style.map('TCombobox',
        fieldbackground=[('readonly', '#2d2d2d')],
        selectbackground=[('readonly', '#4a9eff')],
        selectforeground=[('readonly', '#ffffff')])
        
    # Remove borders from combobox
    root.option_add('*TCombobox*Listbox*background', '#2d2d2d')
    root.option_add('*TCombobox*Listbox*foreground', '#ffffff')
    root.option_add('*TCombobox*Listbox*selectBackground', '#4a9eff')
    root.option_add('*TCombobox*Listbox*selectForeground', '#ffffff')
    root.option_add('*TCombobox*Listbox*borderWidth', '0')
    root.option_add('*TCombobox*Listbox*highlightThickness', '0')
    root.option_add('*TCombobox*Listbox*relief', 'flat')
        
    # Configure radio buttons
    style.configure('TRadiobutton',
        background='#1e1e1e',
        foreground='#ffffff',
        font=("Segoe UI", 9),
        indicatorcolor='#4a9eff',
        indicatorbackground='#1e1e1e')
    style.map('TRadiobutton',
        indicatorcolor=[('selected', '#4a9eff'), ('!selected', '#2d2d2d')],
        background=[('active', '#1e1e1e')])
        
    # Configure checkbutton
    style.configure('TCheckbutton',
        background='#1e1e1e',
        foreground='#ffffff',
        font=("Segoe UI", 9),
        indicatorcolor='#4a9eff',
        indicatorbackground='#2d2d2d')
    style.map('TCheckbutton',
        indicatorcolor=[('selected', '#4a9eff'), ('!selected', '#2d2d2d')],
        background=[('active', '#1e1e1e')])
        
    # Configure scrollbar
    style.configure('Vertical.TScrollbar',
        background='#2d2d2d',
        borderwidth=0,
        arrowcolor='#4a9eff',
        troughcolor='#1e1e1e',
        width=8)
    style.map('Vertical.TScrollbar',
        background=[('active', '#3d3d3d'), ('pressed', '#2d2d2d')])
        
    # Configure sliders
    style.configure('Horizontal.TScale',
        background='#1e1e1e',
        troughcolor='#2d2d2d',
        borderwidth=0,
        sliderthickness=12,
        sliderlength=12,
        sliderrelief='flat')
    style.map('Horizontal.TScale',
        background=[('active', '#4a9eff')],
        troughcolor=[('active', '#2d2d2d')])
        
    # Configure text widget colors
    root.option_add('*Text*background', '#2d2d2d')
    root.option_add('*Text*foreground', '#ffffff')
    root.option_add('*Text*selectBackground', '#4a9eff')
    root.option_add('*Text*selectForeground', '#ffffff')
    root.option_add('*Text*borderWidth', '0')
    root.option_add('*Text*highlightThickness', '0')
    root.option_add('*Text*font', '{Segoe UI} 10')
    
    # Configure progress bars
    style.configure('Horizontal.TProgressbar',
        background='#4a9eff',
        troughcolor='#2d2d2d',
        borderwidth=0,
        thickness=4)
        
    # Add a style for recording button
    style.configure('Recording.TButton',
        background='#ff4a4a',  # Red color for recording
        foreground='#ffffff',
        borderwidth=0,
        focuscolor='none',
        padding=10,
        font=("Segoe UI", 9, "bold"))
    style.map('Recording.TButton',
        background=[('active', '#ff5a5a'), ('pressed', '#ff3a3a')],
        relief=[('pressed', 'flat'), ('!pressed', 'flat')])
        
    return style 