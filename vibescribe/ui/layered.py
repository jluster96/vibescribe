"""Per-pixel transparent windows on Windows, for smooth edges on the floating pill.

Tk can only make one exact color fully transparent, which leaves curved edges
jagged. A layered window updated with UpdateLayeredWindow takes an image with
an alpha channel instead, so edge pixels blend with whatever is behind them.
Once a window is set up this way, what it shows comes only from ``show()``;
Tk's own drawing in it isn't displayed, but its mouse events still work.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
ULW_ALPHA = 0x02
AC_SRC_OVER = 0x00
AC_SRC_ALPHA = 0x01
BI_RGB = 0
DIB_RGB_COLORS = 0


class _BlendFunction(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


def _api():
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    handle = ctypes.c_void_p
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = handle
    user32.ReleaseDC.argtypes = [wintypes.HWND, handle]
    user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.UpdateLayeredWindow.argtypes = [
        wintypes.HWND,
        handle,
        ctypes.POINTER(wintypes.POINT),
        ctypes.POINTER(wintypes.SIZE),
        handle,
        ctypes.POINTER(wintypes.POINT),
        wintypes.COLORREF,
        ctypes.POINTER(_BlendFunction),
        wintypes.DWORD,
    ]
    user32.UpdateLayeredWindow.restype = wintypes.BOOL
    gdi32.CreateCompatibleDC.argtypes = [handle]
    gdi32.CreateCompatibleDC.restype = handle
    gdi32.CreateDIBSection.argtypes = [
        handle,
        ctypes.POINTER(_BitmapInfoHeader),
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        handle,
        wintypes.DWORD,
    ]
    gdi32.CreateDIBSection.restype = handle
    gdi32.SelectObject.argtypes = [handle, handle]
    gdi32.SelectObject.restype = handle
    gdi32.DeleteObject.argtypes = [handle]
    gdi32.DeleteDC.argtypes = [handle]
    return user32, gdi32


def premultiplied_bgra(image: Image.Image) -> bytes:
    """RGBA pixels in the premultiplied BGRA order UpdateLayeredWindow expects."""
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint16)
    alpha = rgba[..., 3:4]
    rgb = (rgba[..., :3] * alpha + 127) // 255
    bgra = np.concatenate([rgb[..., ::-1], alpha], axis=-1).astype(np.uint8)
    return bgra.tobytes()


class LayeredWindow:
    """Shows RGBA images in a Tk toplevel with per-pixel transparency."""

    def __init__(self, hwnd: int, opacity: float = 1.0) -> None:
        if sys.platform != "win32":
            raise OSError("Layered windows are Windows only")
        self._user32, self._gdi32 = _api()
        self._hwnd = hwnd
        self._blend = _BlendFunction(AC_SRC_OVER, 0, round(255 * opacity), AC_SRC_ALPHA)
        style = self._user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
        self._user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED)

    def show(self, image: Image.Image) -> bool:
        """Display ``image``; the window keeps its current position. False on failure."""
        width, height = image.size
        header = _BitmapInfoHeader()
        header.biSize = ctypes.sizeof(_BitmapInfoHeader)
        header.biWidth = width
        header.biHeight = -height  # top-down rows
        header.biPlanes = 1
        header.biBitCount = 32
        header.biCompression = BI_RGB
        pixels = premultiplied_bgra(image)

        user32, gdi32 = self._user32, self._gdi32
        screen = user32.GetDC(None)
        memory = gdi32.CreateCompatibleDC(screen)
        bits = ctypes.c_void_p()
        bitmap = gdi32.CreateDIBSection(
            memory, ctypes.byref(header), DIB_RGB_COLORS, ctypes.byref(bits), None, 0
        )
        try:
            if not bitmap:
                return False
            ctypes.memmove(bits, pixels, len(pixels))
            previous = gdi32.SelectObject(memory, bitmap)
            ok = user32.UpdateLayeredWindow(
                self._hwnd,
                screen,
                None,
                ctypes.byref(wintypes.SIZE(width, height)),
                memory,
                ctypes.byref(wintypes.POINT(0, 0)),
                0,
                ctypes.byref(self._blend),
                ULW_ALPHA,
            )
            gdi32.SelectObject(memory, previous)
            return bool(ok)
        finally:
            if bitmap:
                gdi32.DeleteObject(bitmap)
            gdi32.DeleteDC(memory)
            user32.ReleaseDC(None, screen)
