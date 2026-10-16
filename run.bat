@echo off
rem Launch VibeScribe from a source checkout.
rem Uses uv if it's installed, otherwise the Python environment on PATH.
cd /d "%~dp0"
where uv >nul 2>nul
if %errorlevel%==0 (
    start "" uv run pythonw -m vibescribe
) else (
    start "" pythonw -m vibescribe
)
