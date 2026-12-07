@echo off
rem Apre la finestra di Green Frame Replacer (doppio clic su questo file).
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Ambiente Python non trovato in "%~dp0.venv".
    echo Segui le istruzioni di installazione nel file README.md.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m greenframe.gui
