@echo off
rem Apre la finestra di Green Frame Replacer (doppio clic su questo file).
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Il programma non e' ancora installato in "%~dp0".
    echo Fai prima doppio clic su "Installa Green Frame.bat", nella stessa cartella.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m greenframe.gui
