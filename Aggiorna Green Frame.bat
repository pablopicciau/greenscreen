@echo off
rem Aggiorna Green Frame Replacer all'ultima versione: doppio clic su questo file.
cd /d "%~dp0" & powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0installazione\aggiorna.ps1" %* & exit /b
