@echo off
rem Installa (o ripara) Green Frame Replacer: doppio clic su questo file.
rem Scarica e prepara tutto da solo (Python, PyTorch per la scheda video,
rem librerie), crea l'icona sul desktop e apre il programma.
cd /d "%~dp0" & powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0installazione\installa.ps1" %* & exit /b
