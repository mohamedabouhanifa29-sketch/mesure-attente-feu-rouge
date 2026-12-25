@echo off
cd /d "%~dp0"
venv\Scripts\python -B programme\demo_2_feu_intelligent.py
if errorlevel 1 echo La demo a echoue : ouvrez resultats\feu_intelligent.mp4
pause
