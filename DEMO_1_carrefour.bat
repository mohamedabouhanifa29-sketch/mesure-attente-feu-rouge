@echo off
cd /d "%~dp0"
venv\Scripts\python -B programme\demo_1_carrefour.py
if errorlevel 1 echo La demo a echoue : ouvrez resultats\carrefour_annote.mp4
pause
