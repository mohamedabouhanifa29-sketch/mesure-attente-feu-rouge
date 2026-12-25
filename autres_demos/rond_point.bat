@echo off
cd /d "%~dp0.."
venv\Scripts\python -B autres_demos\rond_point.py --rapide
if errorlevel 1 echo La demo a echoue : ouvrez resultats\maroc_annotee.mp4
pause
