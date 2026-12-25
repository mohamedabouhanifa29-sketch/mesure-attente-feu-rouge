@echo off
cd /d "%~dp0.."
venv\Scripts\python -B autres_demos\passage_pieton.py
if errorlevel 1 echo La demo a echoue : ouvrez resultats\attente_annotee.mp4
pause
