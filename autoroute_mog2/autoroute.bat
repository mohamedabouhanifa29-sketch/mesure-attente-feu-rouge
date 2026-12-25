@echo off
cd /d "%~dp0.."
venv\Scripts\python -B autoroute_mog2\demo.py %*
if errorlevel 1 echo La demo a echoue : lisez autoroute_mog2\VIDEOS_A_TELECHARGER.md
pause
