@echo off
cd /d "%~dp0.."
where py >nul 2>nul && (set PYTHON=py -3) || (set PYTHON=python)
if not exist venv\Scripts\python.exe (
  echo Creation de l environnement...
  %PYTHON% -m venv venv || goto erreur
)
venv\Scripts\python -m pip install -r installation\requirements.txt || goto erreur
echo.
echo Installation terminee. Lancez DEMO_1_carrefour.bat
pause
exit /b 0
:erreur
echo.
echo ECHEC : verifiez que Python 3 est installe (python.org) et que vous avez internet.
pause
exit /b 1
