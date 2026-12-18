@echo off
rem RilievoApp - avvio per Windows (anche in Parallels). Prima volta installa; ogni avvio si aggiorna.
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
set DATA=%LOCALAPPDATA%\RilievoApp
set VENV=%DATA%\venv
if not exist "%DATA%" mkdir "%DATA%"
if not exist "%VENV%\Scripts\python.exe" (
  echo Prima installazione dei componenti, attendere...
  %PY% -m venv "%VENV%" || (echo Serve Python 3.10+ da https://www.python.org/downloads/windows/ & pause & exit /b 1)
  "%VENV%\Scripts\python" -m pip install --upgrade pip
)
call :req
"%VENV%\Scripts\python" aggiorna.py
if %ERRORLEVEL%==10 call :req
"%VENV%\Scripts\python" -m rilievo.app
pause
exit /b 0
:req
fc /b requirements.txt "%VENV%\.requirements" >nul 2>nul
if errorlevel 1 (
  "%VENV%\Scripts\python" -m pip install -r requirements.txt || (echo Installazione non riuscita & pause & exit /b 1)
  "%VENV%\Scripts\python" -m pip install pye57
  copy /y requirements.txt "%VENV%\.requirements" >nul
)
exit /b 0
