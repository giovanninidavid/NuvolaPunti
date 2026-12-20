@echo off
rem RilievoApp - avvio per Windows (anche in Parallels). Prima volta installa; ogni avvio si aggiorna.
cd /d "%~dp0"
rem Python: prima le versioni con tutti i componenti gia' pronti (3.13, 3.12, 3.11)
set PY=python
where py >nul 2>nul && set PY=py -3
for %%v in (3.11 3.12 3.13) do (py -%%v -c "" >nul 2>nul && set PY=py -%%v)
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
  "%VENV%\Scripts\python" -m pip install --only-binary=:all: -r requirements.txt || (echo Installazione non riuscita: installare Python 3.13 da https://www.python.org/downloads/windows/ e cancellare la cartella %VENV% & pause & exit /b 1)
  "%VENV%\Scripts\python" -m pip install pye57
  copy /y requirements.txt "%VENV%\.requirements" >nul
)
exit /b 0
