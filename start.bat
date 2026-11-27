@echo off
chcp 65001 >nul
title NarraCut Studio - Local GPU Engine
cd /d "%~dp0"

echo ================================================================
echo   NARRACUT STUDIO — LOCAL GPU VIDEO PRODUCTION ENGINE
echo ================================================================
echo   URL : http://localhost:8501
echo   Stop: Tutup jendela ini atau tekan Ctrl+C
echo ================================================================
echo.

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -m streamlit run app.py
    goto :done
)

where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    python -m streamlit run app.py
    goto :done
)

if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m streamlit run app.py
    goto :done
)

echo [ERROR] Python tidak ditemukan. Pastikan Python 3.12+ sudah terinstal.
pause
exit /b 1

:done
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Aplikasi berhenti dengan exit code %ERRORLEVEL%.
    pause
)
