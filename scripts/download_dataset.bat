@echo off
setlocal
cd /d "%~dp0.."

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

echo ===================================================
echo  Download MR-ART Dataset (OpenNeuro ds004173)
echo  Semua 148 subjek (file yang sudah ada otomatis skip)
echo ===================================================
echo.

"%PY%" src\data\download_mrart.py --workers 4

echo.
echo Selesai. Tekan tombol apa saja untuk menutup...
pause >nul
