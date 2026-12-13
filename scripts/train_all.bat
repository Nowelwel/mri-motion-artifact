@echo off
setlocal
cd /d "%~dp0.."

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

echo ===========================================================
echo  FULL TRAINING PIPELINE — MRI Motion Artifact (MR-ART)
echo  1. Preprocessing 2D Slices & Simulasi k-space
echo  2. Training Modul 1 (XGBoost, EfficientNet, ResNet, DenseNet)
echo  3. Training Modul 2 (NLM, Vanilla UNet, ResAttention UNet, Pix2Pix)
echo  4. Evaluasi End-to-End, Grad-CAM & Repeat-Scan Reduction
echo ===========================================================
echo.

set "EP_DET=20"
set /p "EP_DET=Masukkan jumlah epoch Modul 1 [default 20]: "
if "%EP_DET%"=="" set "EP_DET=20"

set "EP_COR=20"
set /p "EP_COR=Masukkan jumlah epoch Modul 2 [default 20]: "
if "%EP_COR%"=="" set "EP_COR=20"

echo.
echo [1/4] Menjalankan prepare_slices.py ...
"%PY%" src\data\prepare_slices.py
if errorlevel 1 goto :fail

echo.
echo [2/4] Menjalankan train_detection.py (Modul 1, epochs=%EP_DET%) ...
"%PY%" src\train\train_detection.py --epochs %EP_DET%
if errorlevel 1 goto :fail

echo.
echo [3/4] Menjalankan train_correction.py (Modul 2, epochs=%EP_COR%) ...
"%PY%" src\train\train_correction.py --epochs %EP_COR%
if errorlevel 1 goto :fail

echo.
echo [4/4] Menjalankan evaluate_pipeline.py ...
"%PY%" src\eval\evaluate_pipeline.py
if errorlevel 1 goto :fail

echo.
echo ===========================================================
echo  SELESAI! Bobot terbaik tersimpan di:
echo    - models\classifier_best.pt
echo    - models\corrector_best.pt
echo  Hasil grafik & tabel tersimpan di folder: results\
echo ===========================================================
pause
exit /b 0

:fail
echo.
echo [ERROR] Proses berhenti karena terjadi kesalahan di atas.
pause
exit /b 1
