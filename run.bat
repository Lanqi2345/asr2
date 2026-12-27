@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PROJECT_CONDA=conda"
if defined CONDA_EXE set "PROJECT_CONDA=%CONDA_EXE%"
if not defined CONDA_EXE if exist "D:\miniconda3\Scripts\conda.exe" set "PROJECT_CONDA=D:\miniconda3\Scripts\conda.exe"
call "%PROJECT_CONDA%" run --no-capture-output -n audio-splicing python -m streamlit run app.py %*
if errorlevel 1 (
  echo 启动失败。请先在 Anaconda Prompt 执行 conda env create -f environment.yml
  pause
)
