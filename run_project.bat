@echo off
TITLE RetinaMTL-XAI: Automated Retinal Screening & Explainable AI
COLOR 0B

echo ======================================================================
echo    RETINAMTL-XAI: MULTI-TASK RETINAL HEALTH PREDICTION & XAI
echo ======================================================================
echo.
echo [1] Launch Interactive Web Diagnostic Studio (Node.js - Instant Zero Config)
echo [2] Launch Python Streamlit Dashboard (Requires Python + Streamlit)
echo [3] Run Multi-Task Model Training (train.py)
echo [4] Run Benchmark Evaluation (evaluate.py)
echo [5] Run Single-Image Inference and Explainability Demo (infer.py)
echo [6] Run Automated Unit Test Suite (tests/)
echo [7] Open Project Report and Research Paper (docs/)
echo [8] Exit
echo.
set /p opt="Select an option [1-8]: "

if "%opt%"=="1" (
    echo.
    echo Starting Real-Time PyTorch AI Backend (FastAPI on Port 8000)...
    start /B python src/inference/api_service.py
    timeout /t 2 /nobreak >nul
    echo Starting Node.js Clinical Dashboard (Port 3000)...
    echo Opening Web Diagnostic Studio at http://localhost:3000
    start "" http://localhost:3000
    node app/server.js
    pause
    goto end
)

if "%opt%"=="2" (
    echo.
    echo Launching Streamlit Clinical Dashboard...
    streamlit run app/app.py
    pause
    goto end
)

if "%opt%"=="3" (
    echo.
    echo Running Multi-Task Model Training...
    python train.py --epochs 10 --batch-size 8
    pause
    goto end
)

if "%opt%"=="4" (
    echo.
    echo Running Benchmark Evaluation...
    python evaluate.py
    pause
    goto end
)

if "%opt%"=="5" (
    echo.
    echo Running Single-Image Inference with Grad-CAM++...
    python infer.py
    pause
    goto end
)

if "%opt%"=="6" (
    echo.
    echo Running Unit Tests...
    python -m unittest discover tests
    pause
    goto end
)

if "%opt%"=="7" (
    echo.
    echo Opening Documentation...
    start "" docs\PROJECT_REPORT.md
    start "" docs\RESEARCH_PAPER_DRAFT.md
    goto end
)

:end
echo Goodbye!
