@echo off
REM Batch script to run the Flask app
REM Usage: run_app.bat

echo 🚀 Starting Plant Disease Recognition App...

REM Activate virtual environment and run app
call venv\Scripts\activate.bat
python app.py

