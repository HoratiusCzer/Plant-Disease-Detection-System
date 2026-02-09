# PowerShell script to run the Flask app
# Usage: .\run_app.ps1

Write-Host "🚀 Starting Plant Disease Recognition App..." -ForegroundColor Green

# Activate virtual environment and run app
& ".\venv\Scripts\Activate.ps1"
python app.py

