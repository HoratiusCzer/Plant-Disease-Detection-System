# 🚀 Quick Start Guide

## Pre-Flight Checklist ✅

Before running the project, complete these steps:

### Step 1: Install Dependencies
```powershell
cd D:\final_project_8th_sem\Plant-Disease-detection-01
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**New packages to install:**
- scikit-learn
- joblib  
- python-dotenv

### Step 2: Create .env File (Optional but Recommended)
Create a `.env` file in the project root with:
```env
SECRET_KEY=your-secret-key-here-change-in-production
DB_SERVER=DESKTOP-2R6Q9CL
DB_NAME=Plant-Disease-Detection-DB
DB_USERNAME=sa
DB_PASSWORD=123
```

**Note:** The app will work without `.env` file (uses fallback defaults), but it's better for security.

### Step 3: Verify Database Connection
Make sure your SQL Server is running and accessible with the credentials above.

### Step 4: Run the Application

**Option A: Using batch file**
```powershell
.\run_app.bat
```

**Option B: Manual start**
```powershell
.\venv\Scripts\Activate.ps1
python app.py
```

**Option C: Using PowerShell script**
```powershell
.\run_app.ps1
```

## Expected Output

You should see:
```
🚀 Starting Plant Disease Recognition App...
📊 Initializing database...
✅ Database initialized successfully!
✅ Plant disease data loaded! Total diseases: 15
✅ Class names loaded! Total classes: 15
✅ New trained model loaded successfully!
✅ KNN model loaded successfully!
✅ Random Forest model loaded successfully!
✅ SVM model loaded successfully!
✅ Feature scaler loaded successfully!
🎉 All models loaded successfully!
🌐 Starting Flask server...
 * Running on http://0.0.0.0:5000
```

## Access the Application

Open your browser and go to:
```
http://localhost:5000
```

## Troubleshooting

### If dependencies fail to install:
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### If database connection fails:
- Check SQL Server is running
- Verify credentials in `.env` or `database.py`
- Check ODBC driver is installed

### If models fail to load:
- Verify all model files exist in `models/` directory
- Check file paths are correct

### If port 5000 is already in use:
Change port in `app.py` last line:
```python
app.run(debug=True, host='0.0.0.0', port=5001)  # Change port number
```

## First Time Setup Notes

⚠️ **Important:** Since passwords are now hashed, any existing users in the database will need to re-register.

The app will automatically:
- Create database tables if they don't exist
- Load all ML models
- Initialize the Flask server

## You're Ready! 🎉

Once you see "Running on http://0.0.0.0:5000", your app is ready to use!

