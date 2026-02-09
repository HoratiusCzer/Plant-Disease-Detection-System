# Plant Disease Recognition System

A Flask-based web application that uses machine learning to identify plant diseases from uploaded images.

## Features

- Upload plant leaf images
- AI-powered disease recognition
- Detailed disease information including causes and cures
- Modern, responsive web interface

## Requirements

- Python 3.8 or higher
- TensorFlow 2.13.0
- Flask 2.3.3
- Other dependencies listed in requirements.txt

## Installation

1. Clone or download this repository
2. Navigate to the project directory
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

1. Make sure you have all the required files:
   - `app.py` - Main Flask application
   - `models/plant_disease_recog_model_pwp.keras` - Trained model
   - `plant_disease.json` - Disease information database
   - All static files and templates

2. Run the application:

```bash
python app.py
```

3. Open your web browser and go to: `http://localhost:5000`

## Usage

1. Upload an image of a plant leaf (PNG or JPEG format)
2. The system will analyze the image and provide:
   - Disease name
   - Cause of the disease
   - Recommended cure/treatment

## Project Structure

```
Plant-Disease-Recognition-System/
├── app.py                 # Main Flask application
├── models/                # Trained ML model
├── plant_disease.json     # Disease information database
├── static/                # CSS, JS, and image files
├── templates/             # HTML templates
├── uploadimages/          # Uploaded images storage
└── requirements.txt       # Python dependencies
```

## Troubleshooting

- If the model fails to load, check that the model file exists in the `models/` directory
- Ensure all static files are in their correct directories
- Check that the `plant_disease.json` file is present and readable

## Notes

- The application automatically creates the `uploadimages/` directory if it doesn't exist
- Uploaded images are stored temporarily with unique names
- The system supports 38 different plant disease categories
