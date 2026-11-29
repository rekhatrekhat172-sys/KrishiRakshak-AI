<<<<<<< HEAD
# KrishiRakshak-AI

An educational AI agriculture prototype with crop production estimation, crop suggestions, basic soil nutrient screening, and a farmer dashboard.

## Important data note
The included training script creates a **synthetic demonstration dataset** so the application can run immediately. It is not an official agricultural dataset and model scores are not evidence of real-world accuracy. Replace it with verified, region- and crop-specific data and validate with agricultural experts before using predictions for actual farming decisions.

## Features
- Crop yield estimation using Random Forest Regression
- Crop suitability suggestion using Random Forest Classification
- Basic N-P-K screening for fertilizer guidance (not dosage advice)
- SQLite activity history
- Flask web interface

## Setup (Windows)
1. Install Python 3.10 or newer from https://www.python.org/downloads/
2. Extract this ZIP file.
3. Open the extracted `KrishiRakshak-AI` folder in VS Code.
4. Open Terminal in VS Code.
5. Create a virtual environment:
   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   ```
6. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
7. Train the demo models:
   ```bash
   python ml/train_models.py
   ```
8. Start the website:
   ```bash
   python app.py
   ```
9. Open http://127.0.0.1:5000 in your browser.

## Setup (macOS/Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python ml/train_models.py
python app.py
```
Then visit http://127.0.0.1:5000.

## GitHub upload
Create or open your public repository. Upload the extracted project files and folders (not the `.venv` folder). Commit with message `Add KrishiRakshak-AI prototype`.

## Suggested next improvements
- Import verified agricultural datasets (for example, government crop statistics and local soil/weather records).
- Add state/district and crop-specific model training.
- Evaluate using a held-out real dataset and report MAE/RMSE/R².
- Add user authentication, multilingual support, and weather API integration.
- Have fertilizer rates reviewed by a qualified agronomist.

## Disclaimer
This prototype is for learning and demonstration only. It does not replace soil testing, local agricultural extension services, or professional agronomic advice.
=======
🌱 KrishiRakshak AI
Predict the Problem. Protect the Crop. Empower the Farmer.
About the Project

KrishiRakshak AI is an AI-powered agricultural platform designed to help farmers identify potential crop risks using weather intelligence, satellite data and AI-based crop image assessment.

Problem Statement

Farmers face unpredictable weather, crop diseases, pest attacks and limited access to timely agricultural guidance.

Our Solution

KrishiRakshak AI aims to provide:

AI-based crop disease assessment.
Weather-based crop-risk alerts.
Satellite-based vegetation monitoring.
Personalized agricultural recommendations.
Kannada and regional-language voice assistance.
Technology Stack
Frontend: Flutter / React
Backend: Python, FastAPI
Database: PostgreSQL
AI/ML: TensorFlow, PyTorch
Weather APIs
Sentinel-2 satellite data
Kannada voice technology
Target Market

Small and marginal farmers, initially focusing on tomato farmers in Kolar, Karnataka, India.

Innovation

Combining climate intelligence, AI-powered crop assessment and farmer feedback to support proactive and climate-resilient agriculture.

Current Stage

Idea / Pre-MVP. Prototype development is planned.

Vision

To make farming smarter, more accessible and climate-resilient through artificial intelligence.

KrishiRakshak AI – Empowering Farmers Through Intelligent Agriculture.# KrishiRakshak-AI
AI-powered climate-smart agricultural early-warning platform.
>>>>>>> ff89404ab3f53230956b0922bf86697f20a44ce4
