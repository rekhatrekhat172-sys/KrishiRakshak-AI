import os
import joblib
import numpy as np
import pandas as pd

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
YIELD_MODEL = os.path.join(MODEL_DIR, "yield_model.joblib")
CROP_MODEL = os.path.join(MODEL_DIR, "crop_model.joblib")

def load_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not (os.path.exists(YIELD_MODEL) and os.path.exists(CROP_MODEL)):
        from ml.train_models import train
        train()

def predict_yield(values):
    load_models()
    model = joblib.load(YIELD_MODEL)
    row = pd.DataFrame([values])[["rainfall", "temperature", "humidity", "soil_ph",
                                  "soil_nitrogen", "soil_phosphorus", "soil_potassium"]]
    return max(0.1, float(model.predict(row)[0]))

def recommend_crop(values):
    load_models()
    model = joblib.load(CROP_MODEL)
    row = pd.DataFrame([values])[["nitrogen", "phosphorus", "potassium",
                                  "temperature", "humidity", "ph", "rainfall"]]
    crop = str(model.predict(row)[0])
    return {"crop": crop, "note": "This is a model-based suggestion. Compare it with local agricultural guidance before planting."}

def recommend_fertilizer(v):
    n, p, k = v["nitrogen"], v["phosphorus"], v["potassium"]
    low = []
    if n < 50: low.append("Nitrogen appears low")
    if p < 40: low.append("Phosphorus appears low")
    if k < 40: low.append("Potassium appears low")
    if not low: 
        return {"recommendation": "The entered N-P-K values are not below the prototype's screening thresholds.",
                "detail": "Confirm soil test results and crop-specific nutrient requirements with a soil laboratory or local agronomist."}
    return {"recommendation": "; ".join(low),
            "detail": "Do not apply fertilizer based only on this screening. Use a laboratory soil test and crop-specific recommendation to determine product and dosage."}
