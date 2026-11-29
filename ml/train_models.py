import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
os.makedirs(MODELS, exist_ok=True)

def generate_demo_data(n=1800, seed=42):
    rng = np.random.default_rng(seed)
    crops = np.array(["rice", "wheat", "maize", "cotton", "sugarcane", "groundnut"])
    rows = []
    for _ in range(n):
        crop = rng.choice(crops)
        rainfall = rng.uniform(250, 1800)
        temp = rng.uniform(15, 38)
        humidity = rng.uniform(25, 95)
        ph = rng.uniform(4.5, 8.5)
        nitrogen, phosphorus, potassium = rng.uniform(10, 140), rng.uniform(5, 100), rng.uniform(5, 100)
        crop_factor = {"rice":1.15,"wheat":0.85,"maize":1.0,"cotton":0.75,"sugarcane":1.35,"groundnut":0.7}[crop]
        climate = max(0.25, 1 - abs(temp - 27)/35) * max(0.3, 1 - abs(ph - 6.5)/5)
        water = max(0.25, 1 - abs(rainfall - 900)/1800)
        nutrients = min(1.25, 0.65 + (nitrogen+phosphorus+potassium)/500)
        yield_t = max(0.3, crop_factor * climate * water * nutrients * rng.uniform(2.2, 5.2))
        rows.append([rainfall,temp,humidity,ph,nitrogen,phosphorus,potassium,yield_t,crop])
    df = pd.DataFrame(rows, columns=["rainfall","temperature","humidity","soil_ph","soil_nitrogen","soil_phosphorus","soil_potassium","yield_tonnes_per_hectare","crop"])
    df.to_csv(os.path.join(DATA, "demo_agriculture_data.csv"), index=False)
    return df

def train():
    os.makedirs(DATA, exist_ok=True)
    df = generate_demo_data()
    yield_features = ["rainfall","temperature","humidity","soil_ph","soil_nitrogen","soil_phosphorus","soil_potassium"]
    X_train, X_test, y_train, y_test = train_test_split(df[yield_features], df["yield_tonnes_per_hectare"], test_size=.2, random_state=42)
    reg = RandomForestRegressor(n_estimators=180, random_state=42, min_samples_leaf=2)
    reg.fit(X_train, y_train)
    mae = mean_absolute_error(y_test, reg.predict(X_test))
    joblib.dump(reg, os.path.join(MODELS, "yield_model.joblib"))

    crop_features = ["nitrogen","phosphorus","potassium","temperature","humidity","ph","rainfall"]
    Xc = df.rename(columns={"soil_nitrogen":"nitrogen","soil_phosphorus":"phosphorus","soil_potassium":"potassium","soil_ph":"ph"})[crop_features]
    X_train, X_test, y_train, y_test = train_test_split(Xc, df["crop"], test_size=.2, random_state=42, stratify=df["crop"])
    clf = RandomForestClassifier(n_estimators=180, random_state=42, min_samples_leaf=2)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    joblib.dump(clf, os.path.join(MODELS, "crop_model.joblib"))
    print(f"Models trained. Demo-data MAE: {mae:.3f} tonnes/ha; crop accuracy: {acc:.1%}")
    print("IMPORTANT: Metrics are from synthetic demonstration data, not real-world validation.")

if __name__ == "__main__":
    train()
