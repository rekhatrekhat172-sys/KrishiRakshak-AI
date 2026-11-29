
from flask import Flask, render_template, request, redirect, url_for, flash
import os
import sqlite3
import uuid
from datetime import datetime
from werkzeug.utils import secure_filename

from ml.predictors import (
    predict_yield,
    recommend_crop,
    recommend_fertilizer,
    load_models
)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-key")

# Database configuration
DB_PATH = os.path.join("instance", "krishirakshak.db")
os.makedirs("instance", exist_ok=True)

# Disease image upload configuration
UPLOAD_FOLDER = os.path.join("static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


# ==========================================
# DATABASE FUNCTIONS
# ==========================================

def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS activity (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                activity_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def log_activity(kind, summary):
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """INSERT INTO activity
            (activity_type, summary, created_at)
            VALUES (?, ?, ?)""",
            (
                kind,
                summary,
                datetime.now().strftime("%Y-%m-%d %H:%M")
            )
        )


def recent_activity():
    with sqlite3.connect(DB_PATH) as con:
        return con.execute(
            """SELECT activity_type, summary, created_at
            FROM activity ORDER BY id DESC LIMIT 8"""
        ).fetchall()


# ==========================================
# IMAGE VALIDATION
# ==========================================

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ==========================================
# HOME DASHBOARD
# ==========================================

@app.route("/")
def index():
    return render_template(
        "index.html",
        activities=recent_activity()
    )


# ==========================================
# CROP PRODUCTION PREDICTION
# ==========================================

@app.route("/yield", methods=["GET", "POST"])
def yield_prediction():
    result = None

    if request.method == "POST":
        try:
            values = {
                "rainfall": float(request.form["rainfall"]),
                "temperature": float(request.form["temperature"]),
                "humidity": float(request.form["humidity"]),
                "soil_ph": float(request.form["soil_ph"]),
                "soil_nitrogen": float(request.form["soil_nitrogen"]),
                "soil_phosphorus": float(request.form["soil_phosphorus"]),
                "soil_potassium": float(request.form["soil_potassium"]),
                "area_hectares": float(request.form["area_hectares"])
            }

            if values["area_hectares"] <= 0:
                raise ValueError("Area must be greater than zero.")

            per_hectare = predict_yield(values)

            result = {
                "per_hectare": round(per_hectare, 2),
                "total": round(
                    per_hectare * values["area_hectares"], 2
                )
            }

            log_activity(
                "Yield prediction",
                f"Estimated {result['total']} tonnes "
                f"for {values['area_hectares']} hectares"
            )

        except Exception as exc:
            flash(f"Please check your inputs: {exc}", "danger")

    return render_template("yield.html", result=result)


# ==========================================
# CROP RECOMMENDATION
# ==========================================

@app.route("/crop", methods=["GET", "POST"])
def crop_recommendation():
    result = None

    if request.method == "POST":
        try:
            values = {
                k: float(request.form[k])
                for k in [
                    "nitrogen", "phosphorus", "potassium",
                    "temperature", "humidity", "ph", "rainfall"
                ]
            }

            result = recommend_crop(values)

            log_activity(
                "Crop recommendation",
                f"Suggested {result['crop']}"
            )

        except Exception as exc:
            flash(f"Please check your inputs: {exc}", "danger")

    return render_template("crop.html", result=result)


# ==========================================
# FERTILIZER GUIDANCE
# ==========================================

@app.route("/fertilizer", methods=["GET", "POST"])
def fertilizer():
    result = None

    if request.method == "POST":
        try:
            values = {
                k: float(request.form[k])
                for k in [
                    "nitrogen", "phosphorus", "potassium",
                    "temperature", "humidity", "moisture"
                ]
            }

            result = recommend_fertilizer(values)

            log_activity(
                "Fertilizer guidance",
                result["recommendation"]
            )

        except Exception as exc:
            flash(f"Please check your inputs: {exc}", "danger")

    return render_template("fertilizer.html", result=result)


# ==========================================
# PLANT DISEASE DETECTION
# ==========================================

@app.route("/disease", methods=["GET", "POST"])
def disease_detection():
    result = None
    image_url = None

    if request.method == "POST":

        if "leaf_image" not in request.files:
            flash("Please select a leaf image.", "danger")
            return render_template("disease.html")

        file = request.files["leaf_image"]

        if file.filename == "":
            flash("No image selected.", "danger")
            return render_template("disease.html")

        if not allowed_file(file.filename):
            flash(
                "Please upload a JPG, JPEG or PNG image.",
                "danger"
            )
            return render_template("disease.html")

        try:
            # Generate a unique safe filename
            extension = secure_filename(file.filename).rsplit(
                ".", 1
            )[1].lower()

            filename = f"{uuid.uuid4().hex}.{extension}"

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            file.save(filepath)

            # Load the trained model and predict disease
            from ml.disease_predictor import predict_disease

            prediction = predict_disease(filepath)

            result = prediction
            image_url = url_for(
                "static",
                filename=f"uploads/{filename}"
            )

            log_activity(
                "Plant disease detection",
                f"Predicted {prediction['disease']} "
                f"with {prediction['confidence']}% confidence"
            )

        except Exception as exc:
            flash(
                f"Unable to process the image: {exc}",
                "danger"
            )

    return render_template(
        "disease.html",
        result=result,
        image_url=image_url
    )


# ==========================================
# ABOUT PROJECT
# ==========================================

@app.route("/about")
def about():
    return render_template("about.html")


# ==========================================
# APPLICATION START
# ==========================================

if __name__ == "__main__":
    init_db()
    load_models()

    app.run(debug=True, use_reloader=False)
