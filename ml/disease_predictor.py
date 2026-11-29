
from pathlib import Path
import numpy as np
import tensorflow as tf

# Model file locations
MODEL_PATH = Path("models/disease_model.keras")
CLASS_PATH = Path("models/disease_classes.txt")

# Load trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not CLASS_PATH.exists():
    raise FileNotFoundError(f"Class names not found: {CLASS_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

# Load disease class names
with open(CLASS_PATH, "r", encoding="utf-8") as file:
    class_names = [line.strip() for line in file if line.strip()]


def predict_disease(image_path):
    """
    Predict the crop disease from a leaf image.

    Returns the predicted class and model confidence.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Load and resize image
    image = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )

    # Convert image to array
    image_array = tf.keras.utils.img_to_array(image)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Predict
    predictions = model.predict(image_array, verbose=0)

    # Get highest probability
    predicted_index = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_index])

    predicted_class = class_names[predicted_index]

    # Return prediction details
    return {
        "disease": predicted_class,
        "confidence": round(confidence * 100, 2)
    }


if __name__ == "__main__":
    print("Plant Disease Prediction Module Loaded Successfully!")
    print("Number of supported classes:", len(class_names))
    print("Model is ready for predictions.")
