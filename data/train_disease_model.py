
import tensorflow as tf
from pathlib import Path

# Dataset location
DATASET_DIR = Path(
    "archive/New Plant Diseases Dataset(Augmented)"
)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 123

print("Checking dataset...")

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_DIR}"
    )

# Load images from crop/disease class folders
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("Number of classes:", len(class_names))
print("Classes:", class_names)

# Improve loading performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# Load pretrained MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(
    len(class_names), activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Starting training...")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)

# Save trained model and class labels
Path("models").mkdir(exist_ok=True)

model.save("models/disease_model.keras")

with open("models/disease_classes.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(class_names))

print("Training completed!")
print("Model saved in models/disease_model.keras")
