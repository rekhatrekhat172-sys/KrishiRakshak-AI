
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

DATASET_DIR = Path("dataset_full/train")
MODEL_DIR = Path("models")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
TRAINING_STEPS = 2000
SEED = 123

# ==========================================
# 2. CHECK DATASET
# ==========================================

print("Checking dataset folder...")

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_DIR.resolve()}"
    )

class_folders = [
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
]

if len(class_folders) < 2:
    raise ValueError(
        "At least two disease class folders are required."
    )

print("Dataset found!")
print("Number of disease classes:", len(class_folders))

# ==========================================
# 3. LOAD DATASET
# ==========================================

print("\nLoading leaf images...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

class_names = train_ds.class_names
number_of_classes = len(class_names)

print("\nDetected classes:")
for class_name in class_names:
    print("-", class_name)

print("\nTotal classes:", number_of_classes)

# ==========================================
# 4. OPTIMIZE DATA LOADING
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(
    buffer_size=AUTOTUNE
)

val_ds = val_ds.prefetch(
    buffer_size=AUTOTUNE
)

# ==========================================
# 5. LOAD MOBILENETV2
# ==========================================

print("\nLoading MobileNetV2...")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# ==========================================
# 6. BUILD DISEASE DETECTION MODEL
# ==========================================

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),

    layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1
    ),

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dropout(0.2),

    layers.Dense(
        number_of_classes,
        activation="softmax"
    )
])

# ==========================================
# 7. COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel architecture:")
model.summary()

# ==========================================
# 8. TRAIN MODEL
# ==========================================

print("\nStarting plant disease model training...")

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )
]

history = model.fit(
    train_ds.repeat(),
    validation_data=val_ds,
    steps_per_epoch=TRAINING_STEPS,
    validation_steps=100,
    epochs=1,
    callbacks=callbacks
)
# ==========================================
# 9. EVALUATE MODEL
# ==========================================

print("\nEvaluating model...")

loss, accuracy = model.evaluate(val_ds)

print(f"Validation Loss: {loss:.4f}")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")

# ==========================================
# 10. SAVE MODEL AND CLASS NAMES
# ==========================================

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

model.save(
    MODEL_DIR / "disease_model.keras"
)

with open(
    MODEL_DIR / "disease_classes.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write("\n".join(class_names))

print("\n================================")
print("PLANT DISEASE MODEL TRAINING COMPLETED")
print("================================")

print("Model saved: models/disease_model.keras")
print("Classes saved: models/disease_classes.txt")
