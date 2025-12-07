import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
import pickle

IMGSIZE = 224
BATCHSIZE = 16
EPOCHS = 30

PROJECT_ROOT = r"C:\Users\user\Videos\MLproject"
DATASET_ROOT = os.path.join(PROJECT_ROOT, "dataset", "soil_dataset", "soil-types-dataset", "Dataset", "Train")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
SOIL_MODEL_PATH = os.path.join(MODELS_DIR, "soil_model.keras")            
SOIL_CLASSES_PATH = os.path.join(MODELS_DIR, "soil_classes.pkl")


train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=25,
    width_shift_range=0.10,
    height_shift_range=0.10,
    shear_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    DATASET_ROOT,
    target_size=(IMGSIZE, IMGSIZE),
    batch_size=BATCHSIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    DATASET_ROOT,
    target_size=(IMGSIZE, IMGSIZE),
    batch_size=BATCHSIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

soil_types = train_gen.class_indices
num_classes = len(soil_types)
print("\nSoil classes:", soil_types)


class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(num_classes),
    y=np.concatenate([train_gen.classes])
)
class_weights = {i: w for i, w in enumerate(class_weights)}


base_model = keras.applications.ConvNeXtBase(
    weights="imagenet", include_top=False, input_shape=(IMGSIZE, IMGSIZE, 3)
)
base_model.trainable = False

inputs = keras.Input(shape=(IMGSIZE, IMGSIZE, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation="relu", kernel_regularizer=keras.regularizers.l2(0.01))(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(0.01))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=2), keras.metrics.Precision(), keras.metrics.Recall()]
)

callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True, mode="max"),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=2e-6),
    keras.callbacks.ModelCheckpoint(SOIL_MODEL_PATH, monitor="val_accuracy", save_best_only=True, mode="max")
]

# --- TRAINING ---
history = model.fit(
    train_gen, validation_data=val_gen,
    epochs=EPOCHS,
    verbose=1,
    callbacks=callbacks,
    class_weight=class_weights
)

results = model.evaluate(val_gen)
print("Validation Accuracy:", results[1])
print("Top-2 Accuracy:", results[2])
print("Precision:", results[3])
print("Recall:", results[4])

# --- SAVE FOR FLASK APP ---
model.save(SOIL_MODEL_PATH)   # Save as .keras file
print(f"Model saved at: {SOIL_MODEL_PATH}")

# Save class names sorted by index
class_names = [cls for cls, idx in sorted(soil_types.items(), key=lambda x: x[1])]
with open(SOIL_CLASSES_PATH, "wb") as f:
    pickle.dump(class_names, f)
print("Soil class list saved for inference:", SOIL_CLASSES_PATH)
