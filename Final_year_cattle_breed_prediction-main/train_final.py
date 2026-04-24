import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from sklearn.utils.class_weight import compute_class_weight
import numpy as np


# -------------------- PATHS --------------------
DATA_DIR = r"C:\Users\manis\Desktop\breed_class\CLEAN_DATASET_150_MOBILENETV2"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32


# -------------------- DATA AUGMENTATION (Balanced) --------------------
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.15,
    height_shift_range=0.15,
    brightness_range=[0.8, 1.2],
    shear_range=0.1,
    horizontal_flip=True,
    vertical_flip=False,   # ✅ IMPORTANT
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)


# -------------------- LOAD TRAINING & VALIDATION DATA --------------------
train_data = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_data = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# -------------------- SAVE CLASS NAMES --------------------
class_names = list(train_data.class_indices.keys())

print("\n📌 Class Order Used in Training:")
print(class_names)

with open("class_names.txt", "w") as f:
    for cls in class_names:
        f.write(cls + "\n")


# -------------------- CLASS WEIGHTS --------------------
classes = np.unique(train_data.classes)
weights = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=train_data.classes
)
class_weights = dict(zip(classes, weights))
print("\n📌 Class Weights:", class_weights)


# -------------------- MODEL SETUP --------------------
base_model = MobileNetV2(
    include_top=False,
    input_shape=(224, 224, 3),
    weights='imagenet'
)

base_model.trainable = False  # ✅ Stage 1 freeze

x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.4)(x)
output = Dense(train_data.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(1e-3),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)


# -------------------- CALLBACKS --------------------
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-6, verbose=1),
    ModelCheckpoint("best_mobilenetv2.keras", monitor="val_accuracy", save_best_only=True, verbose=1)
]


# -------------------- STAGE 1 TRAINING --------------------
print("\n🔥 Stage 1 Training (base frozen)...\n")

model.fit(
    train_data,
    validation_data=val_data,
    epochs=12,
    callbacks=callbacks,
    class_weight=class_weights
)


# -------------------- STAGE 2 FINE TUNING --------------------
print("\n🔥 Stage 2 Fine-Tuning (unfreeze last layers only)...\n")

base_model.trainable = True

# ✅ unfreeze only last 40 layers (best)
for layer in base_model.layers[:-40]:
    layer.trainable = False

model.compile(
    optimizer=Adam(1e-5),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=['accuracy']
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    callbacks=callbacks,
    class_weight=class_weights
)


# -------------------- SAVE FINAL MODEL --------------------
model.save("Final_MobileNetV2_Cattle_buffalo_Breed.keras")
print("\n🎉 Training Completed Successfully!")
print("✔ Model saved as: Final_MobileNetV2_Cattle_Breed.keras")
