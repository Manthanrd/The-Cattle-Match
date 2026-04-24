import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import confusion_matrix


# =========================
# ENTER BREED NAME HERE
# =========================
TARGET_BREED = input("Enter breed name: ")


# =========================
# PATHS
# =========================
DATA_DIR = r"C:\Users\manis\Desktop\Breed_Flask_Project\CLEAN_DATASET_150_MOBILENETV2"

MODEL_PATH = r"C:\Users\manis\Desktop\Breed_Flask_Project\model\Final_MobileNetV2_Cattle_buffalo_Breed.keras"


# =========================
# LOAD CLASS NAMES
# =========================
with open("class_names.txt") as f:
    CLASS_NAMES = [line.strip() for line in f.readlines()]


if TARGET_BREED not in CLASS_NAMES:
    print("Breed not found in dataset")
    exit()


breed_index = CLASS_NAMES.index(TARGET_BREED)


# =========================
# LOAD VALIDATION DATA
# =========================
val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

val_data = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)


# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model(MODEL_PATH)


# =========================
# PREDICTIONS
# =========================
predictions = model.predict(val_data)

y_pred = np.argmax(predictions, axis=1)

y_true = val_data.classes


# =========================
# BINARY CONVERSION
# =========================
y_true_binary = (y_true == breed_index).astype(int)

y_pred_binary = (y_pred == breed_index).astype(int)


# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_true_binary, y_pred_binary)

TN, FP, FN, TP = cm.ravel()


# =========================
# PROFESSIONAL MATRIX PLOT
# =========================
labels = np.array([
    [f"TN\n{TN}", f"FP\n{FP}"],
    [f"FN\n{FN}", f"TP\n{TP}"]
])

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=labels,
    fmt="",
    cmap="Blues",
    xticklabels=["Predicted Not " + TARGET_BREED,
                 "Predicted " + TARGET_BREED],
    yticklabels=["Actual Not " + TARGET_BREED,
                 "Actual " + TARGET_BREED]
)

plt.title(f"Binary Confusion Matrix for {TARGET_BREED}", fontsize=14)

plt.xlabel("Predicted Label")

plt.ylabel("Actual Label")

plt.tight_layout()

filename = f"{TARGET_BREED}_binary_confusion_matrix.png"

plt.savefig(filename, dpi=400)

plt.show()

print(f"\nConfusion matrix saved as: {filename}")