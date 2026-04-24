import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import confusion_matrix, classification_report


# =========================
# DATASET PATH
# =========================
DATA_DIR = r"C:\Users\manis\Desktop\Breed_Flask_Project\CLEAN_DATASET_150_MOBILENETV2"


# =========================
# MODEL PATH
# =========================
MODEL_PATH = r"C:\Users\manis\Desktop\Breed_Flask_Project\model\Final_MobileNetV2_Cattle_buffalo_Breed.keras"


# =========================
# IMAGE SETTINGS
# =========================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32


# =========================
# LOAD VALIDATION DATA
# =========================
val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

val_data = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)


# =========================
# LOAD TRAINED MODEL
# =========================
model = tf.keras.models.load_model(MODEL_PATH)

print("\n✅ Model Loaded Successfully")


# =========================
# EVALUATE MODEL ACCURACY
# =========================
loss, accuracy = model.evaluate(val_data)

print(f"\n🎯 Validation Accuracy: {accuracy*100:.2f}%")


# =========================
# GENERATE PREDICTIONS
# =========================
Y_pred = model.predict(val_data)
y_pred = np.argmax(Y_pred, axis=1)


# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(val_data.classes, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')

plt.savefig("confusion_matrix.png")
plt.show()


# =========================
# CLASSIFICATION REPORT
# =========================
print("\n📊 Classification Report:\n")

print(classification_report(
    val_data.classes,
    y_pred,
    target_names=list(val_data.class_indices.keys())
))


# =========================
# SAVE CLASS LABELS (OPTIONAL)
# =========================
class_labels = list(val_data.class_indices.keys())

with open("class_names_validation.txt", "w") as f:
    for label in class_labels:
        f.write(label + "\n")

print("\n✅ Class labels saved successfully.")