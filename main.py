import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Dataset path
DATASET_PATH = "dataset/Malaria cell images/Malaria cell images/cell_images/cell_images"

images = []
labels = []

# Load images
for category in ["Parasitized", "Uninfected"]:
    folder = os.path.join(DATASET_PATH, category)

    for filename in os.listdir(folder):
        image_path = os.path.join(folder, filename)

        image = cv2.imread(image_path)

        if image is not None:
            image = cv2.resize(image, (64, 64))
            images.append(image.flatten())
            labels.append(category)

# Convert into arrays
X = np.array(images)
y = np.array(labels)

print("Total Images:", len(X))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

os.makedirs("outputs/graphs", exist_ok=True)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.savefig("outputs/confusion_matrix.png")
plt.show()

print("Confusion matrix saved successfully!")