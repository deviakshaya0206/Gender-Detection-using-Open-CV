import os
import cv2
import numpy as np
import joblib
from sklearn.svm import SVC

data = []
labels = []

dataset_path = "dataset"

print("Loading dataset...")

for gender in os.listdir(dataset_path):
    gender_path = os.path.join(dataset_path, gender)

    for person in os.listdir(gender_path):
        person_path = os.path.join(gender_path, person)

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            img = cv2.resize(img, (100, 100))
            data.append(img.flatten())
            labels.append(gender)

data = np.array(data)
labels = np.array(labels)

print("Training model...")

model = SVC(kernel="linear", probability=True)
model.fit(data, labels)

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/model.pkl")

print("Model saved successfully!")