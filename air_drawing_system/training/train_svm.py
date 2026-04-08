import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from utils.features import extract_features

dataset_path = "../dataset/self"

X = []
y = []

print("Loading dataset...")

for gesture in os.listdir(dataset_path):

    gesture_folder = os.path.join(dataset_path, gesture)

    if not os.path.isdir(gesture_folder):
        continue

    for file in os.listdir(gesture_folder):

        if not file.endswith(".csv"):
            continue

        file_path = os.path.join(gesture_folder, file)

        df = pd.read_csv(file_path)

        # skip empty files
        if len(df) < 5:
            continue

        points = df.values

        features = extract_features(points)

        X.append(features)
        y.append(gesture)


X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))

if len(X) == 0:
    print("Dataset is empty.")
    exit()


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# SVM Pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=10, gamma="scale"))
])


print("\nTraining SVM model...")

model.fit(X_train, y_train)


# Predictions
y_pred = model.predict(X_test)


# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Save model
os.makedirs("../models", exist_ok=True)

model_path = "../models/svm_model.pkl"

pickle.dump(model, open(model_path, "wb"))

print("\nModel saved to:", model_path)