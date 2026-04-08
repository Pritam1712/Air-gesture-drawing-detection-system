import os
import numpy as np
import pandas as pd
import pickle

from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

DATASET = "../dataset/self"
MAX_POINTS = 50

X = []
y = []

print("Loading dataset...")

for gesture in os.listdir(DATASET):

    gesture_folder = os.path.join(DATASET, gesture)

    if not os.path.isdir(gesture_folder):
        continue

    for file in os.listdir(gesture_folder):

        if not file.endswith(".csv"):
            continue

        file_path = os.path.join(gesture_folder, file)

        df = pd.read_csv(file_path)

        if len(df) < 5:
            continue

        points = df.values.astype("float32")

        # ----- NORMALIZATION -----
        x = points[:,0]
        y_coord = points[:,1]

        x = (x - np.mean(x)) / (np.std(x) + 1e-5)
        y_coord = (y_coord - np.mean(y_coord)) / (np.std(y_coord) + 1e-5)

        normalized_points = np.stack([x, y_coord], axis=1)

        X.append(normalized_points)
        y.append(gesture)

print("Total samples:", len(X))


# Padding sequences
X = pad_sequences(
    X,
    maxlen=MAX_POINTS,
    dtype="float32",
    padding="post",
    truncating="post"
)

X = np.array(X)


# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

num_classes = len(label_encoder.classes_)

y_categorical = to_categorical(y_encoded, num_classes)


# Save label encoder
os.makedirs("../models", exist_ok=True)

pickle.dump(label_encoder, open("../models/label_encoder.pkl", "wb"))


# LSTM Model
model = Sequential([
    Input(shape=(MAX_POINTS, 2)),

    LSTM(64, return_sequences=True),

    Dropout(0.3),

    LSTM(32),

    Dense(32, activation="relu"),

    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nTraining LSTM model...")

model.fit(
    X,
    y_categorical,
    epochs=40,
    batch_size=8,
    validation_split=0.2,
    shuffle=True
)

# Save model
model.save("../models/lstm_model.keras")

print("\nModel saved to models/lstm_model.keras")