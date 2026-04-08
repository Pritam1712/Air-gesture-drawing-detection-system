import cv2
import mediapipe as mp
import pickle
import numpy as np

from utils.features import extract_features

# Load trained SVM model
model = pickle.load(open("../models/svm_model.pkl", "rb"))

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

trajectory = []
record = False
prediction_text = ""

# Colors
BG_PANEL = (40, 40, 40)
GREEN = (0, 255, 120)
BLUE = (255, 120, 0)
YELLOW = (0, 255, 255)
RED = (0, 80, 255)
WHITE = (255, 255, 255)
CYAN = (255, 255, 0)


# UI panel
def draw_panel(frame):

    overlay = frame.copy()

    cv2.rectangle(overlay, (0, 0), (640, 90), BG_PANEL, -1)

    alpha = 0.6
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    cv2.putText(frame, "AIR DRAWING GESTURE RECOGNITION",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                CYAN,
                2)

    cv2.putText(frame,
                "S:Start   E:Predict   C:Clear   Q:Quit",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                WHITE,
                1)


def draw_prediction(frame, text):

    cv2.rectangle(frame, (10, 420), (350, 470), (30, 30, 30), -1)

    cv2.putText(frame,
                f"Prediction: {text}",
                (20, 455),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                YELLOW,
                2)


while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            h, w, c = frame.shape
            finger = hand.landmark[8]

            x = int(finger.x * w)
            y = int(finger.y * h)

            cv2.circle(frame, (x, y), 10, GREEN, -1)

            if record:
                trajectory.append([x, y])

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=CYAN, thickness=2),
                mp_draw.DrawingSpec(color=BLUE, thickness=2)
            )

    # Draw colorful trajectory
    for i in range(1, len(trajectory)):

        color = (
            int(255 * (i / len(trajectory))),
            50,
            int(255 * (1 - i / len(trajectory)))
        )

        cv2.line(frame,
                 tuple(trajectory[i - 1]),
                 tuple(trajectory[i]),
                 color,
                 3)

    draw_panel(frame)
    draw_prediction(frame, prediction_text)

    # Recording indicator
    if record:
        cv2.putText(frame,
                    "● Recording",
                    (480, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    RED,
                    2)

    cv2.imshow("Air Drawing Gesture Recognition", frame)

    key = cv2.waitKey(1)

    # Start recording
    if key == ord("s"):

        record = True
        trajectory = []
        prediction_text = ""

    # Predict
    if key == ord("e"):

        record = False

        if len(trajectory) > 10:

            features = extract_features(trajectory)
            features = np.array(features).reshape(1, -1)

            prediction = model.predict(features)[0]

            if hasattr(model, "predict_proba"):
                confidence = np.max(model.predict_proba(features))
                prediction_text = f"{prediction} ({confidence:.2f})"
            else:
                prediction_text = prediction

            print("Gesture detected:", prediction)

        else:
            prediction_text = "Too short gesture"

    # Clear
    if key == ord("c"):

        trajectory = []
        prediction_text = ""

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()