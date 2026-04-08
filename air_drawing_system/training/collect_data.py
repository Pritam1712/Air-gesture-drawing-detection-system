import cv2
import mediapipe as mp
import csv
import os

gesture = input("Enter gesture name (circle/square/triangle/arrow/zigzag): ")

folder = f"../dataset/self/{gesture}"
os.makedirs(folder, exist_ok=True)

sample = len(os.listdir(folder)) + 1
filename = f"{folder}/{gesture}_{sample}.csv"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

cap = cv2.VideoCapture(0)

trajectory = []
record = False

while True:

    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            h, w, c = frame.shape
            finger = hand.landmark[8]

            x = int(finger.x * w)
            y = int(finger.y * h)

            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            if record:
                trajectory.append([x, y])

    cv2.putText(frame, "S=start E=end Q=quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0),2)

    cv2.imshow("Collector", frame)

    key = cv2.waitKey(1)

    if key == ord('s'):
        record = True
        trajectory = []

    if key == ord('e'):
        record = False

        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["x", "y"])
            writer.writerows(trajectory)

        print("Saved:", filename)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()