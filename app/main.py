import cv2
import mediapipe as mp
import torch
import torch.nn as nn
import pyttsx3
import numpy as np
from collections import deque, Counter

# ------------------ TTS Engine ------------------
engine = pyttsx3.init()
def speak(text):
    engine.say(text)
    engine.runAndWait()

# ------------------ Mediapipe Hands ------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ------------------ Dummy Model (Replace with your trained model) ------------------
class SimpleASLModel(nn.Module):
    def __init__(self, num_classes=26):
        super(SimpleASLModel, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(21*3, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.fc(x)

model = SimpleASLModel()
# model.load_state_dict(torch.load("asl_model.pth"))  # Uncomment for your trained model
model.eval()

# ASL labels (A-Z)
labels = [chr(i) for i in range(65, 91)]

# ------------------ Prediction Smoothing ------------------
# Keep last N predictions and choose the most frequent one
prediction_queue = deque(maxlen=15)
current_word = ""
sentence = ""

# ------------------ Video Capture ------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Extract landmarks
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            landmarks = torch.tensor(landmarks).float().unsqueeze(0)

            # Predict
            with torch.no_grad():
                output = model(landmarks)
                pred_index = torch.argmax(output, dim=1).item()
                prediction_queue.append(labels[pred_index])

            # Smooth prediction
            most_common = Counter(prediction_queue).most_common(1)[0][0]

            # Add new letter to word if it's different from last
            if len(current_word) == 0 or most_common != current_word[-1]:
                current_word += most_common
                speak(most_common)  # Optional: Speak each letter
    else:
        # If no hand detected, consider word finished
        if current_word:
            sentence += current_word + " "
            speak(current_word)  # Speak the full word
            current_word = ""
            prediction_queue.clear()

    # Display words and sentence
    cv2.putText(frame, f'Current Word: {current_word}', (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f'Sentence: {sentence}', (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Sign Language Recognition", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # Press ESC to exit
        break

cap.release()
cv2.destroyAllWindows()





