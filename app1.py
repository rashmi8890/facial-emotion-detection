# app.py
import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model  # type: ignore
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input  # type: ignore

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Emotion Detector", layout="wide")

st.title("😊 Real-Time Emotion Detection")
st.write("Click **Start Camera** to begin live emotion detection.")

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_emotion_model():
    return load_model("model/emotion_model.keras")

model = load_emotion_model()

# Labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =========================
# SIDEBAR
# =========================
st.sidebar.header("Settings")
confidence_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0,
    max_value=100,
    value=60
)

run = st.checkbox("Start Camera")

FRAME_WINDOW = st.image([])

# =========================
# CAMERA
# =========================
camera = cv2.VideoCapture(0)

last_emotion = ""

while run:
    ret, frame = camera.read()

    if not ret:
        st.error("Failed to access webcam")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    if len(faces) == 0:
        cv2.putText(
            frame,
            "No Face Detected",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        # Preprocess
        face = cv2.resize(face, (96, 96))
        face = preprocess_input(face)
        face = np.expand_dims(face, axis=0)

        # Predict
        prediction = model.predict(face, verbose=0)

        emotion_index = np.argmax(prediction)
        emotion = emotion_labels[emotion_index]
        confidence = np.max(prediction) * 100

        # Stability logic
        if confidence > confidence_threshold:
            last_emotion = emotion

        display_emotion = last_emotion if last_emotion else emotion

        # Draw box
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"{display_emotion}: {confidence:.2f}%",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # Convert BGR to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    FRAME_WINDOW.image(frame)

camera.release()