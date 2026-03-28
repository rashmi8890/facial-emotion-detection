import cv2
import numpy as np
from tensorflow.keras.models import load_model # type: ignore
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input # type: ignore

# ======================
# LOAD MODEL
# ======================

model = load_model("model/emotion_model.keras")

emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# ======================
# LOAD IMAGE
# ======================

img_path = r"C:\Users\dell\OneDrive\Desktop\major\facial-emotion-detection\dataset\test\angry\PrivateTest_1290484.jpg"

img = cv2.imread(img_path)

if img is None:
    print("Error: Image not found")
    exit()

# Resize image for better detection
img = cv2.resize(img, (500, 500))

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ======================
# FACE DETECTION
# ======================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.2,
    minNeighbors=3,
    minSize=(30,30)
)

# ======================
# HANDLE NO FACE CASE
# ======================

if len(faces) == 0:
    print("No face detected → using full image")

    face = cv2.resize(img, (96,96))
    x, y, w, h = 0, 0, 96, 96

else:
    # Take first detected face
    (x, y, w, h) = faces[0]
    face = img[y:y+h, x:x+w]
    face = cv2.resize(face, (96,96))

# ======================
# PREPROCESS
# ======================

face = preprocess_input(face)
face = np.reshape(face, (1,96,96,3))

# ======================
# PREDICTION
# ======================

prediction = model.predict(face)

emotion_index = np.argmax(prediction)
emotion = emotion_labels[emotion_index]
confidence = np.max(prediction) * 100

# ======================
# OUTPUT
# ======================

print(f"Emotion: {emotion}")
print(f"Confidence: {confidence:.2f}%")

# Draw result on image
cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)

text = f"{emotion} ({confidence:.2f}%)"

cv2.putText(img, text, (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

# ======================
# DISPLAY
# ======================

cv2.imshow("Emotion Prediction", img)
cv2.waitKey(0)
cv2.destroyAllWindows()