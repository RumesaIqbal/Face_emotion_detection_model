import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque

# =========================
# Load trained model
# =========================
model = load_model("final_emotion_model.keras")

# ⚠️ Must match training label order exactly
emotion_labels = [
    'Angry', 'Disgust', 'Fear',
    'Happy', 'Neutral', 'Sad', 'Surprise'
]

# =========================
# Face detector
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =========================
# Webcam
# =========================
cap = cv2.VideoCapture(0)

# Prediction smoothing buffer
prediction_queue = deque(maxlen=7)

# Confidence threshold (for weak emotions)
CONF_THRESHOLD = 0.30

# Emotion boost factors to counter dataset bias
# Order: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise
BOOST = np.array([1.1, 1.4, 1.2, 1.0, 1.0, 1.2, 1.0])

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:

        # =========================
        # Improved face cropping
        # =========================
        pad = int(0.15 * w)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(gray.shape[1], x + w + pad)
        y2 = min(gray.shape[0], y + h + pad)

        face_img = gray[y1:y2, x1:x2]

        # =========================
        # Preprocessing (match training)
        # =========================
        face_img = cv2.resize(face_img, (48, 48))
        face_img = face_img.astype("float32") / 255.0
        face_img = np.expand_dims(face_img, axis=-1)
        face_img = np.expand_dims(face_img, axis=0)

        # =========================
        # Prediction
        # =========================
        preds = model.predict(face_img, verbose=0)[0]

        # Boost rare emotions
        preds = preds * BOOST
        preds = preds / np.sum(preds)  # Normalize

        confidence = np.max(preds)
        top2 = preds.argsort()[-2:][::-1]
        main_idx = top2[0]
        second_idx = top2[1]

        # =========================
        # Strict smoothing: ignore Neutral for smoothing
        # =========================
        if emotion_labels[main_idx] != "Neutral":
            prediction_queue.append(main_idx)

        if confidence < CONF_THRESHOLD:
            emotion_text = "Uncertain"
        else:
            # Determine smoothed index
            if len(prediction_queue) == 0:
                smoothed_idx = main_idx
            else:
                smoothed_idx = max(set(prediction_queue), key=prediction_queue.count)

            # Display logic: Neutral only if both top predictions are Neutral
            if emotion_labels[smoothed_idx] == "Neutral" and emotion_labels[second_idx] == "Neutral":
                emotion_text = "Neutral"
            else:
                emotion_text = emotion_labels[smoothed_idx]

        # =========================
        # Draw results
        # =========================
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(
            frame,
            f"{emotion_text} ({confidence:.2f})",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
