"""
Real-Time Facial Emotion Detection via Webcam
-----------------------------------------------
Run this as a standalone script (NOT inside Jupyter) so cv2.imshow works properly:

    python webcam_emotion_detector.py

Press 'q' in the video window to quit.
"""

import os
import cv2
import numpy as np
import tensorflow as tf

# ==========================================
# CONFIG
# ==========================================
MODEL_PATH_PRIMARY = 'best_emotion_model_v2.keras'
MODEL_PATH_FALLBACK = 'best_emotion_model.keras'

# Labels MUST be in the same order the model was trained on
# (alphabetical order, matching Keras ImageDataGenerator's default class_indices)
EMOTION_LABELS = ['Angry', 'Happy', 'Neutral', 'Sad', 'Surprised']

TARGET_SIZE = (48, 48)         # must match training TARGET_SIZE
CAMERA_INDEX = 0                # change to 1, 2... if you have multiple cameras
DETECTION_SCALE_FACTOR = 1.3
DETECTION_MIN_NEIGHBORS = 5
DETECTION_MIN_SIZE = (30, 30)


def load_emotion_model():
    """Load the trained Keras model, trying the primary path then a fallback."""
    if os.path.exists(MODEL_PATH_PRIMARY):
        path = MODEL_PATH_PRIMARY
    elif os.path.exists(MODEL_PATH_FALLBACK):
        path = MODEL_PATH_FALLBACK
    else:
        raise FileNotFoundError(
            f"Could not find '{MODEL_PATH_PRIMARY}' or '{MODEL_PATH_FALLBACK}'. "
            "Make sure the trained model file is in the same folder as this script, "
            "or update MODEL_PATH_PRIMARY above."
        )

    print(f"Loading model from '{path}'...")
    model = tf.keras.models.load_model(path)
    print("Model loaded successfully!")
    return model


def main():
    model = load_emotion_model()

    # Load OpenCV's built-in pretrained face detection classifier
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar cascade face detector.")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: Could not open webcam. Try changing CAMERA_INDEX.")
        return

    print("\nStarting live emotion detection... Press 'q' on the video window to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from webcam.")
            break

        frame = cv2.flip(frame, 1)

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=DETECTION_SCALE_FACTOR,
            minNeighbors=DETECTION_MIN_NEIGHBORS,
            minSize=DETECTION_MIN_SIZE
        )

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            face_roi = frame[y:y + h, x:x + w]

            # Guard against empty ROI at frame edges
            if face_roi.size == 0:
                continue

            # Convert OpenCV's BGR format to RGB (model was trained on RGB images)
            face_roi_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)

            resized_face = cv2.resize(face_roi_rgb, TARGET_SIZE)
            normalized_face = resized_face / 255.0
            input_face = np.expand_dims(normalized_face, axis=0)

            predictions = model.predict(input_face, verbose=0)
            max_index = np.argmax(predictions[0])
            predicted_emotion = EMOTION_LABELS[max_index]
            confidence = predictions[0][max_index] * 100

            label_text = f"{predicted_emotion}: {confidence:.1f}%"

            cv2.putText(
                frame,
                label_text,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.imshow('Real-Time Facial Emotion Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()