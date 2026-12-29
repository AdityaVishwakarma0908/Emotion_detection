import base64, io, os
import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

register_heif_opener()  # read HEIC phone photos

LABELS = ["angry", "happy", "neutral", "sad", "surprised"]
model = tf.keras.models.load_model("model.keras", compile=False)
finder = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
app = FastAPI(title="Emotion API")

@app.get("/")
def health():
    return {"status": "ok", "version": os.getenv("APP_VERSION")}

@app.get("/camera")
def camera():
    return FileResponse("index.html")

def crop_face(img):
    img.thumbnail((1000, 1000))  # faster face search
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    faces = finder.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
    if len(faces):
        x, y, w, h = [int(v) for v in max(faces, key=lambda f: f[2] * f[3])]
        return img.crop((x, y, x + w, y + h)), True
    return img, False  # no face found (or already a close crop)

@app.post("/predict")
def predict(file: UploadFile = File(...)):
    try:
        img = ImageOps.exif_transpose(Image.open(file.file)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "Unsupported image. Try a JPG or PNG.")
    face, found = crop_face(img)
    small = face.resize((48, 48), Image.Resampling.NEAREST)
    x = np.array(small, dtype="float32")[None] / 255.0
    probs = model.predict(x, verbose=0)[0]
    preview = io.BytesIO()
    small.save(preview, "PNG")
    return {
        "emotion": LABELS[int(np.argmax(probs))],
        "scores": {n: round(float(p), 4) for n, p in zip(LABELS, probs)},
        "face_found": found,
        "model_input": "data:image/png;base64," + base64.b64encode(preview.getvalue()).decode(),
    }
