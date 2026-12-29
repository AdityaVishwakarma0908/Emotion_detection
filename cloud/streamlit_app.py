import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

register_heif_opener()
LABELS = ["angry", "happy", "neutral", "sad", "surprised"]

@st.cache_resource  # load the model once, not on every click
def load():
    path = hf_hub_download("AdiiVishh/emotion-detection", "model.keras")
    model = tf.keras.models.load_model(path, compile=False)
    finder = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return model, finder

model, finder = load()
st.title("How do you look?")
photo = st.camera_input("Take a photo")
upload = st.file_uploader("Or choose a photo", type=["jpg", "jpeg", "png", "heic"])
source = upload or photo

if source:
    try:
        img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    except UnidentifiedImageError:
        st.error("That photo can’t be read. Try a JPG or PNG.")
        st.stop()
    img.thumbnail((1000, 1000))
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    faces = finder.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
    if len(faces):
        x, y, w, h = [int(v) for v in max(faces, key=lambda f: f[2] * f[3])]
        img = img.crop((x, y, x + w, y + h))
    else:
        st.warning("No face found, so the whole photo was used.")
    small = img.resize((48, 48), Image.Resampling.NEAREST)
    probs = model.predict(np.array(small, dtype="float32")[None] / 255.0, verbose=0)[0]
    st.image(small, width=144, caption="What the model saw")
    st.header(LABELS[int(np.argmax(probs))].capitalize())
    for name, p in zip(LABELS, probs):
        st.progress(float(p), text=f"{name}: {p:.0%}")