"""
Facial Emotion Detection — Gradio Web App
==========================================
Supports:
  - Image upload
  - Webcam snapshot
  - Shareable public link (share=True)

Run:
    python gradio_app.py
"""

import os
import cv2
import numpy as np
import tensorflow as tf
import gradio as gr

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_PRIORITY = [
    "best_emotion_model_v2.keras",
    "best_emotion_model_transfer.keras",
    "best_emotion_model.keras",
]

EMOTION_LABELS = ["Angry", "Happy", "Neutral", "Sad", "Surprised"]

EMOTION_EMOJI = {
    "Angry":     "😡",
    "Happy":     "😄",
    "Neutral":   "😐",
    "Sad":       "😢",
    "Surprised": "😲",
}

EMOTION_COLOR = {           # BGR for OpenCV drawing
    "Angry":     (0,   0,   220),
    "Happy":     (0,   200, 50),
    "Neutral":   (180, 180, 180),
    "Sad":       (200, 80,  0),
    "Surprised": (0,   180, 255),
}

TARGET_SIZE = (48, 48)

# ── Load model once at startup ─────────────────────────────────────────────────
def load_model():
    for path in MODEL_PRIORITY:
        if os.path.exists(path):
            print(f"✅ Loading model: {path}")
            return tf.keras.models.load_model(path), path
    raise FileNotFoundError(
        "No trained model found. Expected one of: " + ", ".join(MODEL_PRIORITY)
    )

model, model_path = load_model()

# ── Haar cascade for face detection ───────────────────────────────────────────
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ── Core detection logic ───────────────────────────────────────────────────────
def detect_emotions(image: np.ndarray):
    """
    Takes an RGB numpy array (from Gradio), returns:
        - annotated image (RGB numpy array)
        - results text (markdown)
    """
    if image is None:
        return None, "⚠️ No image provided."

    # Work on a copy for annotation
    annotated = image.copy()

    # Grayscale for face detection
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(30, 30),
    )

    if len(faces) == 0:
        return annotated, "🔍 **No faces detected.** Try a clearer, well-lit image."

    results_md = f"### 🧠 Detected {len(faces)} face(s)\n\n"

    for i, (x, y, w, h) in enumerate(faces, start=1):
        face_roi = image[y : y + h, x : x + w]
        if face_roi.size == 0:
            continue

        resized   = cv2.resize(face_roi, TARGET_SIZE)
        normalized = resized / 255.0
        inp       = np.expand_dims(normalized, axis=0)

        preds     = model.predict(inp, verbose=0)[0]
        top_idx   = int(np.argmax(preds))
        emotion   = EMOTION_LABELS[top_idx]
        confidence = float(preds[top_idx]) * 100

        # Get color in BGR then convert to RGB for drawing
        color_bgr = EMOTION_COLOR[emotion]
        color_rgb = color_bgr[::-1]

        # Draw bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color_rgb, 3)

        # Label background
        label = f"{EMOTION_EMOJI[emotion]} {emotion}: {confidence:.1f}%"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.rectangle(annotated, (x, y - th - baseline - 10), (x + tw + 6, y), color_rgb, -1)
        cv2.putText(
            annotated, label,
            (x + 3, y - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75,
            (255, 255, 255), 2,
        )

        # Build confidence bar (markdown)
        results_md += f"**Face {i}** — {EMOTION_EMOJI[emotion]} **{emotion}** ({confidence:.1f}%)\n\n"
        results_md += "| Emotion | Confidence |\n|---|---|\n"
        for j, (label_name, prob) in enumerate(zip(EMOTION_LABELS, preds)):
            bar = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
            results_md += f"| {EMOTION_EMOJI[label_name]} {label_name} | {bar} {prob*100:.1f}% |\n"
        results_md += "\n---\n\n"

    return annotated, results_md


# ── Gradio UI ──────────────────────────────────────────────────────────────────
CSS = """
#title {
    text-align: center;
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6366f1, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.25rem;
}
#subtitle {
    text-align: center;
    color: #6b7280;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}
.result-box {
    border-radius: 12px !important;
    border: 1px solid #e5e7eb !important;
}
footer { display: none !important; }
"""

with gr.Blocks(css=CSS, title="Emotion Detector") as demo:
    gr.HTML('<div id="title">🎭 Facial Emotion Detector</div>')
    gr.HTML(
        '<div id="subtitle">Upload a photo or use your webcam — '
        f'powered by a custom CNN · model: <code>{os.path.basename(model_path)}</code></div>'
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                sources=["upload", "webcam", "clipboard"],
                type="numpy",
                label="📷 Input (Upload / Webcam / Paste)",
                height=380,
            )
            with gr.Row():
                clear_btn  = gr.ClearButton([input_image], value="🗑️ Clear")
                submit_btn = gr.Button("🔍 Detect Emotion", variant="primary", scale=2)

        with gr.Column(scale=1):
            output_image = gr.Image(
                type="numpy",
                label="🖼️ Annotated Output",
                height=380,
            )
            output_text = gr.Markdown(
                label="📊 Results",
                elem_classes=["result-box"],
                value="Results will appear here after detection.",
            )

    # Examples row
    gr.Examples(
        examples=[],   # no bundled examples to keep it lightweight
        inputs=input_image,
    )

    submit_btn.click(
        fn=detect_emotions,
        inputs=input_image,
        outputs=[output_image, output_text],
    )

    # Also trigger on image change for convenience
    input_image.change(
        fn=detect_emotions,
        inputs=input_image,
        outputs=[output_image, output_text],
    )

    gr.HTML("""
    <div style="text-align:center; margin-top:1rem; color:#9ca3af; font-size:0.8rem;">
        Emotions: 😡 Angry · 😄 Happy · 😐 Neutral · 😢 Sad · 😲 Surprised
    </div>
    """)


if __name__ == "__main__":
    demo.launch(
        share=True,          # ← generates a public gradio.live link
        server_port=7860,
        show_error=True,
        inbrowser=True,      # opens browser automatically
    )
