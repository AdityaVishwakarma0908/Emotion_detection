# Emotion Detection from Face Photos

A deep learning app that reads a face photo and predicts one of five emotions: **angry, happy, neutral, sad or surprised**.

**Live demo:** https://YOUR-APP.streamlit.app
**Model:** https://huggingface.co/AdiiVishh/emotion-detection

> The demo may be asleep if nobody has used it recently. Click the wake-up button and wait a moment.

## Features

- Take a photo with your camera or upload one (JPG, PNG or HEIC)
- Automatic face detection and cropping
- Confidence score for every emotion
- Preview of the exact image the model receives
- REST API packaged with Docker

## How it works

1. OpenCV finds the largest face in the photo and crops it. If no face is found, the whole photo is used.
2. The image is resized to 48×48 RGB and scaled to the range 0–1.
3. A convolutional neural network built with TensorFlow/Keras returns five probabilities.

## Tech stack

TensorFlow / Keras, OpenCV, Streamlit, FastAPI, Docker, Hugging Face Hub

## Project structure

| Path | Contents |
|---|---|
| `main.ipynb` | Training the CNN |
| `pre_trained_FT.ipynb` | Transfer learning and fine-tuning experiments |
| `cv_test.py` | Webcam test script |
| `cloud/` | Streamlit app (the live demo) |
| `deploy/` | FastAPI app and Dockerfile |

## Run it yourself

```bash
git clone https://github.com/AdityaVishwakarma0908/Emotion_detection.git
cd Emotion_detection
```

### Streamlit app (Python 3.12)

```bash
pip install -r cloud/requirements.txt
streamlit run cloud/streamlit_app.py
```

The model is downloaded from Hugging Face on first run.

### Docker API

```bash
docker build -t emotion-api ./deploy
docker run -p 8000:8000 emotion-api
```

- Camera page: http://localhost:8000/camera
- API docs: http://localhost:8000/docs

## Limitations

- Predictions can be wrong, especially in poor light, at an angle or with a covered face.
- Only five emotions are supported, and a facial expression does not show how someone really feels.
- This is a learning project and is not meant for decisions about people.

## Author

**Aditya Vishwakarma** ([GitHub](https://github.com/AdityaVishwakarma0908))