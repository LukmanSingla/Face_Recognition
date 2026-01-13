# Face Emotion Recognition using CNN

This is a practice computer vision project that detects human emotions
from facial expressions using a Convolutional Neural Network (CNN).

The model is trained from scratch using grayscale face images
and performs emotion prediction on new images using OpenCV face detection.

---

## Emotions Detected
- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

---

## Project Workflow

1. Load and preprocess face images (grayscale, 48x48)
2. Train CNN model using TensorFlow/Keras
3. Save trained model as `.h5`
4. Detect faces in images using Haarcascade
5. Predict emotion and save labeled output images

---

## Project Structure

src/
├── ModelTrain.py # Model training
└── emotion_detection.py # Emotion prediction on images

models/
└── emotion_model.h5 # Trained CNN model

test_images/
└── sample.jpg

predictions/
└── sample_output.jpg

---

## Installation
pip install -r requirements.txt

---

## Training The Model
python src/ModelTrain.py

---

## Running Emotion Detection 
Place images inside test_images/ and run:
  python src/emotion_detection.py
Labeled images will be saved inside predictions/.

---

## Notes
- This is a learning/practice project
- Accuracy depends on dataset quality and size
- Webcam support can be added easily

---

## Author
Lukman Singla

---