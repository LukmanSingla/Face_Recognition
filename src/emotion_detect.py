import cv2
import numpy as np
import os
from keras.models import load_model

# Load your trained emotion model
model = load_model("models/emotion_model.h5")

# Load OpenCV face detector (built-in path)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Emotion labels — make sure this order matches your training LabelBinarizer output
emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Create folder to save predictions
output_folder = "predictions"
os.makedirs(output_folder, exist_ok=True)

# Folder containing test images
test_folder = "test_images"
if not os.path.exists(test_folder):
    print("Create a folder 'test_images/' and put images in it.")
    exit()

for img_name in os.listdir(test_folder):
    img_path = os.path.join(test_folder, img_name)
    img = cv2.imread(img_path)
    if img is None:
        print("Skipping invalid:", img_name)
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    print(f"{img_name} → Faces detected:", len(faces))

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48,48))
        face = face.astype("float32") / 255.0
        face = face.reshape(1, 48, 48, 1)

        preds = model.predict(face)
        label = emotions[np.argmax(preds)]
        confidence = round(float(np.max(preds)) * 100, 2)

        # Draw results on image
        cv2.rectangle(img, (x, y), (x+w, y+h), 1)
        cv2.putText(img, f"{label} {confidence}%", (x, y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 1)

    # Save the output image even if no faces were found (for logging/debugging)
    save_path = os.path.join(output_folder, img_name)
    cv2.imwrite(save_path, img)

    cv2.imshow("Prediction", img)
    cv2.waitKey(300)  # 300 ms preview per image

cv2.destroyAllWindows()
print("All predictions saved in 'predictions/' folder.")
