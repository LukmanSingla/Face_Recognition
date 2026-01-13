import numpy as np
import cv2
import os
from sklearn.preprocessing import LabelBinarizer
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten, BatchNormalization
from keras.optimizers import Adam

# Paths
train_dir = "data/train"
test_dir  = "data/test"

# Load images
def load_images(folder):
    images, labels = [], []
    for emotion in os.listdir(folder):
        path = os.path.join(folder, emotion)
        if not os.path.isdir(path):
            continue
        for file in os.listdir(path):
            img = cv2.imread(os.path.join(path, file))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.resize(img, (48, 48))
            images.append(img)
            labels.append(emotion)
    return images, labels

train_images, train_labels = load_images(train_dir)
test_images, test_labels   = load_images(test_dir)

X_train = np.array(train_images, dtype="float32") / 255.0
X_test  = np.array(test_images, dtype="float32") / 255.0

# Encode labels
lb = LabelBinarizer()
y_train = lb.fit_transform(train_labels)
y_test  = lb.transform(test_labels)

# Reshape for CNN
X_train = X_train.reshape(-1, 48, 48, 1)
X_test  = X_test.reshape(-1, 48, 48, 1)

# Build CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Flatten(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

model.compile( 
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
history = model.fit(
    X_train, y_train,
    epochs=25,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# Save model
model.save("models/emotion_model.h5")
print("Model saved!")

# Plot training graphs
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Accuracy Graph")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.show()

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Loss Graph")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.show()

print("Emotion classes:", lb.classes_)
