# Import the necessary packages
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.utils import img_to_array

import numpy as np
import cv2
import os

# Get the project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Define paths
prototxtPath = os.path.join(
    BASE_DIR, "face_detector", "deploy.prototxt"
)

weightsPath = os.path.join(
    BASE_DIR,
    "face_detector",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

modelPath = os.path.join(BASE_DIR, "mask_detector.keras")

# Check if required files exist
for path in [prototxtPath, weightsPath, modelPath]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")

# Load face detector
print("[INFO] Loading face detector...")

faceNet = cv2.dnn.readNetFromCaffe(
    prototxtPath,
    weightsPath
)

# Load mask detector model
print("[INFO] Loading mask detector model...")

maskNet = load_model(modelPath)

# Function to detect faces and predict masks
def detect_and_predict_mask(frame, faceNet, maskNet):

    (h, w) = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(
        frame,
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    faceNet.setInput(blob)
    detections = faceNet.forward()

    faces = []
    locs = []
    preds = []

    # Loop over detected faces
    for i in range(0, detections.shape[2]):

        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:

            box = detections[0, 0, i, 3:7] * np.array(
                [w, h, w, h]
            )

            (startX, startY, endX, endY) = box.astype("int")

            # Keep coordinates inside the frame
            startX = max(0, startX)
            startY = max(0, startY)
            endX = min(w - 1, endX)
            endY = min(h - 1, endY)

            # Extract face
            face = frame[startY:endY, startX:endX]

            if face.size == 0:
                continue

            # Preprocess face
            face = cv2.cvtColor(
                face,
                cv2.COLOR_BGR2RGB
            )

            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)

            faces.append(face)
            locs.append((startX, startY, endX, endY))

    # Predict masks
    if len(faces) > 0:

        faces = np.array(faces, dtype="float32")

        preds = maskNet.predict(
            faces,
            batch_size=32,
            verbose=0
        )

    return (locs, preds)


# Start video stream
print("[INFO] Starting video stream...")

vs = cv2.VideoCapture(0)

if not vs.isOpened():
    raise RuntimeError(
        "Could not open webcam. Check your camera connection."
    )

WINDOW_NAME = "Face Mask Detection"

try:

    while True:

        # Read frame from webcam
        ret, frame = vs.read()
        frame = cv2.flip(frame, 1)

        if not ret:
            print("[ERROR] Could not read frame.")
            break

        # Resize frame
        new_width = 400
        new_height = int(
            frame.shape[0] * new_width / frame.shape[1]
        )

        frame = cv2.resize(
            frame,
            (new_width, new_height)
        )

        # Detect faces and predict masks
        (locs, preds) = detect_and_predict_mask(
            frame,
            faceNet,
            maskNet
        )

        # Loop over predictions
        for (box, pred) in zip(locs, preds):

            (startX, startY, endX, endY) = box

            (mask, withoutMask) = pred

            # Determine label and color
            label = "Mask" if mask > withoutMask else "No Mask"

            color = (
                (0, 255, 0) if label == "Mask"
                else (0, 0, 255)
            )

            # Add confidence percentage
            label = "{}: {:.2f}%".format(
                label,
                max(mask, withoutMask) * 100
            )

            # Draw label
            cv2.putText(
                frame,
                label,
                (startX, max(20, startY - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                2
            )

            # Draw bounding box
            cv2.rectangle(
                frame,
                (startX, startY),
                (endX, endY),
                color,
                2
            )

        # Display output
        cv2.imshow(WINDOW_NAME, frame)

        # Check keyboard input
        key = cv2.waitKey(1) & 0xFF

        # Exit if Q is pressed
        if key == ord("q"):
            break

        # Exit if the window is closed using X
        if cv2.getWindowProperty(
            WINDOW_NAME,
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break

finally:

    # Release camera
    vs.release()

    # Close all OpenCV windows
    cv2.destroyAllWindows()

    print("[INFO] Video stream stopped.")
