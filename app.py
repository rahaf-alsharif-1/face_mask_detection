
import os
import time
import threading
from queue import Queue, Empty

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    RTCConfiguration
)

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None


# 1. Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROTOTXT = os.path.join(
    BASE_DIR, "face_detector", "deploy.prototxt"
)

WEIGHTS = os.path.join(
    BASE_DIR, "face_detector",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

MODEL_PATH = os.path.join(BASE_DIR, "mask_detector.keras")

CONFIDENCE_LIMIT = 0.5
ALERT_COOLDOWN = 8
CONFIRM_FRAMES = 3

ALERT_MESSAGE = (
    "Attention. Please wear a mask before entering."
)


# 2. Load models once
@st.cache_resource
def load_models():
    face_detector = cv2.dnn.readNetFromCaffe(
        PROTOTXT, WEIGHTS
    )

    mask_model = load_model(MODEL_PATH)

    return face_detector, mask_model


# 3. Voice alert
class VoiceAlert:

    def __init__(self):
        self.messages = Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.enabled = pyttsx3 is not None

        self.thread = None

        if self.enabled:
            self.thread = threading.Thread(
                target=self._speak,
                daemon=True
            )
            self.thread.start()

    def _speak(self):
        try:
            engine = pyttsx3.init()

            while not self.stop_event.is_set():

                try:
                    message = self.messages.get(timeout=0.5)

                except Empty:
                    continue

                if self.stop_event.is_set():
                    break

                engine.say(message)
                engine.runAndWait()

            engine.stop()

        except Exception as error:
            print("Voice alert error:", error)

    def play(self):
        if self.enabled and not self.stop_event.is_set():
            if self.messages.empty():
                self.messages.put_nowait(ALERT_MESSAGE)

    def stop(self):
        self.stop_event.set()

        if self.thread is not None:
            self.thread.join(timeout=3)


# 4. Face detection and mask classification
def detect_masks(frame, face_detector, mask_model):

    height, width = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    face_detector.setInput(blob)
    detections = face_detector.forward()

    faces = []
    boxes = []

    # Detect all faces
    for i in range(detections.shape[2]):

        confidence = detections[0, 0, i, 2]

        if confidence < CONFIDENCE_LIMIT:
            continue

        box = (
            detections[0, 0, i, 3:7]
            * np.array([width, height, width, height])
        ).astype("int")

        x1, y1, x2, y2 = box

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width - 1, x2)
        y2 = min(height - 1, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            continue

        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224))
        face = img_to_array(face)
        face = preprocess_input(face)

        faces.append(face)
        boxes.append((x1, y1, x2, y2))

    with_mask = 0
    without_mask = 0

    # Classify all detected faces
    if faces:

        predictions = mask_model.predict(
            np.array(faces, dtype="float32"),
            verbose=0
        )

        for box, prediction in zip(boxes, predictions):

            mask, no_mask = prediction

            if mask > no_mask:
                label = "Mask"
                color = (0, 255, 0)
                with_mask += 1

            else:
                label = "No Mask"
                color = (0, 0, 255)
                without_mask += 1

            x1, y1, x2, y2 = box
            confidence = max(mask, no_mask) * 100

            cv2.rectangle(
                frame, (x1, y1), (x2, y2), color, 2
            )

            cv2.putText(
                frame,
                f"{label}: {confidence:.1f}%",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    return frame, with_mask, without_mask


# 5. Live camera processor
class ICUCamera(VideoProcessorBase):

    def __init__(self):

        self.face_detector, self.mask_model = load_models()

        self.voice = VoiceAlert()

        self.no_mask_frames = 0
        self.last_alert = 0

    def recv(self, video_frame):

        frame = video_frame.to_ndarray(format="bgr24")

        # Mirror the live camera
        frame = cv2.flip(frame, 1)

        frame, masked, unmasked = detect_masks(
            frame,
            self.face_detector,
            self.mask_model
        )

        total = masked + unmasked

        # Confirm violation across consecutive frames
        if unmasked > 0:
            self.no_mask_frames += 1
        else:
            self.no_mask_frames = 0

        # Play voice alert with cooldown
        if self.no_mask_frames >= CONFIRM_FRAMES:

            if time.time() - self.last_alert >= ALERT_COOLDOWN:
                self.voice.play()
                self.last_alert = time.time()

        # Display people counts
        cv2.putText(
            frame,
            f"People: {total} | Mask: {masked} | No Mask: {unmasked}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # Display security warning
        if unmasked > 0:

            message = (
                f"SECURITY ALERT: {unmasked} person(s) without a mask!"
            )

            cv2.rectangle(
                frame,
                (0, 45),
                (frame.shape[1], 85),
                (0, 0, 180),
                -1
            )

            cv2.putText(
                frame,
                message,
                (10, 73),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

        elif total == 0:

            cv2.putText(
                frame,
                "Waiting for visitors...",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                "No mask violation detected",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

        return av.VideoFrame.from_ndarray(
            frame,
            format="bgr24"
        )

    # Release voice resources when the camera session ends
    def on_ended(self):
        self.voice.stop()


# 6. Streamlit interface
st.set_page_config(
    page_title="Smart Entrance Monitoring",
    page_icon="",
    layout="centered"
)

st.title("Smart Entrance Monitoring")

st.write(
    "Real-time face mask monitoring system "
    "with security alerts."
)

# Check required files
if not all(os.path.exists(path) for path in [
    PROTOTXT, WEIGHTS, MODEL_PATH
]):

    st.error("Required model files are missing.")
    st.stop()

# Load models
try:
    load_models()

except Exception as error:
    st.error(f"Model loading error: {error}")
    st.stop()

if pyttsx3 is None:
    st.warning(
        "Voice alerts are unavailable. "
        "Please install pyttsx3."
    )

st.info(
    "Start the camera to monitor the entrance. "
    "A security warning and voice alert will appear "
    "when someone is detected without a mask."
)
# Live camera
webrtc_streamer(
    key="icu-entrance-camera",
    video_processor_factory=ICUCamera,

    media_stream_constraints={
        "video": {
            "width": {"ideal": 640},
            "height": {"ideal": 480},
            "frameRate": {"ideal": 15, "max": 20}
        },
        "audio": False
    },

    async_processing=True,

    rtc_configuration=RTCConfiguration({
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    })
)

st.caption(
    "This system provides monitoring and alerts only. "
    "It does not control the entrance door."
)
