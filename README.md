# CPIT-380 PROJECT (Face Mask Detection)

A real-time system that detects faces from a webcam and classifies each one as **Mask** or **No Mask**.
It uses OpenCV (SSD face detector) and a MobileNetV2 model trained with TensorFlow/Keras (transfer learning), with a Streamlit interface and security alerts.

## Features
- Live detection of multiple faces with a confidence score.
- Counters for people with and without masks.
- Visual security warning and a voice alert when someone is detected without a mask (confirmed over 3 consecutive frames, with an 8-second cooldown).

> The system is for monitoring and alerting only. It does not control any door or access mechanism.

## Requirements
- Python **3.12 or 3.13** (check with `python --version`)
- A webcam and an internet connection for installing the libraries
- Linux only: `sudo apt install espeak-ng` for voice alerts

## Setup instructions

Open the project folder in an IDE (VS Code is preferred) or in a terminal. The trained model is already included, so you can skip the training step.

**1. Check the Python version**
```bash
python --version
```

**2. Create the virtual environment**
```bash
python -m venv venv
```

**3. Activate the virtual environment**

Windows (PowerShell):
```powershell
.\venv\Scripts\Activate.ps1
```
If PowerShell blocks the script, run this first and then activate again:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Windows (CMD):
```bat
venv\Scripts\activate.bat
```

macOS / Linux:
```bash
source venv/bin/activate
```
The terminal line should now start with `(venv)`.

**4. Install the requirements**
```bash
python -m pip install -r requirements.txt
```

**5. (Optional) Train the model**
```bash
python train_mask_detector.py
```
Run it from inside the project folder. It replaces `mask_detector.keras` and `plot.png`. Close the plot window when it appears so the script can finish.

**6. (Optional) Run detection in an OpenCV window**
```bash
python detect_mask_video.py
```
Press `q` to exit.

**7. Run the Streamlit interface**
```bash
python -m streamlit run app.py
```
Open `http://localhost:8501`, click **START**, and allow camera access in the browser. The voice alert plays on the computer running the program.

## Project structure
```
face_mask_detection/
├── app.py                  # Streamlit interface and security alerts
├── detect_mask_video.py    # Live detection in an OpenCV window
├── train_mask_detector.py  # Model training and evaluation
├── mask_detector.keras     # Trained mask classification model
├── face_detector/          # SSD face detector (prototxt + caffemodel)
├── dataset/
│   ├── with_mask/          # 1915 images
│   └── without_mask/       # 1918 images
├── plot.png                # Training accuracy and loss graph
└── requirements.txt
```

## Troubleshooting
| Problem | Solution |
|---|---|
| `py` or `python` is not recognized | Install Python 3.12 or 3.13 from python.org and tick **Add python.exe to PATH**, then reopen the terminal |
| `No matching distribution found` | Check the Python version inside the environment: `python --version` |
| `ModuleNotFoundError` | Activate the virtual environment, then run step 4 again |
| Virtual environment does not work after moving the folder | Delete the `venv` folder and repeat steps 2 to 4 |
| Camera does not start | Close other apps using the camera and allow camera access in the browser |
| No voice alert | Make sure `pyttsx3` is installed (and `espeak-ng` on Linux) |
| `Segmentation fault` after editing the code | Keep the import order in `app.py`: `streamlit_webrtc` before `tensorflow` |
