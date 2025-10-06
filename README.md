# Real-Time Face Detection Stream (Flask + OpenCV)

A lightweight Flask web application that performs **real-time face detection** using **OpenCV** and streams the processed video feed through a browser interface.

Built and tested on **Windows Subsystem for Linux (WSL)**.

---

##  Features

- Real-time face detection using OpenCV's Haar cascades (or DNN models)
- Live video streaming over HTTP using Flask
- Easy-to-run Python script — no GUI dependency (works in WSL)
- Modular design for integrating further computer vision processing

---

## Tech Stack

- **Python 3.10+**
- **Flask** – web framework for hosting the stream
- **OpenCV** – image capture and face detection
- **WSL** – Linux environment on Windows for running the app
- **HTML / Jinja2** – simple frontend for viewing the live feed

---

##  Setup Instructions b4 running main.py
On WSL or Linux
```bash
git clone https://github.com/debo1992/flask_api.git
cd flask_api
python3 -m venv ~/venvs/flask_env
pip install -r requirements.txt
```

If WSL then on the windows system run windows_webcam.py
```
python3 windows_webcam.py
```


To Download the YOLOv8 face detector
```
wget https://huggingface.co/deepghs/yolo-face/resolve/main/yolov8n-face/model.pt -O yolov8n-face.pt
```


