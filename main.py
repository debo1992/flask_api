### Integrate HTML with Flask
### HTTP get and post methods
from flask import Flask, Response, url_for, redirect, render_template, request, render_template_string
import cv2
import time

app = Flask(__name__)




cap = cv2.VideoCapture("http://192.168.1.100:8080/video_feed")

def get_yolomodel():
    try:
        from ultralytics import YOLO
        yolo_model = YOLO("yolov8n-face.pt")
        try:
            yolo_model.to("cpu")
        except Exception:
            pass
    except Exception as e:
        print("Ultralytics YOLO not available:", e)
        yolo_model = None
    return yolo_model

def detect_with_yolo(frame, conf=0.25):
    """Run YOLOv8 inference and draw boxes."""
    yolo_model = get_yolomodel()
    if yolo_model is None:
        cv2.putText(frame, "YOLO model not available", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        return frame

    # YOLO expects BGR images (we pass OpenCV frame directly)
    # run model - return single Results object
    results = yolo_model(frame, imgsz=640, conf=conf)[0]

    # results.boxes contains boxes; get xyxy, cls, conf
    for box in results.boxes:
        # xyxy can be tensor; convert to ints
        xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], "cpu") else box.xyxy[0].numpy()
        x1, y1, x2, y2 = map(int, xyxy)
        cls = int(box.cls[0]) if hasattr(box.cls, "__len__") else int(box.cls)
        conf_score = float(box.conf[0]) if hasattr(box.conf, "__len__") else float(box.conf)
        label = f"Face {conf_score:.2f}"
        # draw
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(frame, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,165,255), 1)
    return frame

def generate_frames():
    while True:
        success, frame = cap.read()
       
        if not success:
            break
        else:
            out_frame = detect_with_yolo(frame)
            detector = cv2.CascadeClassifier('HaarCascade/haarcascade_frontalface_default.xml')
            eye_detect = cv2.CascadeClassifier('HaarCascade/haarcascade_eye.xml')
            img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces, rejectLevels, levelWeights = detector.detectMultiScale3( img_gray,
                                scaleFactor=1.1, minNeighbors=5, outputRejectLevels=True)
            for (x, y, w, h), weight in zip(faces, levelWeights):
                if weight > 1.2:  # Adjust threshold
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)
                    roi_face = frame[y:y+h, x:x+w]
                    roi_face_gray = img_gray[y:y+h, x:x+w]
                    eyes, _, _ = eye_detect.detectMultiScale3( roi_face_gray,
                                scaleFactor=1.1, minNeighbors=3, outputRejectLevels=True)
                    for ex, ey, ew, eh in eyes:
                        if weight > 1.2:
                            cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (0, 255, 0), 2)
                       



            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return redirect(url_for('video_feed'))

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
