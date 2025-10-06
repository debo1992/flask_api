### Integrate HTML with Flask
### HTTP get and post methods
from flask import Flask, Response, url_for, redirect, render_template, request, render_template_string
import cv2
import argparse

app = Flask(__name__)




cap = cv2.VideoCapture("http://192.168.1.100:8080/video_feed")

def generate_frames():
    while True:
        success, frame = cap.read()
       
        if not success:
            break
        else:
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
