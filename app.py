from flask import Flask, render_template, Response
import cv2
import joblib
import numpy as np
from collections import deque, Counter

app = Flask(__name__)

model = joblib.load("model/model.pkl")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

# 🔥 FIX: buffer for stable prediction
prediction_buffer = deque(maxlen=25)

def generate_frames():
    global prediction_buffer

    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]

            try:
                face = cv2.resize(face, (100, 100)).flatten().reshape(1, -1)
            except:
                continue

            gender = model.predict(face)[0]

            # 🔥 store predictions
            prediction_buffer.append(gender)

            # 🔥 majority voting (stable output)
            final_gender = Counter(prediction_buffer).most_common(1)[0][0]

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            cv2.putText(frame, f"Gender: {final_gender}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(debug=True)