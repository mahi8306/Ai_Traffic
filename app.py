from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO

app = Flask(__name__)

model = YOLO("yolov8n.pt")

vehicle_classes = ["car","bus","truck","motorcycle"]

cap = cv2.VideoCapture("models/road1.mp4")

vehicle_count = 0
emergency = False


def generate_frames():

    global vehicle_count

    while True:

        success, frame = cap.read()

        if not success:
            break

        results = model(frame)

        count = 0

        for r in results:

            boxes = r.boxes

            for box in boxes:

                cls = int(box.cls[0])
                label = model.names[cls]

                if label in vehicle_classes:

                    count += 1

                    x1,y1,x2,y2 = map(int,box.xyxy[0])

                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

                    cv2.putText(frame,label,(x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

        vehicle_count = count

        cv2.putText(frame,f"Vehicles: {count}",
        (20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),3)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route("/")
def home():
    return render_template("dashboard.html")


@app.route("/video")
def video():
    return Response(generate_frames(),
    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/traffic-data")
def traffic_data():

    return jsonify({
        "vehicles":vehicle_count,
        "emergency":emergency
    })


if __name__ == "__main__":
    app.run(debug=True)