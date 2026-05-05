from flask import Flask, render_template, Response
import cv2
import os

app = Flask(__name__)

# --------------------------
# SAFE Pothole detection
# --------------------------
def detect(img):

    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    _, thresh = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for c in contours:
        area = cv2.contourArea(c)
        if area > 500:
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(img, (x,y), (x+w,y+h), (0,0,255), 2)

    return img

# --------------------------
# STATIC IMAGES + DETECTION
# --------------------------
@app.route('/')
def index():

    images = ["img1.jpg", "img2.jpg", "img3.jpg"]
    results = []

    for img_name in images:

        path = os.path.join("static", img_name)
        img = cv2.imread(path)

        if img is None:
            continue

        # 🔥 DETECT IMAGE
        detected = detect(img)

        output_name = "out_" + img_name
        output_path = os.path.join("static", output_name)

        cv2.imwrite(output_path, detected)

        results.append(output_name)

    return render_template("index.html", images=results)

# --------------------------
# LIVE CAMERA
# --------------------------
camera = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = camera.read()

        if not success:
            break

        frame = detect(frame)

        if frame is None:
            continue

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/camera_feed')
def camera_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)