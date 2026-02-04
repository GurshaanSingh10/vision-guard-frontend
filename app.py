from flask import Flask, render_template, request, send_file
import os
import cv2
import numpy as np
from openpyxl import Workbook
from skimage.measure import shannon_entropy
import joblib

app = Flask(__name__)
model = joblib.load("model.pkl")

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "output"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def extract_features(img):
    lap = cv2.Laplacian(img, cv2.CV_64F).var()
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1)
    tenengrad = np.mean(gx**2 + gy**2)
    entropy = shannon_entropy(img)
    edges = cv2.Canny(img, 100, 200)
    edge_density = np.mean(edges > 0)
    return [lap, tenengrad, entropy, edge_density]

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        files = request.files.getlist("images")

        wb = Workbook()
        ws = wb.active
        ws.append(["Image Name", "Blur Status"])

        for f in files:
            path = os.path.join(UPLOAD_FOLDER, f.filename)
            f.save(path)

            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (256, 256))

            feats = np.array(extract_features(img)).reshape(1, -1)
            pred = model.predict(feats)[0]
            label = "Blur" if pred == 1 else "Not Blur"

            ws.append([f.filename, label])

        output_path = os.path.join(OUTPUT_FOLDER, "results.xlsx")
        wb.save(output_path)
        return send_file(output_path, as_attachment=True)

    return render_template("index.html")

@app.route("/solutions")
def solutions():
    return render_template("solutions.html")

@app.route("/pricing")
def pricing():
    return render_template("pricing.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/profile")
def profile():
    return render_template("profile.html")

if __name__ == "__main__":
    app.run(debug=True)
