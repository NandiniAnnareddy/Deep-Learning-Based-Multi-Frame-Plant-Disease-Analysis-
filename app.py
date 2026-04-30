from flask import Flask, render_template, request
import os
from werkzeug.utils import secure_filename
from utils.video_processing import extract_frames
from utils.prediction import predict_frames

app = Flask(__name__)   #  APPLICATION INSTANCE CREATED 

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
MAX_FILE_SIZE_MB = 10

# Create upload folder if not exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Allowed video formats
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ----------------------
# Home Page
# ----------------------
@app.route("/", methods=["GET"])
def home():
    return render_template("home.html")


# ----------------------
# Prediction Route
# ----------------------
@app.route("/predict", methods=["POST"])
def predict():
    video = request.files.get("video")
    selected_plant = request.form.get("plant")

    if not video or video.filename == "" or not selected_plant:
        return render_template("home.html")

    video.seek(0, os.SEEK_END)
    file_size = video.tell() / (1024 * 1024) # convert bytes to megabytes
    video.seek(0)

    if file_size > MAX_FILE_SIZE_MB:
        return render_template("result.html", result_data={
            "prediction": "File too large",
            "confidence": 0,
            "confidence_level": "Low",
            "plant_name": "-",
            "scientific_name": "-",
            "remedy": "Upload video less than 10MB",
            "total_frames": 0,
            "used_frames": 0
        })

    if not allowed_file(video.filename):
        return render_template(
            "result.html",
            result_data={
                "prediction": "Invalid input",
                "confidence": 0,
                "confidence_level": "Low",
                "plant_name": "-",
                "scientific_name": "-",
                "remedy": "Please upload a valid video file (MP4, AVI, MOV, MKV).",
                "total_frames": 0,
                "used_frames": 0
            }
        )

    filename = secure_filename(video.filename)
    video_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    video.save(video_path)

    frames = extract_frames(video_path, frame_skip=5)
    result_data = predict_frames(frames, selected_plant)
    return render_template("result.html", result_data=result_data)


# ----------------------
# Run App
# ----------------------
if __name__ == "__main__":
    app.run(debug=True)