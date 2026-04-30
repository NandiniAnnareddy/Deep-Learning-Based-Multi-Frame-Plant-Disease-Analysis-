import cv2   # video processing 
from PIL import Image   #image recognition

def extract_frames(video_path, frame_skip=5):
    """
    Extract frames from video.
    Returns None if video cannot be opened (invalid format).
    """
    cap = cv2.VideoCapture(video_path)    # loads the video 
    # ❗ Check if video opened successfully
    if not cap.isOpened():
        return None
    frames = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_skip == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame)
            frames.append(image)
        frame_count += 1

    cap.release()

    return frames