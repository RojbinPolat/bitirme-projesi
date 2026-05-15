import cv2
import numpy as np
from PIL import Image
import os

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_cascade = cv2.CascadeClassifier(CASCADE_PATH)

def load_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    pil_img = Image.open(image_path).convert("RGB")
    image = np.array(pil_img, dtype=np.uint8)
    print(f"[DEBUG] Loaded: shape={image.shape}, dtype={image.dtype}")
    return image

def detect_faces(image, upsample=1):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    for neighbors in [5, 3, 2]:
        faces = _cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=neighbors, minSize=(30, 30)
        )
        if len(faces) > 0:
            break
    locations = []
    for (x, y, w, h) in faces:
        locations.append({
            "top": int(y), "right": int(x+w),
            "bottom": int(y+h), "left": int(x)
        })
    return locations

def crop_face(image, face_location, padding=20):
    h, w = image.shape[:2]
    top    = max(0, face_location["top"]    - padding)
    right  = min(w, face_location["right"]  + padding)
    bottom = min(h, face_location["bottom"] + padding)
    left   = max(0, face_location["left"]   - padding)
    return image[top:bottom, left:right]

def detect_and_crop(image_path, padding=20):
    image = load_image(image_path)
    locations = detect_faces(image)
    if not locations:
        print(f"[WARNING] No face detected in: {image_path}")
        return image, [], None
    print(f"[INFO] {len(locations)} face(s) detected in: {image_path}")
    cropped = crop_face(image, locations[0], padding=padding)
    return image, locations, cropped