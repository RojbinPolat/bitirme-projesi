import cv2
import numpy as np
import json
import os
from PIL import Image

EMBEDDING_DIM = 128

def _load_image(image_path):
    pil_img = Image.open(image_path).convert("RGB")
    return np.array(pil_img, dtype=np.uint8)

def _detect_faces_cv2(image):
    CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    for neighbors in [5, 3, 2]:
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=neighbors, minSize=(30, 30)
        )
        if len(faces) > 0:
            break
    locations = []
    for (x, y, w, h) in faces:
        locations.append({"top": int(y), "right": int(x+w), "bottom": int(y+h), "left": int(x)})
    return locations

def _compute_lbp(gray_image):
    h, w = gray_image.shape
    lbp_image = np.zeros((h, w), dtype=np.uint8)
    radius, n_points = 1, 8
    for i in range(radius, h - radius):
        for j in range(radius, w - radius):
            center = gray_image[i, j]
            binary = 0
            for k in range(n_points):
                angle = 2 * np.pi * k / n_points
                ni = max(0, min(h-1, i - int(round(radius * np.sin(angle)))))
                nj = max(0, min(w-1, j + int(round(radius * np.cos(angle)))))
                if gray_image[ni, nj] >= center:
                    binary |= (1 << k)
            lbp_image[i, j] = binary
    cell_h, cell_w = h // 4, w // 4
    histogram = []
    for row in range(4):
        for col in range(4):
            cell = lbp_image[row*cell_h:(row+1)*cell_h, col*cell_w:(col+1)*cell_w]
            hist, _ = np.histogram(cell.ravel(), bins=8, range=(0, 256))
            histogram.extend(hist)
    return np.array(histogram, dtype=np.float64)

def extract_embedding(image):
    locations = _detect_faces_cv2(image)
    if not locations:
        print("[WARNING] No face detected.")
        return None
    loc = locations[0]
    face = image[loc["top"]:loc["bottom"], loc["left"]:loc["right"]]
    if face.size == 0:
        return None
    face = cv2.resize(face, (128, 128))
    gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
    lbp = _compute_lbp(gray)
    norm = np.linalg.norm(lbp)
    return (lbp / norm).astype(np.float64) if norm != 0 else lbp

def extract_from_path(image_path):
    print(f"[INFO] Processing: {image_path}")
    image = _load_image(image_path)
    embedding = extract_embedding(image)
    if embedding is not None:
        print(f"[INFO] Embedding extracted — shape: {embedding.shape}, dtype: {embedding.dtype}")
    else:
        print(f"[ERROR] Failed to extract embedding from: {image_path}")
    return embedding

def save_embedding(embedding, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, embedding)
    print(f"[INFO] Embedding saved → {save_path}")

def load_embedding(load_path):
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"Embedding file not found: {load_path}")
    return np.load(load_path)

def save_embedding_json(embedding, save_path, label=""):
    data = {"label": label, "embedding_dim": len(embedding), "vector": embedding.tolist()}
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[INFO] Embedding (JSON) saved → {save_path}")

def extract_batch(image_paths, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    results = {}
    for path in image_paths:
        name = os.path.splitext(os.path.basename(path))[0]
        out_file = os.path.join(output_dir, f"{name}.npy")
        embedding = extract_from_path(path)
        results[path] = embedding
        if embedding is not None:
            save_embedding(embedding, out_file)
    success = sum(1 for v in results.values() if v is not None)
    print(f"\n[BATCH] Done: {success}/{len(image_paths)} embeddings extracted.")
    return results