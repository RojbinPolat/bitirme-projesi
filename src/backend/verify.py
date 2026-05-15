"""
Face verification helpers used by Flask (imported as `verify` when src/backend is on sys.path).
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any

import cv2
import numpy as np
from deepface import DeepFace

THRESHOLD = 0.70  # Cosine distance at or below => MATCH
_MODEL_NAME = "VGG-Face"
_DETECTOR = "mtcnn"
_EMBED_HW = (224, 224)

_STACK_LOADED = False
_STACK_LOCK = threading.Lock()

__all__ = [
    "THRESHOLD",
    "verify_images",
    "VerifyResult",
    "distance_to_similarity",
    "preload_face_stack",
    "ensure_model_loaded",
]


@dataclass(frozen=True)
class VerifyResult:
    distance: float
    threshold: float
    similarity: float
    match: bool
    decision: str


def distance_to_similarity(distance: float) -> float:
    """Map cosine distance d to display %: [0,0.5]→100–70, [0.5,THRESHOLD]→70–50, [THRESHOLD,1]→50–0."""
    d = max(0.0, float(distance))
    t = float(THRESHOLD)
    mid = 0.5
    if d <= mid:
        return round(100.0 - (d / mid) * 30.0, 1)
    if d <= t:
        if t <= mid:
            return round(max(0.0, 70.0 * (t - d) / max(t, 1e-12)), 1)
        return round(70.0 - ((d - mid) / (t - mid)) * 20.0, 1)
    upper = 1.0
    if d >= upper:
        return 0.0
    return round(max(0.0, 50.0 - ((d - t) / (upper - t)) * 50.0), 1)


def preload_face_stack() -> None:
    """
    Load VGG-Face and MTCNN once per process (call from Flask app module scope at startup).
    Safe to call multiple times.
    """
    global _STACK_LOADED
    if _STACK_LOADED:
        return
    with _STACK_LOCK:
        if _STACK_LOADED:
            return
        print("Loading VGG-Face model…")
        DeepFace.build_model(_MODEL_NAME, task="facial_recognition")
        print("Loading MTCNN detector…")
        DeepFace.build_model(_DETECTOR, task="face_detector")
        print("Face verification stack ready.")
        _STACK_LOADED = True


def ensure_model_loaded() -> Any:
    """Backward-compatible name: ensures recognition + detector weights are ready."""
    preload_face_stack()
    return None


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(1.0 - (np.dot(a, b) / denom))


def _face_tensor_rgb224(path: str) -> np.ndarray:
    """
    MTCNN detect + align, then identical preprocessing for both paths:
    RGB, resize 224x224, float32 in [0,1].
    """
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError("Could not read image file")

    faces = DeepFace.extract_faces(
        img_path=bgr,
        detector_backend=_DETECTOR,
        enforce_detection=True,
        align=True,
        color_face="rgb",
        normalize_face=False,
    )
    if not faces:
        raise ValueError("Yüz tespit edilemedi")

    face = faces[0]["face"]
    if face.ndim != 3 or face.shape[2] != 3:
        raise ValueError("Yüz tespit edilemedi")

    rgb_u8 = np.asarray(face, dtype=np.uint8)
    w, h = _EMBED_HW
    rgb224 = cv2.resize(rgb_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    return rgb224.astype(np.float32) / 255.0


def _represent(rgb_norm_224: np.ndarray) -> np.ndarray:
    rep = DeepFace.represent(
        img_path=rgb_norm_224,
        model_name=_MODEL_NAME,
        detector_backend="skip",
        enforce_detection=False,
    )
    row = rep[0] if isinstance(rep, list) and rep else rep
    emb = row.get("embedding")
    if emb is None:
        raise ValueError("Could not extract embedding")
    return np.asarray(emb, dtype=np.float32)


def verify_images(img1_path: str, img2_path: str, *, enforce_detection: bool = True) -> VerifyResult:
    """
    MTCNN ile yüz bul + hizala, aynı 224/RGB/[0,1] ön-işleme, sonra VGG-Face embedding ve kosinüs mesafesi.
    enforce_detection parametresi geriye dönük uyumluluk içindir; MTCNN tarafında her zaman zorunludur.
    """
    _ = enforce_detection  # always enforced via extract_faces(..., enforce_detection=True)
    preload_face_stack()

    t1 = _face_tensor_rgb224(img1_path)
    t2 = _face_tensor_rgb224(img2_path)

    emb1 = _represent(t1)
    emb2 = _represent(t2)

    distance = cosine_distance(emb1, emb2)
    similarity = distance_to_similarity(distance)
    match = bool(distance <= THRESHOLD)
    decision = "MATCH" if match else "NO MATCH"

    return VerifyResult(
        distance=round(distance, 4),
        threshold=round(THRESHOLD, 4),
        similarity=similarity,
        match=match,
        decision=decision,
    )
