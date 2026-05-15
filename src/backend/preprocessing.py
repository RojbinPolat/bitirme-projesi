"""
preprocessing.py
Student A – Image Preprocessing Module
---------------------------------------
Takes a raw face crop (NumPy RGB array) and prepares it for feature extraction:
  1. Resize to a standard target size
  2. Optional grayscale conversion
  3. Normalize pixel values to [0, 1]
  4. Basic quality check (blur detection, minimum size check)

All functions accept and return NumPy arrays for easy chaining.
"""

from typing import Tuple

import numpy as np
import cv2
from PIL import Image


# ── Constants ─────────────────────────────────────────────────────────────────
TARGET_SIZE = (150, 150)  # Standard size for face_recognition embeddings
VERIFY_TARGET_SIZE = (224, 224)  # Standard size before DeepFace.verify()
BLUR_THRESHOLD = 80.0  # Laplacian variance below this = too blurry
MIN_FACE_DIM = 30  # Minimum width or height in pixels


# ── Core preprocessing functions ──────────────────────────────────────────────


def resize_face(image: np.ndarray, target_size: tuple = TARGET_SIZE) -> np.ndarray:
    """
    Resize the face image to a fixed target size using high-quality Lanczos resampling.

    Args:
        image       (np.ndarray): Input RGB image (H, W, 3).
        target_size (tuple):      Desired (width, height). Default: (150, 150).

    Returns:
        np.ndarray: Resized RGB image.
    """
    if image.shape[1] == target_size[0] and image.shape[0] == target_size[1]:
        return image  # Already correct size

    pil_img = Image.fromarray(image)
    pil_img = pil_img.resize(target_size, Image.LANCZOS)
    return np.array(pil_img)


def normalize_pixels(image: np.ndarray) -> np.ndarray:
    """
    Normalize pixel values from [0, 255] uint8 to [0.0, 1.0] float32.
    This makes downstream distance calculations more numerically stable.

    Args:
        image (np.ndarray): Input image array (uint8 or float).

    Returns:
        np.ndarray: Float32 array with values in [0.0, 1.0].
    """
    img = image.astype(np.float32)
    img = img / 255.0
    return img


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert an RGB image to grayscale.
    Returns a 2D array (H, W) suitable for non-embedding tasks like quality checks.

    Args:
        image (np.ndarray): RGB image (H, W, 3).

    Returns:
        np.ndarray: Grayscale image (H, W), dtype uint8.
    """
    if image.ndim == 2:
        return image  # Already grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return gray


def clahe_normalize_luminance_rgb(
    image: np.ndarray,
    *,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    target_l_mean: float = 128.0,
    target_l_std: float = 35.0,
) -> np.ndarray:
    """
    Lighting-robust preprocessing for verification:
    - CLAHE on the L channel in LAB (adaptive contrast, limits noise amplification)
    - Normalize L channel statistics so different cameras/webcams map to a similar level

    Args:
        image: uint8 RGB (H, W, 3).

    Returns:
        uint8 RGB image.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected RGB image (H, W, 3)")
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_ch = clahe.apply(l_ch)
    lf = l_ch.astype(np.float32)
    mean = float(lf.mean())
    std = float(lf.std()) + 1e-6
    lf = (lf - mean) * (target_l_std / std) + target_l_mean
    l_out = np.clip(lf, 0, 255).astype(np.uint8)
    lab2 = cv2.merge([l_out, a_ch, b_ch])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)


def equalize_histogram(image: np.ndarray) -> np.ndarray:
    """
    Apply histogram equalization to improve contrast under poor lighting.
    Works on grayscale; converts back to RGB if the input was RGB.

    Args:
        image (np.ndarray): RGB or grayscale image.

    Returns:
        np.ndarray: Contrast-enhanced image (same shape and dtype as input).
    """
    if image.ndim == 3:
        # Convert to YCrCb, equalize only the Y (luminance) channel
        ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    else:
        return cv2.equalizeHist(image)


# ── Quality checks ────────────────────────────────────────────────────────────


def is_blurry(image: np.ndarray, threshold: float = BLUR_THRESHOLD) -> bool:
    """
    Detect whether a face image is too blurry to be useful.
    Uses the variance of the Laplacian — low variance = blurry.

    Args:
        image     (np.ndarray): RGB or grayscale image.
        threshold (float):      Variance below this = blurry. Default: 80.

    Returns:
        bool: True if the image is considered blurry.
    """
    gray = to_grayscale(image) if image.ndim == 3 else image
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold


def is_too_small(image: np.ndarray, min_dim: int = MIN_FACE_DIM) -> bool:
    """
    Check if a face crop is too small to extract reliable features.

    Args:
        image   (np.ndarray): Image array.
        min_dim (int):        Minimum acceptable width or height in pixels.

    Returns:
        bool: True if either dimension is below min_dim.
    """
    h, w = image.shape[:2]
    return h < min_dim or w < min_dim


# ── Full pipeline ─────────────────────────────────────────────────────────────


def preprocess_face(
    face_image: np.ndarray,
    target_size: tuple = TARGET_SIZE,
    apply_histogram_eq: bool = False,
    normalize: bool = True,
) -> np.ndarray | None:
    """
    Full preprocessing pipeline for a single face crop.

    Steps:
        1. Quality check (size + blur)
        2. Optional histogram equalization
        3. Resize to target_size
        4. Optional normalization to [0, 1]

    Args:
        face_image         (np.ndarray): Raw cropped face (RGB, uint8).
        target_size        (tuple):      Target (width, height). Default (150, 150).
        apply_histogram_eq (bool):       Whether to equalize histogram. Default False.
        normalize          (bool):       Whether to normalize to [0,1]. Default True.

    Returns:
        np.ndarray | None: Preprocessed face array, or None if quality checks fail.
    """
    # 1. Size check
    if is_too_small(face_image):
        print(f"[WARNING] Face crop too small: {face_image.shape[:2]}. Skipping.")
        return None

    # 2. Blur check
    if is_blurry(face_image):
        print(f"[WARNING] Face image appears blurry. Continuing anyway (may affect accuracy).")
        # We warn but do NOT reject — let the feature extractor handle it

    # 3. Histogram equalization (optional)
    if apply_histogram_eq:
        face_image = equalize_histogram(face_image)

    # 4. Resize
    face_image = resize_face(face_image, target_size=target_size)

    # 5. Normalize
    if normalize:
        face_image = normalize_pixels(face_image)

    return face_image


def preprocess_for_embedding(face_image: np.ndarray) -> np.ndarray:
    """
    Specific preprocessing path for face_recognition embeddings.
    face_recognition requires uint8 RGB images — NO normalization.

    Args:
        face_image (np.ndarray): Raw cropped face (RGB, uint8).

    Returns:
        np.ndarray: Resized uint8 RGB image ready for embedding extraction.
    """
    if is_too_small(face_image):
        print("[WARNING] Face too small for embedding.")
        return None

    # Resize but keep as uint8 (face_recognition needs 0–255 range)
    return resize_face(face_image, target_size=TARGET_SIZE)


def preprocess_for_verification(image_rgb: np.ndarray) -> np.ndarray:
    """
    Preprocess an RGB image before DeepFace embedding / verification:
    - CLAHE on luminance + normalize brightness/contrast to fixed LAB statistics
      (reduces webcam vs phone lighting mismatch)
    - resize to a fixed size so reference and test images are comparable

    Returns uint8 RGB array of shape (224, 224, 3).
    """
    img = image_rgb
    if img.ndim != 3:
        raise ValueError("Expected RGB image (H, W, 3)")

    img = clahe_normalize_luminance_rgb(img)
    img = resize_face(img, target_size=VERIFY_TARGET_SIZE)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


# ──────────────────────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    from face_detection import detect_and_crop

    if len(sys.argv) < 2:
        print("Usage: python preprocessing.py <image_path>")
        sys.exit(1)

    _, _, face = detect_and_crop(sys.argv[1])

    if face is None:
        print("No face detected — cannot preprocess.")
        sys.exit(1)

    processed = preprocess_for_embedding(face)
    print(f"Preprocessed face shape : {processed.shape}")
    print(f"Dtype                   : {processed.dtype}")
    print(f"Pixel range             : [{processed.min()}, {processed.max()}]")
    print(f"Blurry?                 : {is_blurry(face)}")

    Image.fromarray(processed).save("preprocessed_face.jpg")
    print("Saved to preprocessed_face.jpg")
