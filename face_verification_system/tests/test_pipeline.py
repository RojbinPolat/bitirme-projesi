"""
tests/test_pipeline.py
Student A – Pipeline Tests
---------------------------
Tests the full Student A pipeline: detection → preprocessing → feature extraction.
 
How to run:
    cd face_verification_system
    python -m pytest tests/test_pipeline.py -v
 
    # OR run directly without pytest:
    python tests/test_pipeline.py
 
Requires at least one test image. Place sample images in data/raw/ before running.
"""
 
import sys
import os
import numpy as np
 
# Add src/ to path so we can import the modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
 
from face_detection import load_image, detect_faces, crop_face, detect_and_crop
from preprocessing import (
    resize_face, normalize_pixels, to_grayscale,
    equalize_histogram, is_blurry, is_too_small,
    preprocess_face, preprocess_for_embedding,
)
from feature_extraction import (
    extract_embedding, extract_from_path,
    save_embedding, load_embedding, EMBEDDING_DIM,
)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Helper: find a test image automatically
# ─────────────────────────────────────────────────────────────────────────────
 
def find_test_image() -> str | None:
    """Look for any image in data/raw/ to use for live tests."""
    raw_dir = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
    if not os.path.exists(raw_dir):
        return None
    for f in os.listdir(raw_dir):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            return os.path.join(raw_dir, f)
    return None
 
 
TEST_IMAGE = find_test_image()
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Unit-style tests (run with pytest or directly)
# ─────────────────────────────────────────────────────────────────────────────
 
def test_load_image():
    """Test that load_image raises FileNotFoundError for missing files."""
    try:
        load_image("nonexistent_file.jpg")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass
    print("[PASS] test_load_image — FileNotFoundError raised correctly")
 
 
def test_resize_face():
    """Test resize_face produces the correct output shape."""
    dummy = np.zeros((100, 80, 3), dtype=np.uint8)
    resized = resize_face(dummy, target_size=(150, 150))
    assert resized.shape == (150, 150, 3), f"Expected (150,150,3), got {resized.shape}"
    print("[PASS] test_resize_face")
 
 
def test_normalize_pixels():
    """Test normalize_pixels maps to [0, 1]."""
    dummy = np.array([[[0, 128, 255]]], dtype=np.uint8)
    normalized = normalize_pixels(dummy)
    assert normalized.dtype == np.float32
    assert normalized.min() >= 0.0
    assert normalized.max() <= 1.0
    print("[PASS] test_normalize_pixels")
 
 
def test_grayscale_conversion():
    """Test to_grayscale returns a 2D array."""
    dummy = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    gray = to_grayscale(dummy)
    assert gray.ndim == 2, f"Expected 2D array, got shape {gray.shape}"
    print("[PASS] test_grayscale_conversion")
 
 
def test_blur_detection_on_dummy():
    """A uniform image should be flagged as blurry."""
    flat = np.ones((100, 100, 3), dtype=np.uint8) * 128
    assert is_blurry(flat), "Uniform image should be blurry"
    print("[PASS] test_blur_detection_on_dummy")
 
 
def test_too_small_check():
    """A tiny image should be flagged as too small."""
    tiny = np.zeros((20, 20, 3), dtype=np.uint8)
    assert is_too_small(tiny), "20×20 image should be too small"
    normal = np.zeros((100, 100, 3), dtype=np.uint8)
    assert not is_too_small(normal), "100×100 image should NOT be too small"
    print("[PASS] test_too_small_check")
 
 
def test_preprocess_pipeline_on_dummy():
    """preprocess_for_embedding should resize a dummy image without error."""
    dummy = np.random.randint(50, 200, (100, 100, 3), dtype=np.uint8)
    result = preprocess_for_embedding(dummy)
    assert result is not None
    assert result.shape == (150, 150, 3)
    assert result.dtype == np.uint8
    print("[PASS] test_preprocess_pipeline_on_dummy")
 
 
def test_embedding_save_load(tmp_dir: str = "/tmp"):
    """Test saving and loading a dummy embedding vector."""
    dummy_embedding = np.random.rand(EMBEDDING_DIM).astype(np.float64)
    save_path = os.path.join(tmp_dir, "test_embedding.npy")
 
    save_embedding(dummy_embedding, save_path)
    loaded = load_embedding(save_path)
 
    assert loaded.shape == (EMBEDDING_DIM,), f"Shape mismatch: {loaded.shape}"
    assert np.allclose(dummy_embedding, loaded), "Loaded embedding does not match saved!"
    print("[PASS] test_embedding_save_load")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Integration test — only runs if a real image is present
# ─────────────────────────────────────────────────────────────────────────────
 
def test_full_pipeline_with_real_image():
    """Full pipeline: image → detect → preprocess → embedding."""
    if TEST_IMAGE is None:
        print("[SKIP] test_full_pipeline_with_real_image — no images in data/raw/")
        return
 
    print(f"\n[INFO] Running full pipeline on: {TEST_IMAGE}")
 
    # Step 1: Detection
    full_img, locations, face_crop = detect_and_crop(TEST_IMAGE)
    if not locations:
        print("[SKIP] No face detected in test image. Try a clear portrait photo.")
        return
 
    print(f"  ✓ Detection: {len(locations)} face(s) found")
 
    # Step 2: Preprocessing
    processed = preprocess_for_embedding(face_crop)
    assert processed is not None, "Preprocessing failed"
    assert processed.shape == (150, 150, 3)
    print(f"  ✓ Preprocessing: output shape {processed.shape}")
 
    # Step 3: Feature extraction
    embedding = extract_from_path(TEST_IMAGE)
    assert embedding is not None, "Embedding extraction failed"
    assert embedding.shape == (EMBEDDING_DIM,)
    assert not np.any(np.isnan(embedding)), "Embedding contains NaN!"
 
    norm = np.linalg.norm(embedding)
    print(f"  ✓ Embedding: shape {embedding.shape}, L2 norm = {norm:.4f}")
    print(f"  ✓ First 5 values: {embedding[:5]}")
    print("[PASS] test_full_pipeline_with_real_image")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Run all tests
# ─────────────────────────────────────────────────────────────────────────────
 
def run_all_tests():
    print("=" * 55)
    print("   Student A — Pipeline Tests")
    print("=" * 55)
 
    tests = [
        test_load_image,
        test_resize_face,
        test_normalize_pixels,
        test_grayscale_conversion,
        test_blur_detection_on_dummy,
        test_too_small_check,
        test_preprocess_pipeline_on_dummy,
        test_embedding_save_load,
        test_full_pipeline_with_real_image,
    ]
 
    passed = 0
    failed = 0
 
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"[FAIL] {test_fn.__name__}: {e}")
            failed += 1
 
    print("=" * 55)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 55)
 
    if failed > 0:
        sys.exit(1)
 
 
if __name__ == "__main__":
    run_all_tests()
 