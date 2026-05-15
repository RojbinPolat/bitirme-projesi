"""
main.py
Face Verification System — Student A Entry Point
-------------------------------------------------
Runs the complete Student A pipeline:
    image path → detect face → preprocess → extract 128-D embedding → save
 
Usage:
    python main.py --image data/raw/person1.jpg
    python main.py --image data/raw/person1.jpg --output data/processed/person1.npy
    python main.py --batch data/raw/               (process all images in a folder)
    python main.py --compare data/raw/a.jpg data/raw/b.jpg  (quick similarity check)
"""
 
import argparse
import os
import sys
import numpy as np
 
# Ensure src/ modules are importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
 
from face_detection import detect_and_crop
from preprocessing import preprocess_for_embedding, is_blurry
from feature_extraction import (
    extract_from_path, extract_batch,
    save_embedding, save_embedding_json,
    EMBEDDING_DIM,
)
 
 
def run_single(image_path: str, output_path: str | None = None, verbose: bool = True):
    """Process one image and save its embedding."""
 
    # ── Detect ────────────────────────────────────────────────────────────────
    full_img, locations, face_crop = detect_and_crop(image_path)
 
    if not locations:
        print(f"\n[ERROR] No face detected in: {image_path}")
        print("Tips: use a clear, well-lit photo with one visible face.")
        return None
 
    print(f"\n✓ Detected {len(locations)} face(s)")
 
    # ── Preprocess ────────────────────────────────────────────────────────────
    processed = preprocess_for_embedding(face_crop)
    if processed is None:
        print("[ERROR] Preprocessing failed.")
        return None
 
    if is_blurry(face_crop):
        print("⚠ Warning: face image appears blurry — accuracy may be reduced.")
 
    print(f"✓ Preprocessed — shape: {processed.shape}")
 
    # ── Extract embedding ─────────────────────────────────────────────────────
    embedding = extract_from_path(image_path)
    if embedding is None:
        print("[ERROR] Feature extraction failed.")
        return None
 
    print(f"✓ Embedding extracted — {EMBEDDING_DIM}-D vector")
    print(f"  L2 norm   : {np.linalg.norm(embedding):.4f}")
    print(f"  First 5   : {embedding[:5].round(4)}")
 
    # ── Save ──────────────────────────────────────────────────────────────────
    if output_path is None:
        name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join("data", "processed", f"{name}.npy")
 
    save_embedding(embedding, output_path)
 
    # Also save a JSON version for easy inspection
    json_path = output_path.replace(".npy", ".json")
    label = os.path.splitext(os.path.basename(image_path))[0]
    save_embedding_json(embedding, json_path, label=label)
 
    print(f"\n✅ Done! Embedding saved to:")
    print(f"   Binary : {output_path}")
    print(f"   JSON   : {json_path}")
 
    return embedding
 
 
def run_compare(path_a: str, path_b: str):
    """Quick Euclidean distance comparison between two face images."""
    print(f"\n[COMPARE] {path_a}  ←→  {path_b}")
 
    emb_a = extract_from_path(path_a)
    emb_b = extract_from_path(path_b)
 
    if emb_a is None or emb_b is None:
        print("[ERROR] Could not extract one or both embeddings. Check the images.")
        return
 
    distance = np.linalg.norm(emb_a - emb_b)
    print(f"\n  Euclidean distance : {distance:.4f}")
    print(f"  (threshold ~0.6 — smaller = more similar)")
 
    # Rough match hint (threshold comes from Student B/C's module in production)
    PREVIEW_THRESHOLD = 0.6
    if distance < PREVIEW_THRESHOLD:
        print("  Preview result     : ✅ Likely SAME person")
    else:
        print("  Preview result     : ❌ Likely DIFFERENT people")
    print("\n  Note: final decision is made by Student B/C's similarity module.")
 
 
def run_batch(folder_path: str):
    """Process all images in a folder."""
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in extensions
    ]
 
    if not images:
        print(f"[ERROR] No images found in: {folder_path}")
        return
 
    print(f"\n[BATCH] Found {len(images)} images in: {folder_path}")
    output_dir = os.path.join("data", "processed")
    extract_batch(images, output_dir)
 
 
# ─────────────────────────────────────────────────────────────────────────────
 
def main():
    parser = argparse.ArgumentParser(
        description="Face Verification System — Student A: Feature Extraction Pipeline"
    )
 
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",   metavar="PATH",        help="Process a single image")
    group.add_argument("--batch",   metavar="FOLDER",      help="Process all images in a folder")
    group.add_argument("--compare", metavar="PATH", nargs=2, help="Compare two face images")
 
    parser.add_argument("--output", metavar="PATH", default=None,
                        help="Output path for .npy embedding (single image mode only)")
 
    args = parser.parse_args()
 
    print("=" * 55)
    print("  Face Verification System — Student A Pipeline")
    print("=" * 55)
 
    if args.image:
        run_single(args.image, output_path=args.output)
    elif args.batch:
        run_batch(args.batch)
    elif args.compare:
        run_compare(args.compare[0], args.compare[1])
 
 
if __name__ == "__main__":
    main()
 