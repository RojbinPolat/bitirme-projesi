from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import sys
import uuid
import sqlite3
from datetime import datetime

import cv2
import numpy as np

# Allow imports from project/src/backend (preprocessing, face_detection)
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_BACKEND = os.path.join(_ROOT_DIR, "src", "backend")
if os.path.isdir(_SRC_BACKEND) and _SRC_BACKEND not in sys.path:
    sys.path.insert(0, _SRC_BACKEND)

from preprocessing import equalize_histogram, is_blurry, resize_face

from verify import THRESHOLD, verify_images, preload_face_stack

app = Flask(__name__)
# Allow frontend requests from localhost:5173 and localhost:5174
CORS(
    app,
    origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "database.db")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
TMP_FOLDER = os.path.join(BASE_DIR, "tmp")


def ensure_dirs():
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(TMP_FOLDER, exist_ok=True)


ensure_dirs()

GENERIC_FACE_ERROR = "Yüz tespit edilemedi veya bir hata oluştu"


def _json_error(msg: str, status: int = 400):
    return jsonify({"error": msg}), status


def _bgr_path_to_rgb_array(fs_path: str):
    """Load image from disk as uint8 RGB (preprocessing module expects RGB)."""
    bgr = cv2.imread(fs_path)
    if bgr is None:
        raise ValueError("Could not read image file")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _preprocess_rgb_for_pipeline(rgb: np.ndarray):
    """
    Apply blur check (warn, continue), histogram equalization, resize_face.
    rgb: uint8 RGB array.
    """
    if is_blurry(rgb):
        print("[WARNING] Image appears blurry; continuing verification/upload pipeline.")
    rgb = equalize_histogram(rgb)
    rgb = resize_face(rgb)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def _write_rgb_to_jpg(rgb, dst_path: str) -> None:
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    cv2.imwrite(dst_path, bgr)


def _preprocess_file_to_path(src_path: str, dst_path: str) -> None:
    """Run preprocessing pipeline on disk image; write result to dst_path."""
    rgb = _bgr_path_to_rgb_array(src_path)
    rgb = _preprocess_rgb_for_pipeline(rgb)
    _write_rgb_to_jpg(rgb, dst_path)


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """CREATE TABLE IF NOT EXISTS users (
        user_id INTEGER PRIMARY KEY AUTOINCREMENT,
        full_name TEXT NOT NULL,
        created_at TEXT
    )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS images (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        image_path TEXT,
        created_at TEXT,
        FOREIGN KEY(user_id) REFERENCES users(user_id)
    )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS logs (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        similarity_score REAL,
        result TEXT,
        timestamp TEXT
    )"""
    )
    conn.commit()
    conn.close()


init_db()


# GET all users
@app.route("/api/users", methods=["GET"])
def get_users():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            """
            SELECT u.user_id, u.full_name, COUNT(i.id)
            FROM users u
            LEFT JOIN images i ON i.user_id = u.user_id
            GROUP BY u.user_id, u.full_name
            """
        )
        users = [
            {"user_id": row[0], "full_name": row[1], "image_count": int(row[2] or 0)}
            for row in c.fetchall()
        ]
        conn.close()
        return jsonify(users)
    except Exception:
        return _json_error("Bir hata oluştu", 500)


# POST create new user
@app.route("/api/users", methods=["POST"])
def create_user():
    try:
        full_name = (request.form.get("full_name") or "").strip()
        images = request.files.getlist("images")
        if not full_name:
            return _json_error("full_name is required", 400)
        if not images:
            return _json_error("At least one image is required", 400)
    except Exception:
        return _json_error("Invalid form data", 400)

    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            "INSERT INTO users (full_name, created_at) VALUES (?, ?)",
            (full_name, datetime.now().isoformat()),
        )
        user_id = c.lastrowid
        for img in images:
            filename = f"{uuid.uuid4()}.jpg"
            path = os.path.join(UPLOAD_FOLDER, filename)
            tmp_in = os.path.join(TMP_FOLDER, f"raw_{uuid.uuid4()}.jpg")
            try:
                img.save(tmp_in)
                _preprocess_file_to_path(tmp_in, path)
            finally:
                if os.path.exists(tmp_in):
                    try:
                        os.remove(tmp_in)
                    except Exception:
                        pass
            c.execute(
                "INSERT INTO images (user_id, image_path, created_at) VALUES (?, ?, ?)",
                (user_id, path, datetime.now().isoformat()),
            )
        conn.commit()
        conn.close()
        return jsonify({"user_id": user_id, "full_name": full_name, "message": "User created"})
    except Exception:
        try:
            conn.rollback()
            conn.close()
        except Exception:
            pass
        return _json_error(GENERIC_FACE_ERROR, 500)


# DELETE user
@app.route("/api/users/<int:user_id>", methods=["DELETE"])
def delete_user(user_id):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT image_path FROM images WHERE user_id=?", (user_id,))
        for row in c.fetchall():
            try:
                if row and row[0] and os.path.exists(row[0]):
                    os.remove(row[0])
            except Exception:
                pass
        c.execute("DELETE FROM images WHERE user_id=?", (user_id,))
        c.execute("DELETE FROM users WHERE user_id=?", (user_id,))
        conn.commit()
        conn.close()
        return jsonify({"message": "User deleted"})
    except Exception:
        return _json_error("Bir hata oluştu", 500)


# POST add more images
@app.route("/api/users/<int:user_id>/images", methods=["POST"])
def add_images(user_id):
    try:
        images = request.files.getlist("images")
        if not images:
            return _json_error("No images provided", 400)
    except Exception:
        return _json_error("Invalid upload", 400)

    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        for img in images:
            filename = f"{uuid.uuid4()}.jpg"
            path = os.path.join(UPLOAD_FOLDER, filename)
            tmp_in = os.path.join(TMP_FOLDER, f"raw_{uuid.uuid4()}.jpg")
            try:
                img.save(tmp_in)
                _preprocess_file_to_path(tmp_in, path)
            finally:
                if os.path.exists(tmp_in):
                    try:
                        os.remove(tmp_in)
                    except Exception:
                        pass
            c.execute(
                "INSERT INTO images (user_id, image_path, created_at) VALUES (?, ?, ?)",
                (user_id, path, datetime.now().isoformat()),
            )
        conn.commit()
        conn.close()
        return jsonify({"message": "Images added"})
    except Exception:
        try:
            conn.rollback()
            conn.close()
        except Exception:
            pass
        return _json_error(GENERIC_FACE_ERROR, 500)


# GET reference image file by DB id (for UI preview)
@app.route("/api/user-images/<int:image_id>", methods=["GET"])
def serve_user_image(image_id):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT image_path FROM images WHERE id=?", (image_id,))
        row = c.fetchone()
        conn.close()
        if not row or not row[0]:
            return _json_error("Not found", 404)
        path = row[0]
        if not os.path.isfile(path):
            return _json_error("Not found", 404)
        return send_file(path, mimetype="image/jpeg")
    except Exception:
        return _json_error("Bir hata oluştu", 500)


# GET list of reference images for a user (id + URL path for frontend)
@app.route("/api/users/<int:user_id>/images", methods=["GET"])
def list_user_images(user_id):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT id FROM images WHERE user_id=? ORDER BY id ASC", (user_id,))
        ids = [int(r[0]) for r in c.fetchall()]
        conn.close()
        return jsonify([{"id": i, "url": f"/api/user-images/{i}"} for i in ids])
    except Exception:
        return _json_error("Bir hata oluştu", 500)


# DELETE one reference image for a user (?image_id= optional; default = oldest)
@app.route("/api/users/<int:user_id>/images", methods=["DELETE"])
def delete_user_image(user_id):
    conn = None
    try:
        image_id = request.args.get("image_id", type=int)
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        if image_id is not None:
            c.execute(
                "SELECT id, image_path FROM images WHERE id=? AND user_id=?",
                (image_id, user_id),
            )
        else:
            c.execute(
                "SELECT id, image_path FROM images WHERE user_id=? ORDER BY id ASC LIMIT 1",
                (user_id,),
            )
        row = c.fetchone()
        if not row:
            conn.close()
            return _json_error("No reference images", 404)
        img_id, img_path = int(row[0]), row[1]
        try:
            if img_path and os.path.isfile(img_path):
                os.remove(img_path)
        except Exception:
            pass
        c.execute("DELETE FROM images WHERE id=?", (img_id,))
        conn.commit()
        conn.close()
        conn = None
        return jsonify({"message": "Image removed", "deleted_id": img_id})
    except Exception:
        if conn is not None:
            try:
                conn.rollback()
                conn.close()
            except Exception:
                pass
        return _json_error("Bir hata oluştu", 500)


# POST verify
@app.route("/api/verify", methods=["POST"])
def verify():
    test_path = None
    try:
        user_id = request.form.get("user_id")
        test_image = request.files.get("test_image")
        if not user_id:
            return _json_error("user_id is required", 400)
        if not test_image:
            return _json_error("test_image is required", 400)

        test_path = os.path.join(TMP_FOLDER, f"temp_test_{uuid.uuid4()}.jpg")
        test_image.save(test_path)

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT image_path FROM images WHERE user_id=?", (user_id,))
        ref_images = [row[0] for row in c.fetchall()]

        if not ref_images:
            conn.close()
            return _json_error("No reference images found for this user", 400)

        best = None
        for ref_path in ref_images:
            # Skip missing files (e.g., manually deleted)
            if not ref_path or not os.path.exists(ref_path):
                continue
            try:
                # Hiba equalize_histogram + cosine + threshold live inside verify_images()
                r = verify_images(ref_path, test_path, enforce_detection=False)
                print(
                    "[verify] per_reference | "
                    f"cosine_distance={r.distance} | "
                    f"decision={r.decision} | "
                    f"threshold={r.threshold} | "
                    f"rule: distance <= threshold -> {r.match} | "
                    f"ref={ref_path!r}"
                )
                if best is None or r.similarity > best.similarity:
                    best = r
            except Exception:
                continue

        if best is None:
            conn.close()
            return _json_error(GENERIC_FACE_ERROR, 400)

        print(
            "[verify] FINAL (best ref) | "
            f"cosine_distance={best.distance} | "
            f"decision={best.decision} | "
            f"threshold={best.threshold} | "
            f"rule: distance <= threshold -> {best.match} | "
            f"similarity_percent={best.similarity}"
        )

        c.execute(
            "INSERT INTO logs (user_id, similarity_score, result, timestamp) VALUES (?, ?, ?, ?)",
            (user_id, best.similarity, best.decision, datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()

        return jsonify(
            {
                "similarity": best.similarity,
                "match": best.match,
                "decision": best.decision,
                "distance": best.distance,
                "threshold": THRESHOLD,
            }
        )
    except Exception:
        return _json_error(GENERIC_FACE_ERROR, 500)
    finally:
        if test_path and os.path.exists(test_path):
            try:
                os.remove(test_path)
            except Exception:
                pass


# GET logs
@app.route("/api/logs", methods=["GET"])
def get_logs():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            """SELECT l.log_id, u.full_name, l.similarity_score, l.result, l.timestamp 
                     FROM logs l LEFT JOIN users u ON l.user_id = u.user_id 
                     ORDER BY l.timestamp DESC"""
        )
        logs = [
            {"log_id": r[0], "user_name": r[1], "similarity": r[2], "decision": r[3], "timestamp": r[4]}
            for r in c.fetchall()
        ]
        conn.close()
        return jsonify(logs)
    except Exception:
        return _json_error("Bir hata oluştu", 500)


# DELETE one verification log
@app.route("/api/logs/<int:log_id>", methods=["DELETE"])
def delete_log(log_id):
    conn = None
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("DELETE FROM logs WHERE log_id=?", (log_id,))
        if c.rowcount == 0:
            conn.close()
            return _json_error("Log not found", 404)
        conn.commit()
        conn.close()
        conn = None
        return jsonify({"message": "Log deleted", "log_id": log_id})
    except Exception:
        if conn is not None:
            try:
                conn.rollback()
                conn.close()
            except Exception:
                pass
        return _json_error("Bir hata oluştu", 500)


# VGG-Face + MTCNN: load once at import/startup (not inside route handlers).
preload_face_stack()


if __name__ == "__main__":
    # Disable reloader so weights are not loaded twice in dev.
    app.run(debug=True, port=5000, host="0.0.0.0", use_reloader=False)

