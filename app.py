from flask import Flask, request, jsonify
from deepface import DeepFace
from PIL import Image
import numpy as np
import cv2
import base64
import os
import json
import uuid
import requests
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Config ────────────────────────────────────────────────────────────────────
EMBEDDINGS_DIR   = "embeddings"          # where .json embedding files are stored
UPLOADS_DIR      = "uploads"             # temp storage for incoming images
MODEL_NAME       = "Facenet512"
DETECTOR_BACKEND = "retinaface"          # best accuracy; swap to "opencv" if slow
DISTANCE_METRIC  = "cosine"
SIMILARITY_THRESHOLD = 0.35              # cosine distance — lower = more similar

# Spring Boot base URL — update if deployed elsewhere
SPRING_BOOT_URL  = os.getenv("SPRING_BOOT_URL", "http://localhost:8080/api")

# ── Resize limits ──────────────────────────────────────────────────────────────
# Registration images: large selfies/portraits are shrunk to this max dimension.
# FaceNet512 internally crops to 160×160 anyway, so anything beyond ~800px is wasted.
REGISTRATION_MAX_DIM = 800    # px  (longest side)

# Group photo: needs to be larger so small faces (≥80px) are still detectable.
# A 1920-wide photo is plenty; going bigger just eats memory & time.
GROUP_PHOTO_MAX_DIM  = 1920   # px  (longest side)

os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR,    exist_ok=True)


# ─── Helpers ───────────────────────────────────────────────────────────────────

def resize_image(image_path: str, max_dim: int) -> bool:
    """
    If the image's longest side exceeds max_dim, resize it in-place
    using high-quality LANCZOS resampling while preserving aspect ratio.

    Returns True if the image was resized, False if it was already small enough.

    Why LANCZOS? It's the gold-standard downscaling filter — it avoids the
    blurriness of BILINEAR and the aliasing of NEAREST, both of which can
    degrade face detection accuracy.
    """
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            longest_side  = max(width, height)

            if longest_side <= max_dim:
                return False   # already within limits, nothing to do

            # Compute new size keeping aspect ratio
            scale     = max_dim / longest_side
            new_width  = int(width  * scale)
            new_height = int(height * scale)

            resized = img.resize((new_width, new_height), Image.LANCZOS)

            # Convert palette/RGBA images to RGB before saving as JPEG
            if resized.mode in ("RGBA", "P"):
                resized = resized.convert("RGB")

            resized.save(image_path)
            logger.info(
                f"Resized {os.path.basename(image_path)}: "
                f"{width}×{height} → {new_width}×{new_height} "
                f"(max_dim={max_dim})"
            )
            return True

    except Exception as e:
        # Non-fatal: log and continue — DeepFace will try the original file
        logger.warning(f"Could not resize {image_path}: {e}")
        return False


def get_embedding(image_path: str) -> list | None:
    """Return FaceNet512 embedding for the primary face in image_path, or None."""
    try:
        result = DeepFace.represent(
            img_path=image_path,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
        )
        # represent() returns a list; take the first (most prominent) face
        return result[0]["embedding"]
    except Exception as e:
        logger.warning(f"Could not extract embedding from {image_path}: {e}")
        return None


def average_embeddings(embeddings: list[list]) -> list:
    """Average a list of embedding vectors into one representative vector."""
    arr = np.array(embeddings)
    avg = np.mean(arr, axis=0)
    # L2-normalise so cosine distance stays well-behaved
    norm = np.linalg.norm(avg)
    if norm > 0:
        avg = avg / norm
    return avg.tolist()


def cosine_distance(a: list, b: list) -> float:
    va = np.array(a)
    vb = np.array(b)
    dot = np.dot(va, vb)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 1.0
    return float(1.0 - dot / denom)


def load_all_embeddings() -> dict:
    """
    Returns { student_roll_number(int) : embedding_vector(list) }
    Each student has one JSON file: embeddings/<rollNumber>.json
    """
    store = {}
    for fname in os.listdir(EMBEDDINGS_DIR):
        if fname.endswith(".json"):
            roll = int(fname.replace(".json", ""))
            with open(os.path.join(EMBEDDINGS_DIR, fname)) as f:
                store[roll] = json.load(f)
    return store


def draw_annotations(image_path: str, detected: list, match_results: list) -> str:
    """
    Draws bounding boxes and labels on the group photo and returns
    the annotated image as a base64-encoded JPEG string.

    Box colours:
        GREEN  — face matched a registered student (PRESENT)
        RED    — face detected but not recognised (unknown)

    Each box also shows:
        GREEN box → "Roll: 42  0.312"   (roll number + cosine distance)
        RED box   → "Unknown  0.521"

    Parameters:
        image_path    – path to the (already resized) group photo
        detected      – raw list returned by DeepFace.represent()
                        each item has "embedding" and "facial_area"
                        facial_area = { x, y, w, h }
        match_results – list of dicts built during matching, one per detected face:
                        { "roll": int|None, "distance": float, "matched": bool }

    Returns:
        base64 JPEG string  (use as  data:image/jpeg;base64,<string>  in frontend)
    """
    img = cv2.imread(image_path)
    if img is None:
        logger.warning(f"cv2 could not read {image_path} for annotation")
        return ""

    # Scale font/thickness relative to image width so it looks good on any size
    img_width = img.shape[1]
    scale     = max(0.5, img_width / 1000)
    thickness = max(2, int(img_width / 400))
    font      = cv2.FONT_HERSHEY_SIMPLEX

    COLOR_PRESENT = (0, 200, 0)    # green  (BGR)
    COLOR_UNKNOWN = (0, 0, 220)    # red    (BGR)
    COLOR_TEXT_BG = (0, 0, 0)      # black label background

    for face, result in zip(detected, match_results):
        area = face.get("facial_area", {})
        x = int(area.get("x", 0))
        y = int(area.get("y", 0))
        w = int(area.get("w", 0))
        h = int(area.get("h", 0))

        if w == 0 or h == 0:
            continue   # skip if bounding box data is missing

        matched  = result["matched"]
        color    = COLOR_PRESENT if matched else COLOR_UNKNOWN

        if matched:
            label = f"Roll:{result['roll']}  {result['distance']:.3f}"
        else:
            label = f"Unknown  {result['distance']:.3f}"

        # Draw bounding box
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)

        # Draw label background so text is readable on any background
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale * 0.6, 1)
        label_y = y - 8 if y - 8 > text_h else y + h + text_h + 8
        cv2.rectangle(
            img,
            (x, label_y - text_h - baseline),
            (x + text_w, label_y + baseline),
            COLOR_TEXT_BG, -1   # filled
        )

        # Draw label text
        cv2.putText(img, label, (x, label_y), font, scale * 0.6, color, 1, cv2.LINE_AA)

    # Encode to JPEG → base64
    success, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not success:
        logger.warning("cv2.imencode failed")
        return ""

    return base64.b64encode(buffer).decode("utf-8")


# ─── Endpoints ─────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME})


@app.route("/register-student", methods=["POST"])
def register_student():
    """
    Accepts:
        Form-data:
            rollNumber  (int)         – student roll number (used as key)
            images      (file × N)    – 10–15 face images of the student

    Stores averaged embedding as  embeddings/<rollNumber>.json
    """
    roll_number = request.form.get("rollNumber")
    if not roll_number:
        return jsonify({"error": "rollNumber is required"}), 400

    files = request.files.getlist("images")
    if not files or len(files) == 0:
        return jsonify({"error": "At least one image is required"}), 400
    if len(files) > 15:
        return jsonify({"error": "Maximum 15 images allowed"}), 400

    logger.info(f"Registering student rollNumber={roll_number} with {len(files)} images")

    # Save images temporarily, extract embeddings
    temp_paths   = []
    embeddings   = []
    failed_files = []

    for file in files:
        ext       = os.path.splitext(file.filename)[1] or ".jpg"
        temp_path = os.path.join(UPLOADS_DIR, f"{uuid.uuid4()}{ext}")
        file.save(temp_path)
        temp_paths.append(temp_path)

        # Shrink large portraits before feeding to DeepFace
        resize_image(temp_path, REGISTRATION_MAX_DIM)

        emb = get_embedding(temp_path)
        if emb:
            embeddings.append(emb)
        else:
            failed_files.append(file.filename)

    # Clean up temp files
    for p in temp_paths:
        try:
            os.remove(p)
        except OSError:
            pass

    if len(embeddings) == 0:
        return jsonify({
            "error": "No faces detected in any of the uploaded images",
            "failedFiles": failed_files
        }), 422

    # Average all good embeddings → single representative vector
    representative = average_embeddings(embeddings)

    out_path = os.path.join(EMBEDDINGS_DIR, f"{roll_number}.json")
    with open(out_path, "w") as f:
        json.dump(representative, f)

    logger.info(f"Stored embedding for rollNumber={roll_number} "
                f"({len(embeddings)}/{len(files)} images succeeded)")

    return jsonify({
        "message"          : "Student registered successfully",
        "rollNumber"       : int(roll_number),
        "imagesProcessed"  : len(embeddings),
        "imagesFailed"     : len(failed_files),
        "failedFiles"      : failed_files
    }), 201


@app.route("/process-attendance", methods=["POST"])
def process_attendance():
    """
    Accepts:
        Form-data:
            sessionId   (UUID string)  – passed straight through to Spring Boot
            groupPhoto  (file)         – classroom / group photo

    Flow:
        1. Detect all faces in the group photo
        2. Compare each face embedding against all stored student embeddings
        3. Build attendanceReport { rollNumber: "PRESENT" | "ABSENT" }
        4. POST the report to Spring Boot  /attendance

    Returns the Spring Boot response (or the report itself on Spring Boot failure).
    """
    session_id = request.form.get("sessionId")
    if not session_id:
        return jsonify({"error": "sessionId is required"}), 400

    photo_file = request.files.get("groupPhoto")
    if not photo_file:
        return jsonify({"error": "groupPhoto is required"}), 400

    # Save group photo temporarily
    ext        = os.path.splitext(photo_file.filename)[1] or ".jpg"
    photo_path = os.path.join(UPLOADS_DIR, f"group_{uuid.uuid4()}{ext}")
    photo_file.save(photo_path)

    # Shrink very large group photos — keeps face regions large enough
    # (≥80px per face) while preventing memory/timeout issues
    resize_image(photo_path, GROUP_PHOTO_MAX_DIM)

    logger.info(f"Processing attendance for sessionId={session_id}")

    try:
        # Step 1: detect all faces & get their embeddings
        detected = DeepFace.represent(
            img_path=photo_path,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,   # don't crash if no faces found
        )
    except Exception as e:
        os.remove(photo_path)
        logger.error(f"DeepFace.represent failed: {e}")
        return jsonify({"error": f"Face detection failed: {str(e)}"}), 500

    # NOTE: photo_path is NOT deleted yet — we still need it for annotation drawing

    detected_embeddings = [face["embedding"] for face in detected]
    logger.info(f"Detected {len(detected_embeddings)} face(s) in group photo")

    # Step 2: load all registered student embeddings
    student_store = load_all_embeddings()
    if not student_store:
        os.remove(photo_path)
        return jsonify({"error": "No students registered yet"}), 404

    # Step 3: match faces → students
    # Build attendance map (everyone starts ABSENT) and match_results for drawing
    attendance_report = {roll: "ABSENT" for roll in student_store}
    match_results     = []   # one entry per detected face, used by draw_annotations

    for det_emb in detected_embeddings:
        best_roll     = None
        best_distance = float("inf")

        for roll, stu_emb in student_store.items():
            dist = cosine_distance(det_emb, stu_emb)
            if dist < best_distance:
                best_distance = dist
                best_roll     = roll

        if best_distance <= SIMILARITY_THRESHOLD and best_roll is not None:
            if attendance_report.get(best_roll) != "PRESENT":   # first match wins
                attendance_report[best_roll] = "PRESENT"
                logger.info(f"  ✓ Matched rollNumber={best_roll} (distance={best_distance:.4f})")
            match_results.append({
                "roll"    : best_roll,
                "distance": round(best_distance, 4),
                "matched" : True
            })
        else:
            logger.info(f"  ✗ Unrecognised face (best_distance={best_distance:.4f})")
            match_results.append({
                "roll"    : None,
                "distance": round(best_distance, 4),
                "matched" : False
            })

    present_count = sum(1 for v in attendance_report.values() if v == "PRESENT")
    logger.info(f"Attendance: {present_count}/{len(student_store)} present")

    # Step 4: draw bounding boxes on the group photo
    annotated_image_b64 = draw_annotations(photo_path, detected, match_results)
    os.remove(photo_path)   # safe to delete now

    # Step 5: forward report to Spring Boot
    payload = {
        "sessionId"        : session_id,
        "attendanceReport" : attendance_report
    }

    try:
        spring_response = requests.post(
            f"{SPRING_BOOT_URL}/attendance",
            json=payload,
            timeout=10
        )
        spring_response.raise_for_status()

        # Merge Spring Boot response with the annotated image
        response_data = spring_response.json()
        response_data["annotatedImage"] = annotated_image_b64   # base64 JPEG
        response_data["detectedFaces"]  = len(detected_embeddings)
        response_data["presentCount"]   = present_count
        return jsonify(response_data), spring_response.status_code

    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to call Spring Boot: {e}")
        return jsonify({
            "warning"          : "Spring Boot unreachable; returning computed report",
            "sessionId"        : session_id,
            "attendanceReport" : attendance_report,
            "annotatedImage"   : annotated_image_b64,   # base64 JPEG
            "detectedFaces"    : len(detected_embeddings),
            "presentCount"     : present_count
        }), 207   # 207 Multi-Status


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)