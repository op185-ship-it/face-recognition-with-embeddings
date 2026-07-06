from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import uuid
import cv2
import numpy as np
import torch
import pickle
import base64
import requests

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support
)

from sklearn.decomposition import PCA

from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# ---------------------------------------------------
# INIT
# ---------------------------------------------------
app = Flask(__name__)
CORS(app)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

mtcnn = MTCNN(
    image_size=160,
    margin=20,
    keep_all=False,
    device=device
)

facenet = InceptionResnetV1(
    pretrained='vggface2'
).eval().to(device)

BASE_DIR = "user_received_images"
EMBED_DIR = "embeddings"
MODEL_DIR = "models"

os.makedirs(BASE_DIR, exist_ok=True)
os.makedirs(EMBED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

SPRING_BOOT_URL = os.getenv("SPRING_BOOT_URL", "http://localhost:8080").rstrip("/")
SPRING_MARK_PATH = os.getenv("SPRING_MARK_PATH", "/api/attendance/flask/attendance")

PLOTS_DIR = "plots"

os.makedirs(PLOTS_DIR, exist_ok=True)

# ---------------------------------------------------
# UPLOAD API
# ---------------------------------------------------
@app.route("/upload", methods=["POST"])
def upload_image():

    try:
        image = request.files.get("image")

        user_id = request.form.get("userId")
        roll_number = request.form.get("rollNumber")
        classroom = request.form.get("classroom")
        username = request.form.get("username")
        department = request.form.get("department")

        if image is None:
            return jsonify({"error": "Image missing"}), 400

        folder_name = f"{username}_{classroom}_{roll_number}_{department}_{user_id}"

        save_dir = os.path.join(BASE_DIR, folder_name)
        os.makedirs(save_dir, exist_ok=True)

        filename = f"{uuid.uuid4()}.jpg"

        path = os.path.join(save_dir, filename)

        image.save(path)

        return jsonify({
            "message": "Image uploaded",
            "path": path
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------
# GENERATE EMBEDDINGS
# ---------------------------------------------------
@app.route("/generate-embeddings", methods=["POST"])
def generate_embeddings():

    all_embeddings = []
    all_labels = []

    total_processed = 0

    for person_folder in os.listdir(BASE_DIR):

        person_path = os.path.join(BASE_DIR, person_folder)

        if not os.path.isdir(person_path):
            continue

        print(f"Processing: {person_folder}")

        for img_name in os.listdir(person_path):

            img_path = os.path.join(person_path, img_name)

            img = cv2.imread(img_path)

            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # -------------------------
            # Detect face
            # -------------------------
            boxes, _ = mtcnn.detect(img_rgb)

            if boxes is None:
                continue

            for box in boxes:

                x1, y1, x2, y2 = map(int, box)

                h, w, _ = img.shape

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                face = img_rgb[y1:y2, x1:x2]

                if face.size == 0:
                    continue

                face_pil = Image.fromarray(face)

                # -------------------------
                # Convert to tensor
                # -------------------------
                face_tensor = mtcnn(face_pil)

                if face_tensor is None:
                    continue

                face_tensor = face_tensor.unsqueeze(0).to(device)

                # -------------------------
                # Generate embedding
                # -------------------------
                with torch.no_grad():
                    embedding = facenet(face_tensor)

                embedding = embedding.cpu().numpy()[0]

                all_embeddings.append(embedding)
                all_labels.append(person_folder)

                total_processed += 1

    if len(all_embeddings) == 0:
        return jsonify({
            "error": "No embeddings generated"
        }), 400

    all_embeddings = np.array(all_embeddings)
    all_labels = np.array(all_labels)

    np.save(f"{EMBED_DIR}/embeddings.npy", all_embeddings)
    np.save(f"{EMBED_DIR}/labels.npy", all_labels)

    return jsonify({
        "message": "Embeddings generated",
        "total_embeddings": total_processed
    })


# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------
@app.route("/train", methods=["POST"])
def train_model():

    embeddings = np.load(f"{EMBED_DIR}/embeddings.npy")
    labels = np.load(f"{EMBED_DIR}/labels.npy")

    encoder = LabelEncoder()

    labels_encoded = encoder.fit_transform(labels)

    scaler = StandardScaler()

    embeddings_scaled = scaler.fit_transform(embeddings)

    X_train, X_test, y_train, y_test = train_test_split(
        embeddings_scaled,
        labels_encoded,
        test_size=0.2,
        random_state=42,
        stratify=labels_encoded
    )

    model = SVC(
        kernel='rbf',
        C=10,
        gamma='scale',
        probability=True
    )

    model.fit(X_train, y_train)

    with open(f"{MODEL_DIR}/face_recognition_model.pkl", "wb") as f:
        pickle.dump({
            "svm": model,
            "scaler": scaler,
            "encoder": encoder
        }, f)

    return jsonify({
        "message": "Training completed"
    })


# ---------------------------------------------------
# IMAGE → BASE64
# ---------------------------------------------------
def encode_image(img):

    _, buffer = cv2.imencode(".jpg", img)

    return base64.b64encode(buffer).decode("utf-8")

def _label_to_roll_number(label: str):
    if not label or label == "Unknown":
        return None
    # label format from /upload: "{username}_{classroom}_{roll_number}_{department}_{user_id}"
    parts = label.split("_")
    if len(parts) < 5:
        return None
    roll_part = parts[-3]
    try:
        return int(roll_part)
    except Exception:
        return None


# ---------------------------------------------------
# GROUP PHOTO PROCESSING (CALLBACK TO SPRING)
# ---------------------------------------------------
@app.route("/process-attendance", methods=["POST"])
def process_attendance():

    session_id = request.form.get("sessionId")
    group_photo = request.files.get("groupPhoto")

    if not session_id:
        return jsonify({"error": "sessionId is required"}), 400

    if group_photo is None:
        return jsonify({"error": "groupPhoto is required"}), 400

    try:
        img_bytes = np.frombuffer(group_photo.read(), np.uint8)
        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "Invalid image"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    with open(f"{MODEL_DIR}/face_recognition_model.pkl", "rb") as f:
        saved = pickle.load(f)

    model = saved["svm"]
    scaler = saved["scaler"]
    encoder = saved["encoder"]

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(img_rgb)

    detected_people = []

    if boxes is not None:
        h, w, _ = img.shape
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            face = img_rgb[y1:y2, x1:x2]
            if face.size == 0:
                continue

            face_pil = Image.fromarray(face)
            face_tensor = mtcnn(face_pil)
            if face_tensor is None:
                continue

            face_tensor = face_tensor.unsqueeze(0).to(device)
            with torch.no_grad():
                embedding = facenet(face_tensor)

            embedding = embedding.cpu().numpy()[0]
            embedding_scaled = scaler.transform(embedding.reshape(1, -1))

            probabilities = model.predict_proba(embedding_scaled)
            confidence = float(np.max(probabilities))

            prediction = model.predict(embedding_scaled)
            name = encoder.inverse_transform(prediction)[0]

            if confidence < 0.65:
                name = "Unknown"

            detected_people.append(name)

    unique_detected = sorted(list(set([p for p in detected_people if p and p != "Unknown"])))
    present_roll_numbers = []
    for label in unique_detected:
        roll = _label_to_roll_number(label)
        if roll is not None:
            present_roll_numbers.append(roll)

    # callback to Spring Boot to mark attendance
    spring_payload = {
        "sessionId": session_id,
        "presentRollNumbers": present_roll_numbers
    }

    spring_response_status = None
    spring_response_body = None

    try:
        resp = requests.post(
            SPRING_BOOT_URL + SPRING_MARK_PATH,
            json=spring_payload,
            timeout=30
        )
        spring_response_status = resp.status_code
        try:
            spring_response_body = resp.json()
        except Exception:
            spring_response_body = resp.text
    except Exception as e:
        spring_response_status = 0
        spring_response_body = {"error": str(e)}

    return jsonify({
        "sessionId": session_id,
        "presentLabels": unique_detected,
        "presentRollNumbers": present_roll_numbers,
        "springStatus": spring_response_status,
        "springResponse": spring_response_body
    })


# ---------------------------------------------------
# RECOGNITION API
# ---------------------------------------------------
@app.route("/recognize", methods=["POST"])
def recognize():

    files = request.files.getlist("images")

    if len(files) == 0:
        return jsonify({
            "error": "No images uploaded"
        }), 400

    with open(f"{MODEL_DIR}/face_recognition_model.pkl", "rb") as f:
        saved = pickle.load(f)

    model = saved["svm"]
    scaler = saved["scaler"]
    encoder = saved["encoder"]

    results = []

    for file in files:

        img_bytes = np.frombuffer(file.read(), np.uint8)

        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        boxes, _ = mtcnn.detect(img_rgb)

        detected_people = []

        if boxes is not None:

            h, w, _ = img.shape

            for box in boxes:

                x1, y1, x2, y2 = map(int, box)

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                face = img_rgb[y1:y2, x1:x2]

                if face.size == 0:
                    continue

                face_pil = Image.fromarray(face)

                face_tensor = mtcnn(face_pil)

                if face_tensor is None:
                    continue

                face_tensor = face_tensor.unsqueeze(0).to(device)

                with torch.no_grad():
                    embedding = facenet(face_tensor)

                embedding = embedding.cpu().numpy()[0]

                embedding_scaled = scaler.transform(
                    embedding.reshape(1, -1)
                )

                probabilities = model.predict_proba(embedding_scaled)

                confidence = np.max(probabilities)

                prediction = model.predict(embedding_scaled)

                name = encoder.inverse_transform(prediction)[0]

                if confidence < 0.65:
                    name = "Unknown"

                detected_people.append(name)

                # DRAW BOX
                cv2.rectangle(
                    img,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    img,
                    f"{name} {confidence:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        results.append({
            "present": list(set(detected_people)),
            "image": encode_image(img)
        })

    all_present = set()

    for r in results:
        all_present.update(r["present"])

    return jsonify({
    "count": len(results),
    "presentStudents": list(all_present),
    "results": results
})

# in a sigle api for training and generating embeddings

@app.route("/train-model", methods=["POST"])
def train_model_emb_svm():

    all_embeddings = []
    all_labels = []

    total_faces = 0

    
    for person_folder in os.listdir(BASE_DIR):

        person_path = os.path.join(BASE_DIR, person_folder)

        if not os.path.isdir(person_path):
            continue

        print(f"Processing: {person_folder}")

        for img_name in os.listdir(person_path):

            img_path = os.path.join(person_path, img_name)

            img = cv2.imread(img_path)

            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            boxes, _ = mtcnn.detect(img_rgb)

            if boxes is None:
                continue

            for box in boxes:

                x1, y1, x2, y2 = map(int, box)

                h, w, _ = img.shape

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                face = img_rgb[y1:y2, x1:x2]

                if face.size == 0:
                    continue

                face_pil = Image.fromarray(face)

                face_tensor = mtcnn(face_pil)

                if face_tensor is None:
                    continue

                face_tensor = face_tensor.unsqueeze(0).to(device)

                with torch.no_grad():
                    embedding = facenet(face_tensor).cpu().numpy()[0]

                all_embeddings.append(embedding)
                all_labels.append(person_folder)

                total_faces += 1

    # -----------------------------
    # VALIDATION CHECK
    # -----------------------------
    if len(all_embeddings) == 0:
        return jsonify({
            "error": "No faces found for training"
        }), 400

    all_embeddings = np.array(all_embeddings)
    all_labels = np.array(all_labels)

    # -----------------------------
    # STEP 2: ENCODING
    # -----------------------------
    encoder = LabelEncoder()
    labels_encoded = encoder.fit_transform(all_labels)

    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(all_embeddings)

    # -----------------------------
    # STEP 3: TRAIN TEST SPLIT
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings_scaled,
        labels_encoded,
        test_size=0.2,
        random_state=42,
        stratify=labels_encoded
    )

    # -----------------------------
    # STEP 4: TRAIN SVM
    # -----------------------------
    model = SVC(
        kernel='rbf',
        C=10,
        gamma='scale',
        probability=True
    )

    model.fit(X_train, y_train)

    # -----------------------------
    # STEP 5: SAVE MODEL
    # -----------------------------
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = f"{MODEL_DIR}/face_recognition_model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump({
            "svm": model,
            "scaler": scaler,
            "encoder": encoder
        }, f)

    # -----------------------------
    # RESPONSE
    # -----------------------------
    return jsonify({
        "message": "Training completed successfully",
        "total_faces_used": total_faces,
        "model_path": model_path
    })


# ---------------------------------------------------
# FACE PREPROCESS FUNCTION
# ---------------------------------------------------

def preprocess_face(face, device):

    try:

        # resize to FaceNet input size
        face = cv2.resize(face, (160, 160))

        # normalize
        face = face.astype(np.float32) / 255.0

        # HWC -> CHW
        face_tensor = torch.tensor(face).permute(2, 0, 1)

        # FaceNet normalization
        face_tensor = (face_tensor - 0.5) / 0.5

        # add batch dimension
        face_tensor = face_tensor.unsqueeze(0).to(device)

        return face_tensor

    except Exception as e:

        print("Face preprocess error:", e)

        return None


# ---------------------------------------------------
# TRAIN + ANALYSIS API
# ---------------------------------------------------

@app.route("/train-model-analysis", methods=["POST"])
def train_model_analysis():

    try:

        all_embeddings = []
        all_labels = []

        total_faces = 0

        # ---------------------------------------------------
        # STEP 1 : GENERATE EMBEDDINGS
        # ---------------------------------------------------
        for person_folder in os.listdir(BASE_DIR):

            person_path = os.path.join(BASE_DIR, person_folder)

            if not os.path.isdir(person_path):
                continue

            print(f"Processing: {person_folder}")

            for img_name in os.listdir(person_path):

                img_path = os.path.join(person_path, img_name)

                img = cv2.imread(img_path)

                if img is None:
                    print(f"Could not read image: {img_path}")
                    continue

                try:

                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                except Exception as e:

                    print("Color conversion failed:", e)

                    continue

                # ---------------------------------------------------
                # FACE DETECTION
                # ---------------------------------------------------
                try:

                    boxes, _ = mtcnn.detect(img_rgb)

                except Exception as e:

                    print("Face detection failed:", e)

                    continue

                if boxes is None or len(boxes) == 0:

                    print(f"No face detected in: {img_path}")

                    continue

                h, w, _ = img.shape

                # ---------------------------------------------------
                # PROCESS EACH FACE
                # ---------------------------------------------------
                for box in boxes:

                    try:

                        x1, y1, x2, y2 = map(int, box)

                        x1 = max(0, x1)
                        y1 = max(0, y1)

                        x2 = min(w, x2)
                        y2 = min(h, y2)

                        face = img_rgb[y1:y2, x1:x2]

                        if face.size == 0:

                            print("Empty face crop")

                            continue

                        # ---------------------------------------------------
                        # FACE PREPROCESS
                        # ---------------------------------------------------
                        face_tensor = preprocess_face(face, device)

                        if face_tensor is None:

                            continue

                        # ---------------------------------------------------
                        # EMBEDDING
                        # ---------------------------------------------------
                        with torch.no_grad():

                            embedding = facenet(face_tensor)

                        embedding = embedding.cpu().numpy()[0]

                        all_embeddings.append(embedding)

                        all_labels.append(person_folder)

                        total_faces += 1

                    except Exception as e:

                        print("Face processing failed:", e)

                        continue

        # ---------------------------------------------------
        # VALIDATION
        # ---------------------------------------------------
        if len(all_embeddings) == 0:

            return jsonify({
                "error": "No embeddings generated"
            }), 400

        # ---------------------------------------------------
        # CONVERT TO NUMPY
        # ---------------------------------------------------
        all_embeddings = np.array(all_embeddings)

        all_labels = np.array(all_labels)

        # ---------------------------------------------------
        # LABEL ENCODER
        # ---------------------------------------------------
        encoder = LabelEncoder()

        labels_encoded = encoder.fit_transform(all_labels)

        # ---------------------------------------------------
        # MINIMUM IMAGE CHECK
        # ---------------------------------------------------
        unique, counts = np.unique(labels_encoded, return_counts=True)

        for c in counts:

            if c < 2:

                return jsonify({
                    "error": "Each student must have at least 2 images"
                }), 400

        # ---------------------------------------------------
        # STANDARD SCALER
        # ---------------------------------------------------
        scaler = StandardScaler()

        embeddings_scaled = scaler.fit_transform(all_embeddings)

        # ---------------------------------------------------
        # TRAIN TEST SPLIT
        # ---------------------------------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            embeddings_scaled,
            labels_encoded,
            test_size=0.2,
            random_state=42,
            stratify=labels_encoded
        )

        train_count = len(X_train)

        test_count = len(X_test)

        # ---------------------------------------------------
        # PCA VISUALIZATION
        # ---------------------------------------------------
        pca = PCA(n_components=2)

        X_train_pca = pca.fit_transform(X_train)

        X_test_pca = pca.transform(X_test)

        # ---------------------------------------------------
        # TRAIN TEST DISTRIBUTION PLOT
        # ---------------------------------------------------
        plt.figure(figsize=(10, 6))

        plt.scatter(
            X_train_pca[:, 0],
            X_train_pca[:, 1],
            alpha=0.7,
            label="Training Data"
        )

        plt.scatter(
            X_test_pca[:, 0],
            X_test_pca[:, 1],
            alpha=0.7,
            label="Testing Data"
        )

        plt.title("Training vs Testing Dataset")

        plt.xlabel("PCA Component 1")

        plt.ylabel("PCA Component 2")

        plt.legend()

        train_test_plot = f"{PLOTS_DIR}/train_test_distribution.png"

        plt.savefig(train_test_plot)

        plt.close()

        # ---------------------------------------------------
        # TRAIN SVM
        # ---------------------------------------------------
        model = SVC(
            kernel='rbf',
            C=10,
            gamma='scale',
            probability=True
        )

        model.fit(X_train, y_train)

        # ---------------------------------------------------
        # PREDICTIONS
        # ---------------------------------------------------
        y_pred_train = model.predict(X_train)

        y_pred_test = model.predict(X_test)

        # ---------------------------------------------------
        # ACCURACY
        # ---------------------------------------------------
        train_accuracy = accuracy_score(
            y_train,
            y_pred_train
        )

        test_accuracy = accuracy_score(
            y_test,
            y_pred_test
        )

        # ---------------------------------------------------
        # ACCURACY PLOT
        # ---------------------------------------------------
        plt.figure(figsize=(6, 5))

        plt.bar(
            ["Train Accuracy", "Test Accuracy"],
            [train_accuracy, test_accuracy]
        )

        plt.ylim(0, 1)

        plt.title("Model Accuracy")

        accuracy_plot = f"{PLOTS_DIR}/accuracy_plot.png"

        plt.savefig(accuracy_plot)

        plt.close()

        # ---------------------------------------------------
        # CONFUSION MATRIX
        # ---------------------------------------------------
        cm = confusion_matrix(y_test, y_pred_test)

        plt.figure(figsize=(14, 12))

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=encoder.classes_
        )

        disp.plot(
            xticks_rotation=90,
            cmap="Blues"
        )

        plt.title("Confusion Matrix")

        confusion_plot = f"{PLOTS_DIR}/confusion_matrix.png"

        plt.savefig(confusion_plot)

        plt.close()

        # ---------------------------------------------------
        # CONFIDENCE DISTRIBUTION
        # ---------------------------------------------------
        probabilities = model.predict_proba(X_test)

        max_probs = np.max(probabilities, axis=1)

        plt.figure(figsize=(8, 5))

        plt.hist(max_probs, bins=20)

        plt.title("Confidence Score Distribution")

        plt.xlabel("Confidence")

        plt.ylabel("Frequency")

        confidence_plot = f"{PLOTS_DIR}/confidence_distribution.png"

        plt.savefig(confidence_plot)

        plt.close()

        # ---------------------------------------------------
        # EMBEDDING CLUSTERS
        # ---------------------------------------------------
        pca_full = PCA(n_components=2)

        reduced_embeddings = pca_full.fit_transform(
            embeddings_scaled
        )

        plt.figure(figsize=(14, 10))

        for label in np.unique(labels_encoded):

            idx = labels_encoded == label

            plt.scatter(
                reduced_embeddings[idx, 0],
                reduced_embeddings[idx, 1],
                label=encoder.inverse_transform([label])[0]
            )

        plt.title("Embedding Clusters")

        plt.xlabel("PCA Component 1")

        plt.ylabel("PCA Component 2")

        plt.legend(fontsize=6)

        cluster_plot = f"{PLOTS_DIR}/embedding_clusters.png"

        plt.savefig(cluster_plot)

        plt.close()

        # ---------------------------------------------------
        # CLASSIFICATION REPORT
        # ---------------------------------------------------
        report = classification_report(
            y_test,
            y_pred_test,
            target_names=encoder.classes_,
            output_dict=True
        )

        # ---------------------------------------------------
        # PER CLASS METRICS
        # ---------------------------------------------------
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test,
            y_pred_test
        )

        class_metrics = []

        for i, label in enumerate(encoder.classes_):

            class_metrics.append({
                "student": label,
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1_score": float(f1[i]),
                "support": int(support[i])
            })

        # ---------------------------------------------------
        # SAVE MODEL
        # ---------------------------------------------------
        model_path = f"{MODEL_DIR}/face_recognition_model.pkl"

        with open(model_path, "wb") as f:

            pickle.dump({
                "svm": model,
                "scaler": scaler,
                "encoder": encoder
            }, f)

        # ---------------------------------------------------
        # SAVE CSV
        # ---------------------------------------------------
        metrics_df = pd.DataFrame(class_metrics)

        metrics_csv_path = f"{PLOTS_DIR}/class_metrics.csv"

        metrics_df.to_csv(metrics_csv_path, index=False)

        # ---------------------------------------------------
        # RESPONSE
        # ---------------------------------------------------
        return jsonify({

            "message": "Training and analysis completed",

            "total_faces_used": total_faces,

            "train_samples": train_count,

            "test_samples": test_count,

            "train_accuracy": float(train_accuracy),

            "test_accuracy": float(test_accuracy),

            "classification_report": report,

            "plots": {

                "train_test_distribution": train_test_plot,

                "accuracy_plot": accuracy_plot,

                "confusion_matrix": confusion_plot,

                "confidence_distribution": confidence_plot,

                "embedding_clusters": cluster_plot,

                "class_metrics_csv": metrics_csv_path
            },

            "per_class_metrics": class_metrics
        })

    except Exception as e:

        print("Training failed:", e)

        return jsonify({
            "error": str(e)
        }), 500

# ---------------------------------------------------
# RUN
# ---------------------------------------------------
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
