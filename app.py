from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import uuid
from flask import request, jsonify
import os
import cv2
from PIL import Image
import torch
from facenet_pytorch import MTCNN
import numpy as np
from facenet_pytorch import InceptionResnetV1
from PIL import Image
import pickle
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(image_size=160, device=device)

BASE_DIR = "user_received_images"
RAW_DIR = "user_received_images"
CLEAN_DIR = "processed_images"

MODEL_DIR = "models"

app = Flask(__name__)
CORS(app)

@app.route("/preprocess", methods=["POST"])
def preprocess_all_folders():

    try:
        total_folders = 0
        total_faces = 0

        # Loop through ALL users
        for folder_name in os.listdir(RAW_DIR):

            raw_path = os.path.join(RAW_DIR, folder_name)

            if not os.path.isdir(raw_path):
                continue

            total_folders += 1

            clean_path = os.path.join(CLEAN_DIR, folder_name)
            os.makedirs(clean_path, exist_ok=True)

            face_count = 0

            for img_name in os.listdir(raw_path):

                img_path = os.path.join(raw_path, img_name)

                img = cv2.imread(img_path)
                if img is None:
                    continue

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_rgb)

                face = mtcnn(img_pil)

                if face is None:
                    continue

                # Convert tensor → image
                face = face.permute(1, 2, 0).cpu().numpy()

                face = np.clip(face, 0, 1)
                face = (face * 255).astype("uint8")

                # ✅ FIX: convert RGB → BGR before saving
                face = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)

                save_path = os.path.join(clean_path, f"face_{face_count}.jpg")
                cv2.imwrite(save_path, face)

                face_count += 1
                total_faces += 1
        return jsonify({
            "message": "Preprocessing completed for ALL folders",
            "folders_processed": total_folders,
            "total_faces_saved": total_faces
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

EMBED_DIR = "embeddings"
CLEAN_DIR = "processed_images"


@app.route("/generate-embeddings", methods=["POST"])
def generate_embeddings():

    all_embeddings = []
    all_labels = []

    for person_folder in os.listdir(CLEAN_DIR):

        person_path = os.path.join(CLEAN_DIR, person_folder)

        if not os.path.isdir(person_path):
            continue

        for img_name in os.listdir(person_path):

            img_path = os.path.join(person_path, img_name)

            img = Image.open(img_path).convert("RGB")
            img = img.resize((160, 160))

            img_tensor = mtcnn(img)

            if img_tensor is None:
                continue

            img_tensor = img_tensor.unsqueeze(0).to(device)

            with torch.no_grad():
                embedding = facenet(img_tensor).cpu().numpy()[0]

            all_embeddings.append(embedding)
            all_labels.append(person_folder)

    all_embeddings = np.array(all_embeddings)
    all_labels = np.array(all_labels)

    os.makedirs(EMBED_DIR, exist_ok=True)

    np.save(f"{EMBED_DIR}/embeddings.npy", all_embeddings)
    np.save(f"{EMBED_DIR}/labels.npy", all_labels)

    return jsonify({
        "message": "Embeddings generated",
        "total": len(all_embeddings)
    })

@app.route("/train", methods=["POST"])
def train_model():

    embeddings = np.load("embeddings/embeddings.npy")
    labels = np.load("embeddings/labels.npy")

    encoder = LabelEncoder()
    labels_encoded = encoder.fit_transform(labels)

    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)

    X_train, X_test, y_train, y_test = train_test_split(
        embeddings_scaled,
        labels_encoded,
        test_size=0.2,
        stratify=labels_encoded,
        random_state=42
    )

    model = SVC(
        kernel='rbf',
        C=1,
        gamma='scale',
        probability=True,
        class_weight='balanced'
    )

    model.fit(X_train, y_train)

    os.makedirs(MODEL_DIR, exist_ok=True)

    with open(f"{MODEL_DIR}/face_recognition_model.pkl", "wb") as f:
        pickle.dump({
            "scaler": scaler,
            "svm": model,
            "encoder": encoder
        }, f)

    return jsonify({
        "message": "Model trained successfully",
        "accuracy_note": "Check logs in console"
    })

@app.route("/upload", methods=["POST"])
def upload_image():

    try:
        image = request.files.get("image")

        user_id = request.form.get("userId")
        roll_number = request.form.get("rollNumber")
        classroom = request.form.get("classroom")
        username = request.form.get("username")
        department = request.form.get("department")

        if not image or not user_id:
            return jsonify({"error": "Missing data"}), 400

        # folder name format
        folder_name = f"{username}_{classroom}_{roll_number}_{department}_{user_id}"

        save_path = os.path.join(BASE_DIR, folder_name)
        os.makedirs(save_path, exist_ok=True)

        filename = f"{uuid.uuid4()}.jpg"
        file_path = os.path.join(save_path, filename)

        image.save(file_path)

        return jsonify({
            "message": "Image saved",
            "path": file_path
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)