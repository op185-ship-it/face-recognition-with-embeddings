from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import uuid

app = Flask(__name__)
CORS(app)

BASE_DIR = "user_received_images"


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