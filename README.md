# ClassTrack – Face Recognition Attendance  
## Setup & Usage Guide

---

## 1. Directory structure

```
classtrack-ml/
├── flask_service/
│   ├── app.py                  ← Flask ML service (all logic here)
│   ├── requirements.txt
│   ├── embeddings/             ← auto-created; stores <rollNumber>.json
│   └── uploads/                ← auto-created; temp image storage
│
└── spring_additions/
    ├── StudentImageController.java
    ├── StudentImageService.java
    ├── AttendanceProcessController.java
    ├── AttendanceProcessService.java
    ├── RestTemplateConfig.java
    └── application-additions.properties  ← paste into your application.properties
```

---

## 2. Flask service setup

```bash
cd flask_service

# Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt

# First run downloads FaceNet512 + RetinaFace weights (~600 MB total, one-time)
python app.py
```

The service starts on **http://localhost:5000**.

> **Slow machine?**  
> In `app.py` change `DETECTOR_BACKEND = "opencv"` for faster (but less accurate) detection.

---

## 3. Spring Boot setup

1. Copy the four `.java` files into the matching packages in your project:
   - `controller/StudentImageController.java`
   - `controller/AttendanceProcessController.java`
   - `service/StudentImageService.java`
   - `service/AttendanceProcessService.java`
   - `config/RestTemplateConfig.java`

2. Paste the contents of `application-additions.properties` into your `application.properties`.

3. If Flask runs on a different host/port, update:
   ```properties
   flask.service.url=http://<flask-host>:5000
   ```

---

## 4. API reference

### Register a student (upload 10–15 images)

```
POST /api/students/{rollNumber}/images
Content-Type: multipart/form-data

Form fields:
  images  (file, multiple)  – face photos of the student
```

**Example with curl:**
```bash
curl -X POST http://localhost:8080/api/students/42/images \
  -F "images=@photo1.jpg" \
  -F "images=@photo2.jpg" \
  ... (up to 15)
```

**Success response (200):**
```json
{
  "message": "Student registered successfully",
  "rollNumber": 42,
  "imagesProcessed": 13,
  "imagesFailed": 0,
  "failedFiles": []
}
```

---

### Process attendance from a group photo

```
POST /api/sessions/{sessionId}/process-attendance
Content-Type: multipart/form-data

Form fields:
  groupPhoto  (file)  – classroom / group photo
```

**Example with curl:**
```bash
curl -X POST \
  "http://localhost:8080/api/sessions/550e8400-e29b-41d4-a716-446655440000/process-attendance" \
  -F "groupPhoto=@classroom.jpg"
```

Flask runs face recognition, then automatically calls  
`POST http://localhost:8080/attendance` with:
```json
{
  "sessionId": "550e8400-e29b-41d4-a716-446655440000",
  "attendanceReport": {
    "42": "PRESENT",
    "43": "ABSENT",
    "44": "PRESENT"
  }
}
```

Your existing `AttendanceController` handles the save; the teacher gets back  
the `TeacherAttendanceResponseDto` that your service already produces.

---

## 5. How it works (internals)

```
Teacher uploads group photo
        │
        ▼
Spring Boot  POST /api/sessions/{id}/process-attendance
        │  (multipart forward)
        ▼
Flask  POST /process-attendance
  ├─ DeepFace detects all faces in the photo
  ├─ For each face: compute FaceNet512 embedding
  ├─ Cosine distance vs every stored embedding
  │     distance ≤ 0.40  →  PRESENT
  │     distance >  0.40  →  ABSENT
  └─ POST /attendance  →  Spring Boot (save to DB)
        │
        ▼
Spring Boot  POST /attendance   (your existing controller)
        │
        ▼
  AttendanceService.markAttendance()  →  saved  ✓
```

### Tuning the threshold
In `app.py`:
```python
SIMILARITY_THRESHOLD = 0.40   # lower = stricter match (fewer false positives)
```
A good range is `0.35 – 0.45`.  
Run a quick test: if classmates are wrongly marked PRESENT, lower it.  
If the correct student isn't detected, raise it slightly.

---

## 6. Photo tips for best accuracy

| Setting | Recommendation |
|---------|---------------|
| Registration images | 10–15 photos, varied angles & lighting |
| Image resolution | ≥ 640×480 px |
| Group photo | Good lighting, minimal motion blur |
| Face size in group photo | At least ~80×80 px per face |
