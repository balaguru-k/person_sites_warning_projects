# 🔍 Face Alert System

Real-time face detection and dwell-time monitoring system. Detects when a registered person stays in a location for more than 1 minute and sends them an automated email warning.

---

## Architecture

```
Camera → YOLOv8 (face detect + track IDs)
             ↓
     ByteTracker (stable IDs across frames)
             ↓
     DeepFace FaceNet512 (extract 512-d embeddings)
             ↓
     SQLite DB (match vs registered persons)
             ↓
     DwellTracker (measure time per unique track ID)
             ↓
     [> 60 seconds?] → Twilio SendGrid (send warning email)
             ↓
     Streamlit (live video + dashboard)
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Twilio SendGrid
1. Sign up free at https://app.sendgrid.com
2. Go to **Settings → API Keys → Create API Key** (Full Access)
3. Go to **Settings → Sender Authentication** → verify your sender email
4. Either:
   - Enter credentials in the Streamlit sidebar, OR
   - Copy `config.template.json` → `config.json` and fill in your values

### 3. Launch the app
```bash
streamlit run app.py
```

### 4. Register persons
- Go to the **DATABASE** tab
- Upload a clear face photo (person looking at camera)
- Enter their name + email address
- Click **Register Person**

### 5. Start monitoring
- Go to **LIVE MONITOR** tab
- Set camera index (0 = default webcam)
- Click **▶ START**

---

## How It Works

| Step | What Happens |
|------|-------------|
| 1 | YOLOv8n-face detects all faces in each frame |
| 2 | ByteTracker assigns a stable unique ID per person |
| 3 | DeepFace extracts a 512-dimensional face embedding every 10 frames |
| 4 | Each track ID's time-in-frame is measured from first detection |
| 5 | When elapsed time ≥ threshold, embedding is compared against SQLite DB |
| 6 | If cosine similarity > 0.55 with a registered person → match found |
| 7 | Twilio SendGrid sends a warning email to the matched person's email |
| 8 | Alert is logged in DB; each track is only alerted ONCE per session |

---

## File Structure

```
face_alert_system/
├── app.py              # Streamlit frontend (main entry point)
├── detector.py         # YOLOv8 + DeepFace face detection + embedding
├── tracker.py          # Per-track dwell time measurement
├── database.py         # SQLite: persons, embeddings, alert log
├── notifier.py         # Twilio SendGrid email sender
├── config.py           # Config management (JSON + env vars)
├── requirements.txt    # Python dependencies
├── config.template.json # Configuration template
├── face_alerts.db      # SQLite DB (auto-created)
└── README.md
```

---

## SQLite Schema

```sql
-- Registered persons with face embeddings
CREATE TABLE persons (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT    NOT NULL,
    email      TEXT    NOT NULL UNIQUE,
    embedding  BLOB    NOT NULL,   -- pickle'd float32 numpy array (512-d)
    created_at TEXT    DEFAULT (datetime('now','localtime'))
);

-- Alert history
CREATE TABLE alert_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id     INTEGER,          -- FK to persons
    person_name   TEXT NOT NULL,
    email         TEXT NOT NULL,
    dwell_seconds INTEGER NOT NULL,
    timestamp     TEXT DEFAULT (datetime('now','localtime'))
);
```

---

## Configuration Reference

| Key | Default | Description |
|-----|---------|-------------|
| `TWILIO_AUTH_TOKEN` | — | SendGrid API key (starts with `SG.`) |
| `TWILIO_FROM_EMAIL` | — | Your verified sender email |
| `DWELL_THRESHOLD_SECONDS` | 60 | Seconds before alert fires |
| `FACE_SIMILARITY_THRESHOLD` | 0.55 | Cosine similarity cutoff (0-1) |
| `YOLO_CONFIDENCE` | 0.50 | YOLO detection confidence |

---

## Tips

- **Face photos**: Use a clear, front-facing photo with good lighting for best matching accuracy
- **Threshold tuning**: Lower `FACE_SIMILARITY_THRESHOLD` (e.g. 0.45) = more lenient matching; higher (e.g. 0.70) = stricter
- **Multiple cameras**: Change the Camera Index in the sidebar to use different cameras
- **GPU acceleration**: Install `torch` with CUDA for faster inference
- **SMTP fallback**: If you don't want SendGrid, configure `SMTP_*` settings in config.json for Gmail

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Camera not opening | Try Camera Index 1 or 2; check permissions |
| No face detected on registration | Use a clearer, well-lit front-facing photo |
| Low matching accuracy | Lower the similarity threshold slider |
| Email not sending | Verify SendGrid API key and sender email |
| Slow performance | Lower YOLO confidence, or use GPU |
| `yolov8n-face.pt` not found | Run once with internet — it downloads automatically |
