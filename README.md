# Beach Assistant – AI Lifeguard Support System

An AI-powered system designed to assist lifeguards by detecting swimmers and identifying early risk behaviours (low movement, lingering, position in deeper zones).

> **Note**: This is an MVP / research prototype. It is **not** intended for real-life safety decisions yet.

---

## Features

- **YOLOv8** person detection
- **Centroid tracking** across frames (ByteTrack-style association)
- **Behaviour-based risk scoring**
  - Low movement over time
  - Lingering in one area
  - Position in deeper zones
- **FastAPI** backend
- **Clean React-style dashboard** (vanilla HTML/JS for easy running)
- Risk levels: Low / Medium / High with visual alerts

---

## Project Structure

```
beach-assistant/
├── backend/
│   ├── main.py              # FastAPI server + full pipeline
│   ├── tracker.py           # Centroid tracker
│   ├── risk_engine.py       # Behaviour risk scoring
│   └── requirements.txt
├── frontend/
│   └── index.html           # Dashboard
├── models/                  # (put your fine-tuned .pt here later)
├── uploads/
└── README.md
```

---

## How to Run (VS Code)

### 1. Open the project
```bash
cd beach-assistant
code .
```

### 2. Setup Backend

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Start the API

```bash
python main.py
```

You should see:
```
Loading YOLOv8 model...
Model loaded.
Starting Beach Assistant API on http://localhost:8000
```

### 4. Open the Frontend

Simply open the file in your browser:

```
frontend/index.html
```

Or use Live Server extension in VS Code.

---

## API Endpoints

| Method | Endpoint   | Description                  |
|--------|------------|------------------------------|
| GET    | `/`        | Health / info                |
| GET    | `/health`  | Health check                 |
| POST   | `/detect`  | Upload image → detection + risk |

---

## Next Steps (Improvements)

- [ ] Fine-tune YOLOv8 on real beach/swimmer dataset
- [ ] Add proper multi-object tracker (ByteTrack / Norfair)
- [ ] Add zone definitions (shallow / deep / rip current areas)
- [ ] Real-time webcam / RTSP camera support
- [ ] WebSocket for live video streaming
- [ ] Better risk explanations for lifeguards
- [ ] Multi-camera support

---

## Current Metrics (your numbers)

- Precision ≈ 0.64  
- Recall ≈ 0.57  
- mAP50 ≈ 0.61  

These are early results — solid foundation to improve from.

---

Built with focus on **fairness, transparency and real-world usefulness**.
