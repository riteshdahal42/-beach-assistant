import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from ultralytics import YOLO
import uvicorn
import io
import base64
from PIL import Image
import time

from tracker import CentroidTracker
from risk_engine import RiskEngine

app = FastAPI(title="Beach Assistant API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load YOLOv8 model (person class = 0)
print("Loading YOLOv8 model...")
model = YOLO("yolov8n.pt")  # nano version - fast. Change to yolov8s.pt or your fine-tuned model later
print("Model loaded.")

tracker = CentroidTracker(max_disappeared=40, max_distance=90)
risk_engine = RiskEngine()

def process_frame(frame):
    """
    Full pipeline on a single frame:
    Detection → Tracking → Risk scoring → Annotated frame
    """
    results = model(frame, classes=[0], conf=0.4, verbose=False)  # class 0 = person

    rects = []
    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        for box in boxes:
            x1, y1, x2, y2 = box.astype(int)
            rects.append([x1, y1, x2, y2])

    tracked = tracker.update(rects)
    scored_objects, alerts = risk_engine.update(tracked, frame.shape)

    # Draw results
    annotated = frame.copy()
    for obj in scored_objects:
        x1, y1, x2, y2 = obj["bbox"]
        level = obj["risk_level"]
        score = obj["risk_score"]
        oid = obj["id"]

        color = (0, 200, 0)       # green - low
        if level == "medium":
            color = (0, 165, 255) # orange
        elif level == "high":
            color = (0, 0, 255)   # red

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"ID:{oid} {level.upper()} ({score})"
        cv2.putText(annotated, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return annotated, scored_objects, alerts


@app.get("/")
def root():
    return {
        "message": "Beach Assistant API is running",
        "endpoints": {
            "/detect": "POST image for detection",
            "/health": "Health check"
        }
    }


@app.get("/health")
def health():
    return {"status": "ok", "model": "YOLOv8n"}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    """
    Upload an image → get annotated image + risk results
    """
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return JSONResponse(status_code=400, content={"error": "Invalid image"})

    annotated, objects, alerts = process_frame(frame)

    # Encode annotated image to base64
    _, buffer = cv2.imencode(".jpg", annotated)
    img_base64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "objects": objects,
        "alerts": alerts,
        "image": f"data:image/jpeg;base64,{img_base64}",
        "count": len(objects)
    }


@app.post("/detect-video-frame")
async def detect_video_frame(file: UploadFile = File(...)):
    """
    Same as /detect but intended for continuous video frames
    """
    return await detect(file)


if __name__ == "__main__":
    print("Starting Beach Assistant API on http://localhost:8000")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
