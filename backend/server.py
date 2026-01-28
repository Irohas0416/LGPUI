from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
import time
import logging
import traceback

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Try loading YOLO model
try:
    from ultralytics import YOLO
    logger.info("Loading YOLO model...")
    MODEL = YOLO("yolov8n.pt")
    YOLO_OK = True
    logger.info("YOLO model loaded successfully")
except Exception as e:
    logger.error(f"YOLO loading failed, falling back to mock mode: {e}")
    YOLO_OK = False
    MODEL = None

app = FastAPI(title="Focus Guard Backend")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Should restrict to specific domains in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def compute_focus(detections, w, h):
    """
    Calculate focus score

    Args:
        detections: List of detection results
        w: Image width
        h: Image height

    Returns:
        (focused: bool, focus_score: float, reason: str)
    """
    if not detections:
        return False, 0.0, "no_detection"

    # Find all person detections
    persons = [d for d in detections if d["label"] == "person"]
    if not persons:
        return False, 0.2, "no_person"

    # Select person with highest confidence
    best = max(persons, key=lambda x: x["conf"])

    # Calculate center point (normalized coordinates)
    cx = (best["x1"] + best["x2"]) / 2.0
    cy = (best["y1"] + best["y2"]) / 2.0

    # Check if in center region
    # Center region defined as: horizontal 35%-65%, vertical 25%-75%
    in_center = (0.35 <= cx <= 0.65) and (0.25 <= cy <= 0.75)

    # Calculate focus score
    base_score = best["conf"]
    position_factor = 1.0 if in_center else 0.6
    score = base_score * position_factor

    reason = "centered" if in_center else "off_center"

    # Reduce score if multiple persons detected
    if len(persons) > 1:
        score *= 0.8
        reason += "_multiple"

    return in_center and score > 0.5, float(min(score, 1.0)), reason

@app.get("/")
async def root():
    """Root path"""
    return {
        "service": "Focus Guard Backend",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "websocket": "/ws"
        }
    }

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "ok",
        "yolo_ready": YOLO_OK,
        "model": "yolov8n" if YOLO_OK else "mock",
        "message": "Backend is running"
    }

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    """WebSocket endpoint for handling real-time video stream"""
    client_id = id(ws)

    try:
        await ws.accept()
        logger.info(f"WebSocket client {client_id} connected")

        frame_count = 0
        last_ts = 0.0
        fps_throttle = 0.05  # Minimum frame interval 50ms (20 FPS)

        while True:
            # Receive image data
            data = await ws.receive_bytes()
            frame_count += 1

            now = time.time()

            # FPS throttling
            if now - last_ts < fps_throttle:
                continue
            last_ts = now

            # Decode image
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

            if img is None:
                logger.warning(f"Unable to decode image (frame {frame_count})")
                await ws.send_json({
                    "error": "bad_image",
                    "timestamp": int(now * 1000)
                })
                continue

            h, w = img.shape[:2]
            detections = []

            # Perform detection using YOLO
            if YOLO_OK:
                try:
                    results = MODEL.predict(img, verbose=False, conf=0.5)
                    r0 = results[0]

                    if r0.boxes is not None and len(r0.boxes) > 0:
                        xyxy = r0.boxes.xyxy.cpu().numpy()
                        cls = r0.boxes.cls.cpu().numpy().astype(int)
                        conf = r0.boxes.conf.cpu().numpy()

                        names = r0.names
                        for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf):
                            label = names.get(int(c), str(int(c)))
                            detections.append({
                                "label": label,
                                "conf": float(p),
                                "x1": float(x1 / w),
                                "y1": float(y1 / h),
                                "x2": float(x2 / w),
                                "y2": float(y2 / h),
                            })
                except Exception as e:
                    logger.error(f"YOLO prediction error: {e}")
            else:
                # Mock mode: generate fake data for testing
                detections = [{
                    "label": "person",
                    "conf": 0.85,
                    "x1": 0.3,
                    "y1": 0.2,
                    "x2": 0.7,
                    "y2": 0.8,
                }]

            # Calculate focus status
            focused, focus_score, reason = compute_focus(detections, w, h)

            # Send result
            response = {
                "timestamp": int(now * 1000),
                "focused": focused,
                "focus_score": focus_score,
                "reason": reason,
                "detections": detections,
                "frame": frame_count
            }

            await ws.send_json(response)

            # Log every 100 frames
            if frame_count % 100 == 0:
                logger.info(f"Client {client_id}: Processed {frame_count} frames, "
                          f"focused={focused}, score={focus_score:.2f}")

    except WebSocketDisconnect:
        logger.info(f"WebSocket client {client_id} disconnected normally (processed {frame_count} frames)")
    except Exception as e:
        logger.error(f"WebSocket error (client {client_id}): {e}")
        logger.error(traceback.format_exc())
    finally:
        logger.info(f"WebSocket client {client_id} closed")
