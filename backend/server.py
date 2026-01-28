from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
import time
import logging
import traceback

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 尝试加载 YOLO 模型
try:
    from ultralytics import YOLO
    logger.info("正在加载 YOLO 模型...")
    MODEL = YOLO("yolov8n.pt")
    YOLO_OK = True
    logger.info("✅ YOLO 模型加载成功")
except Exception as e:
    logger.error(f"❌ YOLO 加载失败，降级使用模拟模式: {e}")
    YOLO_OK = False
    MODEL = None

app = FastAPI(title="Focus Guard Backend")

# 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def compute_focus(detections, w, h):
    """
    计算焦点分数
    
    Args:
        detections: 检测结果列表
        w: 图像宽度
        h: 图像高度
    
    Returns:
        (focused: bool, focus_score: float, reason: str)
    """
    if not detections:
        return False, 0.0, "no_detection"

    # 查找所有人物检测
    persons = [d for d in detections if d["label"] == "person"]
    if not persons:
        return False, 0.2, "no_person"

    # 选择置信度最高的人物
    best = max(persons, key=lambda x: x["conf"])
    
    # 计算中心点（归一化坐标）
    cx = (best["x1"] + best["x2"]) / 2.0
    cy = (best["y1"] + best["y2"]) / 2.0

    # 判断是否在画面中心区域
    # 中心区域定义为: 水平 35%-65%, 垂直 25%-75%
    in_center = (0.35 <= cx <= 0.65) and (0.25 <= cy <= 0.75)
    
    # 计算焦点分数
    base_score = best["conf"]
    position_factor = 1.0 if in_center else 0.6
    score = base_score * position_factor
    
    reason = "centered" if in_center else "off_center"
    
    # 如果有多个人物，降低分数
    if len(persons) > 1:
        score *= 0.8
        reason += "_multiple"
    
    return in_center and score > 0.5, float(min(score, 1.0)), reason

@app.get("/")
async def root():
    """根路径"""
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
    """健康检查端点"""
    return {
        "status": "ok",
        "yolo_ready": YOLO_OK,
        "model": "yolov8n" if YOLO_OK else "mock",
        "message": "Backend is running"
    }

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    """WebSocket 端点，处理实时视频流"""
    client_id = id(ws)
    
    try:
        await ws.accept()
        logger.info(f"✅ WebSocket 客户端 {client_id} 已连接")
        
        frame_count = 0
        last_ts = 0.0
        fps_throttle = 0.05  # 最小帧间隔 50ms (20 FPS)

        while True:
            # 接收图像数据
            data = await ws.receive_bytes()
            frame_count += 1
            
            now = time.time()
            
            # FPS 限流
            if now - last_ts < fps_throttle:
                continue
            last_ts = now

            # 解码图像
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            
            if img is None:
                logger.warning(f"无法解码图像 (frame {frame_count})")
                await ws.send_json({
                    "error": "bad_image",
                    "timestamp": int(now * 1000)
                })
                continue

            h, w = img.shape[:2]
            detections = []

            # 使用 YOLO 进行检测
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
                    logger.error(f"YOLO 预测错误: {e}")
            else:
                # 模拟模式：生成假数据用于测试
                detections = [{
                    "label": "person",
                    "conf": 0.85,
                    "x1": 0.3,
                    "y1": 0.2,
                    "x2": 0.7,
                    "y2": 0.8,
                }]

            # 计算焦点状态
            focused, focus_score, reason = compute_focus(detections, w, h)

            # 发送结果
            response = {
                "timestamp": int(now * 1000),
                "focused": focused,
                "focus_score": focus_score,
                "reason": reason,
                "detections": detections,
                "frame": frame_count
            }
            
            await ws.send_json(response)
            
            # 每 100 帧记录一次日志
            if frame_count % 100 == 0:
                logger.info(f"客户端 {client_id}: 已处理 {frame_count} 帧, "
                          f"焦点={focused}, 分数={focus_score:.2f}")

    except WebSocketDisconnect:
        logger.info(f"✅ WebSocket 客户端 {client_id} 正常断开 (处理了 {frame_count} 帧)")
    except Exception as e:
        logger.error(f"❌ WebSocket 错误 (客户端 {client_id}): {e}")
        logger.error(traceback.format_exc())
    finally:
        logger.info(f"WebSocket 客户端 {client_id} 已关闭")
