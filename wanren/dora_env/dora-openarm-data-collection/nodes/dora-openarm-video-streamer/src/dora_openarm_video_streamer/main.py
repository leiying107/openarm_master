# Copyright 2026 Enactic, Inc.
import argparse
import asyncio
import cv2
import dora
import numpy as np
import pyarrow as pa
import uvicorn
import sys
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# 开启跨域允许
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

node = None
running = True
latest_frames = {}

async def frame_generator(camera_name: str):
    """持续生成 MJPEG 图像帧的异步生成器"""
    while running:
        frame = latest_frames.get(camera_name)
        if frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        # 给控制流留出事件切换时间，避免完全占满单核 CPU
        await asyncio.sleep(0.033)

@app.get("/video/{camera_name}")
async def video_feed(camera_name: str):
    """提供视频流的 HTTP 接口"""
    return StreamingResponse(
        frame_generator(camera_name),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

async def _main_dora():
    """完美对齐各种底层图像编码流的完全体解包协程"""
    global running
    print("[Video Streamer] Dora listener thread started.", flush=True)
    
    while running:
        if node.is_empty():
            await asyncio.sleep(0.005)
            continue
        
        event = node.next()
        if event is None:
            await asyncio.sleep(0.005)
            continue
            
        if event["type"] == "STOP":
            print("[Video Streamer] Received STOP signal.", flush=True)
            running = False
            break
            
        elif event["type"] == "INPUT":
            event_id = event["id"]
            
            # 精准匹配 YAML 映射的键名
            if event_id in ("camera_ceiling", "camera_wrist_left", "camera_wrist_right"):
                mapped_id = event_id  
                
                try:
                    value = event["value"]
                    
                    # === 核心进化分支 ===
                    
                    # 第一步：如果是已经打包好的 JPEG 压缩流（解决你当前遇到的刷屏情况）
                    if hasattr(event["metadata"], "get") and event["metadata"].get("encoding") == "jpeg":
                        # 兼容多平台最稳妥的裸数据提取法：先转一维 uint8 数组再直接提取底层二进制
                        latest_frames[mapped_id] = np.array(value, copy=False).tobytes()
                        continue
                        
                    # 第二步：处理 StructArray 或普通像素矩阵
                    if isinstance(value, pa.StructArray):
                        field_names = value.type.names
                        
                        if "jpeg" in field_names:
                            latest_frames[mapped_id] = np.array(value.field("jpeg")[0], copy=False).tobytes()
                            continue
                        
                        target_field = None
                        for possible_name in ("image", "pixels", "data"):
                            if possible_name in field_names:
                                target_field = possible_name
                                break
                        
                        if target_field is not None:
                            img_array = value.field(target_field)[0].to_numpy()
                        else:
                            img_array = value[0].to_numpy()
                    else:
                        img_array = value.to_numpy()

                    if img_array is None or img_array.size == 0:
                        continue

                    # 场景 3：矩阵形状修复与压缩
                    if img_array.ndim == 1:
                        if img_array.size == 640 * 480 * 3:
                            img_array = img_array.reshape((480, 640, 3))
                        elif img_array.size == 640 * 480:
                            img_array = img_array.reshape((480, 640))
                    elif img_array.ndim == 3 and img_array.shape[0] == 1:
                        img_array = np.squeeze(img_array, axis=0)

                    if img_array.dtype != np.uint8:
                        img_array = img_array.astype(np.uint8)

                    if img_array.size > 0:
                        success, encoded_image = cv2.imencode('.jpg', img_array)
                        if success:
                            latest_frames[mapped_id] = encoded_image.tobytes()
                
                except Exception as e:
                    print(f"[Video Streamer] Error decoding {event_id}: {e}", file=sys.stderr, flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8001) 
    args = parser.parse_args()

    global node
    node = dora.Node()
    
    @app.on_event("startup")
    def startup_event():
        asyncio.create_task(_main_dora())

    print(f"[Video Streamer] Starting Uvicorn on http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning") # 改为 warning 保持终端清爽

if __name__ == "__main__":
    main()