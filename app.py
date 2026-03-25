import cv2
import numpy as np
import base64
import asyncio
from ultralytics import YOLO
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

app = FastAPI()
MODEL = YOLO('best.pt')


MODEL.predict(np.zeros((300, 300, 3), dtype=np.uint8), verbose=False)

@app.get("/")
async def get():
    with open("index.html", "r") as f:
        return HTMLResponse(f.read())

@app.websocket("/ws/detect")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    
    processing = False 

    try:
        while True:
            data = await websocket.receive_text()
            
            if processing:
                continue 
            
            processing = True
            
            try:
                header, encoded = data.split(",", 1)
                img_bytes = base64.b64decode(encoded)
                img_np = np.frombuffer(img_bytes, dtype=np.uint8)
                img_bgr = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

                
                img_bgr = cv2.convertScaleAbs(img_bgr, alpha=1.5, beta=10)

                
                results = MODEL.predict(
                    img_bgr, 
                    conf=0.25,      
                    iou=0.45,       
                    imgsz=320,      
                    augment=False,   
                    verbose=False
                )[0]

                response_data = {
                    "boxes": results.boxes.xyxy.cpu().numpy().tolist(),
                    "scores": results.boxes.conf.cpu().numpy().tolist(),
                    "labels": [results.names[int(c)] for c in results.boxes.cls.cpu().numpy()]
                }
                await websocket.send_json(response_data)
                
            finally:
                processing = False 

    except WebSocketDisconnect:
        print("Client disconnected.")