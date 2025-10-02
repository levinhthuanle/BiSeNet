import cv2
import torch
from ultralytics import YOLO

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Run on: {device}")

model = YOLO("/models/yolov8n-seg.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    

    results = model(frame, imgsz=640, device=device)  
    
    annotated_frame = results[0].plot()
    
    cv2.imshow("YOLOv8n-Seg Demo", annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


