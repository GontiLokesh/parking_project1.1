import cv2
from ultralytics import YOLO

model = YOLO('best.pt')
cap = cv2.VideoCapture('parking.mp4')

print('Frame,detections')
for i in range(1, 101):
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame, conf=0.25)
    for r in results:
        if len(r.boxes) > 0:
            print('Frame', i, [(int(c), float(conf), [float(x) for x in box]) for box, c, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf)])

cap.release()
