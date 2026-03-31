import cv2
import json
from ultralytics import YOLO

# load slots
with open('slots.json', 'r') as f:
    slots = json.load(f)

# load model
model = YOLO('best.pt')

cap = cv2.VideoCapture('parking.mp4')
ret, frame = cap.read()
cap.release()
if not ret:
    raise SystemExit('no frame')

# draw slots
for s in slots:
    x1,y1,x2,y2 = s
    cv2.rectangle(frame, (x1,y1), (x2,y2), (255,255,0), 2)

# detect
res = model(frame, conf=0.25)[0]
for box, cls, conf in zip(res.boxes.xyxy, res.boxes.cls, res.boxes.conf):
    x1,y1,x2,y2 = map(int, box)
    name = res.names[int(cls)]
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)
    cv2.putText(frame, f'{name} {conf:.2f}', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

cv2.imwrite('debug_detect.png', frame)
print('wrote debug_detect.png')
