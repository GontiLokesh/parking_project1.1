import cv2
import json
from ultralytics import YOLO

from parking_system import check_overlap

with open('slots.json', 'r') as f:
    slots = json.load(f)

model = YOLO('best.pt')
cap = cv2.VideoCapture('parking.mp4')
ret, frame = cap.read()
cap.release()
if not ret:
    raise SystemExit('no frame')

results = model(frame, conf=0.12, imgsz=640)

print('slots (x1,y1,x2,y2):')
for i,s in enumerate(slots):
    print(i, s)

print('\nDetected boxes:')
vehicles=[]
for r in results:
    for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
        b=[int(x) for x in box]
        vehicles.append(b)
        print('  ', b, 'class', int(cls), 'conf', float(conf))

print('\nOverlap tests:')
for si,s in enumerate(slots):
    overlaps=[]
    for vi,v in enumerate(vehicles):
        if check_overlap(s,v):
            overlaps.append(vi)
    print(f'slot {si}: overlaps with vehicles', overlaps)
