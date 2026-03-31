from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
from ultralytics import YOLO
import time
import json
import threading

app = Flask(__name__)

# Load YOLO models
slot_model = YOLO("best.pt")
vehicle_model = YOLO("best.pt")

# MobileNet SSD setup
MOBILENET_PROTOTXT = "MobileNetSSD_deploy.prototxt"
MOBILENET_MODEL = "MobileNetSSD_deploy.caffemodel"
MOBILENET_CLASSES = {2: "bicycle", 6: "bus", 7: "car", 8: "motorbike", 14: "train"}
mobilenet_net = None
try:
    with open(MOBILENET_PROTOTXT, "r", encoding="utf-8", errors="ignore") as f:
        header = f.read(2048)
        if "<html" in header.lower() or "<!doctype" in header.lower():
            raise ValueError("Prototxt appears to be an HTML/error page")
    mobilenet_net = cv2.dnn.readNetFromCaffe(MOBILENET_PROTOTXT, MOBILENET_MODEL)
except Exception as e:
    print("Warning: Failed to load MobileNet SSD model;", e)

# Load slots
SLOTS_FILE = "slots.json"
manual_parking_slots = []
try:
    with open(SLOTS_FILE, "r") as f:
        manual_parking_slots = json.load(f)
        print(f"Loaded {len(manual_parking_slots)} slots from {SLOTS_FILE}")
except Exception:
    pass

# Global stats
stats = {"total_slots": 0, "occupied": 0, "vacant": 0}
stats_lock = threading.Lock()

def compute_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x1 >= x2 or y1 >= y2:
        return 0.0
    inter_area = (x2 - x1) * (y2 - y1)
    a_area = (a[2] - a[0]) * (a[3] - a[1])
    b_area = (b[2] - b[0]) * (b[3] - b[1])
    union = a_area + b_area - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union

def check_overlap(slot, car):
    iou = compute_iou(slot, car)
    if iou >= 0.15:
        return True
    cx = (car[0] + car[2]) / 2
    cy = (car[1] + car[3]) / 2
    if slot[0] <= cx <= slot[2] and slot[1] <= cy <= slot[3]:
        return True
    car_corners = [(car[0], car[1]), (car[2], car[1]), (car[0], car[3]), (car[2], car[3])]
    corners_inside = sum(1 for cx, cy in car_corners if slot[0] <= cx <= slot[2] and slot[1] <= cy <= slot[3])
    if corners_inside >= 2:
        return True
    return False

def count_occupied_slots(parking_slots, vehicles):
    occupied = 0
    for slot in parking_slots:
        for car in vehicles:
            if check_overlap(slot, car):
                occupied += 1
                break
    return occupied

def detect_vehicles_mobilenet(frame, conf_threshold=0.3):
    if mobilenet_net is None:
        return []
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, scalefactor=0.007843, size=(300, 300), mean=(127.5, 127.5, 127.5), swapRB=False, crop=False)
    mobilenet_net.setInput(blob)
    detections = mobilenet_net.forward()
    boxes = []
    for i in range(detections.shape[2]):
        score = float(detections[0, 0, i, 2])
        if score < conf_threshold:
            continue
        cls = int(detections[0, 0, i, 1])
        if cls not in MOBILENET_CLASSES:
            continue
        x1 = int(detections[0, 0, i, 3] * w)
        y1 = int(detections[0, 0, i, 4] * h)
        x2 = int(detections[0, 0, i, 5] * w)
        y2 = int(detections[0, 0, i, 6] * h)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        boxes.append([x1, y1, x2, y2])
    return boxes

def process_frame(frame):
    global stats, manual_parking_slots

    # Determine parking slots
    if len(manual_parking_slots) > 0:
        parking_slots = manual_parking_slots
    else:
        slot_results = slot_model(frame, conf=0.5)
        parking_slots = []
        for r in slot_results:
            boxes = r.boxes.xyxy
            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                parking_slots.append([x1, y1, x2, y2])

    total_slots = len(parking_slots)

    # Detect vehicles with YOLO
    vehicle_results = vehicle_model(frame, conf=0.12, imgsz=640)
    vehicles = []
    VEHICLE_CLASS_IDS = {2, 3, 4, 5, 6, 7, 8, 9}
    for r in vehicle_results:
        boxes = r.boxes.xyxy
        classes = r.boxes.cls
        for box, cls in zip(boxes, classes):
            cls = int(cls)
            if cls not in VEHICLE_CLASS_IDS:
                continue
            x1, y1, x2, y2 = map(int, box)
            vehicles.append([x1, y1, x2, y2])

    # Check occupancy
    occupied_count = count_occupied_slots(parking_slots, vehicles)
    vacant_slots = total_slots - occupied_count

    # Update global stats
    with stats_lock:
        stats["total_slots"] = total_slots
        stats["occupied"] = occupied_count
        stats["vacant"] = vacant_slots

    # Draw on frame
    for slot in parking_slots:
        x1, y1, x2, y2 = slot
        occupied = False
        for car in vehicles:
            if check_overlap(slot, car):
                occupied = True
                break
        color = (0, 0, 255) if occupied else (0, 255, 0)
        status_text = "Occupied" if occupied else "Vacant"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, status_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Add text stats
    cv2.putText(frame, f"Total Slots: {total_slots}", (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f"Occupied: {occupied_count}", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"Vacant: {vacant_slots}", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    return frame

def generate_frames():
    video = cv2.VideoCapture("parking.mp4")
    while True:
        ret, frame = video.read()
        if not ret:
            video.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
            continue
        frame = process_frame(frame)
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html', total_slots=stats['total_slots'], occupied=stats['occupied'], vacant=stats['vacant'])

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def get_stats():
    with stats_lock:
        return jsonify(stats)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)