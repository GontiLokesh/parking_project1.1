import cv2
import numpy as np
from ultralytics import YOLO
import time

# Load YOLO models
# - "best.pt" is a custom model trained for vehicles (cars/vans/trucks/bikes) for this parking view.
# - "yolov8n.pt" is a generic COCO model (used here for slot detection if manual slots are not provided).
slot_model = YOLO("best.pt")
vehicle_model = YOLO("best.pt")

print("=" * 70)
print("YOLO Vehicle Detection for Parking System")
print("=" * 70)
print("Note: MobileNet SSD (OpenCV DNN) will be used for comparison if model files exist")
print("=" * 70)
mobilenet_available = False

# -----------------------------
# Overlap Function
# -----------------------------

def compute_iou(a, b):
    # a and b are [x1,y1,x2,y2]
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
    # Consider a slot occupied if there's significant overlap with a vehicle.
    iou = compute_iou(slot, car)
    if iou >= 0.15:  # Lowered threshold for better detection
        return True

    # If the car center is inside the slot, treat it as occupied
    cx = (car[0] + car[2]) / 2
    cy = (car[1] + car[3]) / 2
    if slot[0] <= cx <= slot[2] and slot[1] <= cy <= slot[3]:
        return True
    
    # If car corners are mostly within the slot
    car_corners = [(car[0], car[1]), (car[2], car[1]), (car[0], car[3]), (car[2], car[3])]
    corners_inside = sum(1 for cx, cy in car_corners if slot[0] <= cx <= slot[2] and slot[1] <= cy <= slot[3])
    if corners_inside >= 2:
        return True

    return False


def count_occupied_slots(parking_slots, vehicles):
    """Return number of occupied slots given detected vehicle boxes."""
    occupied = 0
    for slot in parking_slots:
        for car in vehicles:
            if check_overlap(slot, car):
                occupied += 1
                break
    return occupied


# MobileNet SSD setup (OpenCV DNN)
# Uses MobileNetSSD_deploy.prototxt and MobileNetSSD_deploy.caffemodel in the repo.
# This runs in parallel with the YOLO-based vehicle model so we can compare performance.
MOBILENET_PROTOTXT = "MobileNetSSD_deploy.prototxt"
MOBILENET_MODEL = "MobileNetSSD_deploy.caffemodel"

# PASCAL VOC / MobileNet SSD class IDs
MOBILENET_CLASSES = {
    2: "bicycle",
    6: "bus",
    7: "car",
    8: "motorbike",
    14: "train",
}

mobilenet_net = None

# Validate that the prototxt file looks like a Caffe model definition (not an HTML error page).
try:
    with open(MOBILENET_PROTOTXT, "r", encoding="utf-8", errors="ignore") as f:
        header = f.read(2048)
        if "<html" in header.lower() or "<!doctype" in header.lower():
            raise ValueError("Prototxt appears to be an HTML/error page rather than a Caffe prototxt file")

    mobilenet_net = cv2.dnn.readNetFromCaffe(MOBILENET_PROTOTXT, MOBILENET_MODEL)
except Exception as e:
    print("Warning: Failed to load MobileNet SSD model; MobileNet comparisons will be skipped.", e)
    print("To fix this, re-download 'MobileNetSSD_deploy.prototxt' and 'MobileNetSSD_deploy.caffemodel' from a trusted source (e.g., OpenCV model zoo)." )


def detect_vehicles_mobilenet(frame, conf_threshold: float = 0.3):
    """Returns a list of boxes [x1,y1,x2,y2] detected by MobileNet SSD.

    Uses the same slot list and occupancy logic as the YOLO side for fair comparison.
    """

    global mobilenet_net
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

        # Clip to image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        boxes.append([x1, y1, x2, y2])

    return boxes



# -----------------------------
# Open Video
# -----------------------------

video = cv2.VideoCapture("parking.mp4")

# Optional: hardcode slot rectangles (x1,y1,x2,y2) for your camera view.
# If this list is non-empty, the slot model is not used.
# Fill these in by hand or by using the annotation mode below.
manual_parking_slots = [
    # Example:
    # [100, 150, 220, 210],
]

# Annotation / slot editing helpers
slot_annotation_mode = False
slot_tmp_pts = []

SLOTS_FILE = "slots.json"

try:
    import json
    with open(SLOTS_FILE, "r") as f:
        manual_parking_slots = json.load(f)
        print(f"Loaded {len(manual_parking_slots)} slots from {SLOTS_FILE}")
except Exception:
    pass


def mouse_callback(event, x, y, flags, param):
    global slot_annotation_mode, slot_tmp_pts, manual_parking_slots
    if not slot_annotation_mode:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        slot_tmp_pts.append((x, y))
        if len(slot_tmp_pts) == 2:
            x1, y1 = slot_tmp_pts[0]
            x2, y2 = slot_tmp_pts[1]
            manual_parking_slots.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
            slot_tmp_pts = []


cv2.namedWindow("Smart Parking System")
cv2.setMouseCallback("Smart Parking System", mouse_callback)

frame_id = 0

# Stats for comparison
yolo_total_detections = 0
mobilenet_total_detections = 0
yolo_total_time = 0
mobilenet_total_time = 0
yolo_total_occupied = 0
mobilenet_total_occupied = 0
frame_count = 0

while True:

    ret, frame = video.read()

    if not ret:
        break

    frame_id += 1

    # -----------------------------
    # Determine parking slots (model vs manual)
    # -----------------------------

    if len(manual_parking_slots) > 0:
        parking_slots = manual_parking_slots
    else:
        slot_results = slot_model(frame, conf=0.5)  # Lower confidence threshold

        parking_slots = []

        for r in slot_results:
            boxes = r.boxes.xyxy

            for box in boxes:
                x1,y1,x2,y2 = map(int, box)
                parking_slots.append([x1,y1,x2,y2])

        print(f"Detected {len(parking_slots)} parking slots")  # Debug print
        if frame_id == 1 and len(parking_slots) > 0:
            print(f"Sample slot box: {parking_slots[0]}")

    total_slots = len(parking_slots)


    # -----------------------------
    # Detect Vehicles with YOLO
    # -----------------------------

    yolo_start = time.perf_counter()
    # Run vehicle detection using the custom vehicle model (best .pt)
    # Increase image size / lower confidence so small/occluded cars can be detected.
    # If the black car is far/small, default settings may miss it.
    vehicle_results = vehicle_model(frame, conf=0.12, imgsz=640)
    yolo_time = time.perf_counter() - yolo_start

    vehicles = []

    # Only treat vehicle-like classes as relevant for parking occupancy (exclude pedestrians/etc.)
    # Classes are based on the custom model in best .pt
    VEHICLE_CLASS_IDS = {2, 3, 4, 5, 6, 7, 8, 9}  # bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor
    vehicle_names = getattr(vehicle_model, "names", {})

    for r in vehicle_results:
        boxes = r.boxes.xyxy
        classes = r.boxes.cls

        if frame_id == 1:
            print(f"Vehicle result counts: boxes={len(boxes)}, classes={len(classes)}")
            print(f" Vehicle class IDs: {[int(c) for c in classes]}" )

        for box, cls in zip(boxes, classes):
            cls = int(cls)

            if cls not in VEHICLE_CLASS_IDS:
                # Skip non-vehicle detections (e.g., train, traffic light)
                if frame_id == 1:
                    print(f" Skipping class {cls} ({vehicle_names.get(cls, 'unknown')})")
                continue

            x1, y1, x2, y2 = map(int, box)
            vehicles.append([x1, y1, x2, y2])

    # -----------------------------
    # Detect Vehicles with MobileNet
    # -----------------------------

    mobilenet_start = time.perf_counter()
    vehicles_mobilenet = detect_vehicles_mobilenet(frame)
    mobilenet_time = time.perf_counter() - mobilenet_start

    # Update stats
    frame_count += 1
    yolo_total_detections += len(vehicles)
    yolo_total_time += yolo_time
    mobilenet_total_detections += len(vehicles_mobilenet)
    mobilenet_total_time += mobilenet_time

    # Occupancy counts (same slots, different detectors)
    yolo_occupied = count_occupied_slots(parking_slots, vehicles)
    mobilenet_occupied = count_occupied_slots(parking_slots, vehicles_mobilenet)

    yolo_total_occupied += yolo_occupied
    mobilenet_total_occupied += mobilenet_occupied

    # Print stats every 60 frames
    if frame_id % 60 == 0 and frame_count > 0:
        avg_yolo_det = yolo_total_detections / frame_count
        avg_mobilenet_det = mobilenet_total_detections / frame_count
        avg_yolo_time_ms = yolo_total_time / frame_count * 1000
        avg_mobilenet_time_ms = mobilenet_total_time / frame_count * 1000

        print(f"Frame {frame_id} (avg): YOLO det={avg_yolo_det:.2f} time={avg_yolo_time_ms:.3f}ms | "
              f"MobileNet det={avg_mobilenet_det:.2f} time={avg_mobilenet_time_ms:.3f}ms")


    # Vehicle detection visualization removed for clarity

    # -----------------------------
    # Check Slot Occupancy
    # -----------------------------

    occupied_count = 0

    for slot in parking_slots:

        # Draw slot in blue first
        cv2.rectangle(frame, (slot[0], slot[1]), (slot[2], slot[3]), (255, 0, 0), 2)

        occupied = False

        for car in vehicles:

            if check_overlap(slot, car):
                occupied = True
                break


        x1,y1,x2,y2 = slot

        if occupied:
            color = (0,0,255)  # Red
            status_text = "Occupied"
            occupied_count += 1
        else:
            color = (0,255,0)  # Green
            status_text = "Vacant"

        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
        cv2.putText(frame, status_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


    # -----------------------------
    # Parking Statistics
    # -----------------------------

    total_slots = len(parking_slots)
    vacant_slots = total_slots - occupied_count

    print(f"Total Slots: {total_slots}, YOLO Occupied: {occupied_count}, Vacant: {vacant_slots}")  # Debug print
    print(f"MobileNet Occupied: {mobilenet_occupied} (using same slots)")
    import sys
    sys.stdout.flush()

    cv2.putText(frame,f"Total Slots: {total_slots}",(40,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

    cv2.putText(frame,f"Occupied: {occupied_count}",(40,80),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

    cv2.putText(frame,f"Vacant: {vacant_slots}",(40,120),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    # Show Frame

    cv2.imshow("Smart Parking System", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('a'):
        slot_annotation_mode = not slot_annotation_mode
        slot_tmp_pts = []
    if key == ord('r'):
        manual_parking_slots = []
        slot_tmp_pts = []
        print("Reset manual slots")
    if key == ord('s'):
        try:
            import json
            with open(SLOTS_FILE, "w") as f:
                json.dump(manual_parking_slots, f)
            print(f"Saved {len(manual_parking_slots)} slots to {SLOTS_FILE}")
        except Exception as e:
            print("Failed to save slots:", e)


video.release()
cv2.destroyAllWindows()

# Final stats
if frame_count > 0:
    avg_yolo_det = yolo_total_detections / frame_count
    avg_mobilenet_det = mobilenet_total_detections / frame_count
    avg_yolo_time_ms = yolo_total_time / frame_count * 1000
    avg_mobilenet_time_ms = mobilenet_total_time / frame_count * 1000

    print("\nFinal Comparison Results:")
    print(f"Total Frames Processed: {frame_count}")
    print(f"YOLO - Average Detections per Frame: {avg_yolo_det:.1f}, Average Time: {avg_yolo_time_ms:.1f}ms")
    print(f"MobileNet - Average Detections per Frame: {avg_mobilenet_det:.1f}, Average Time: {avg_mobilenet_time_ms:.3f}ms")

    # Occupancy comparison (same slot definitions)
    avg_yolo_occupied = yolo_total_occupied / frame_count
    avg_mobilenet_occupied = mobilenet_total_occupied / frame_count
    print(f"YOLO - Average Occupied Slots per Frame: {avg_yolo_occupied:.1f}")
    print(f"MobileNet - Average Occupied Slots per Frame: {avg_mobilenet_occupied:.1f}")

    # Simple accuracy proxy: higher detections + higher occupied slots (assuming more vehicles detected)
    # Note: No ground truth available, so accuracy is approximated by detection count / occupied slot count
    yolo_accuracy = avg_yolo_det
    mobilenet_accuracy = avg_mobilenet_det

    print(f"YOLO Accuracy (approx. detections): {yolo_accuracy:.1f}")
    print(f"MobileNet Accuracy (approx. detections): {mobilenet_accuracy:.1f}")
    print(f"YOLO Speed: {avg_yolo_time_ms:.3f}ms per frame")
    print(f"MobileNet Speed: {avg_mobilenet_time_ms:.3f}ms per frame")

    if yolo_accuracy > mobilenet_accuracy and avg_yolo_time_ms < avg_mobilenet_time_ms:
        print("Best Model: YOLO (higher accuracy and faster speed)")
    elif yolo_accuracy > mobilenet_accuracy:
        print("Best Model: YOLO (higher accuracy)")
    elif avg_yolo_time_ms < avg_mobilenet_time_ms:
        print("Best Model: YOLO (faster speed)")
    else:
        print("Best Model: Depends on priority (accuracy vs speed)")
else:
    print("No frames processed.")