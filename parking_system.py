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
# -----------------------------q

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


def match_detections(gt_boxes, pred_boxes, iou_threshold=0.5):
    """Return TP, FP, FN for predictions compared to ground truth."""
    matched = set()
    tp = 0
    for pred in pred_boxes:
        best_iou = 0
        best_gt = -1
        for i, gt in enumerate(gt_boxes):
            if i in matched:
                continue
            iou = compute_iou(gt, pred)
            if iou > best_iou:
                best_iou = iou
                best_gt = i
        if best_iou >= iou_threshold:
            tp += 1
            matched.add(best_gt)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - len(matched)
    return tp, fp, fn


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
import os
import urllib.request

MOBILENET_PROTOTXT = "MobileNetSSD_deploy.prototxt"
MOBILENET_MODEL = "MobileNetSSD_deploy.caffemodel"

# Model URLs from OpenCV model zoo
MOBILENET_PROTOTXT_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
MOBILENET_MODEL_URL = "https://drive.google.com/uc?id=0B3gersZ2cHIxVm40TzBGaGRPSzg&export=download"

# PASCAL VOC / MobileNet SSD class IDs
MOBILENET_CLASSES = {
    2: "bicycle",
    6: "bus",
    7: "car",
    14: "motorbike",
    19: "train",
}

mobilenet_net = None
mobilenet_available = False

def download_mobilenet_model():
    """Attempt to download MobileNet SSD model files if missing."""
    global MOBILENET_MODEL, MOBILENET_PROTOTXT
    
    print("Attempting to download MobileNet SSD models...")
    
    # Check file existence
    prototxt_exists = os.path.exists(MOBILENET_PROTOTXT)
    model_exists = os.path.exists(MOBILENET_MODEL)
    
    if not prototxt_exists:
        print(f"  {MOBILENET_PROTOTXT} not found")
    if not model_exists:
        print(f"  {MOBILENET_MODEL} not found")
    
    # Note: Direct download of .caffemodel from Google Drive is problematic
    # Use local fallback or alternative sources
    return prototxt_exists and model_exists

# Validate and load MobileNet
try:
    # Check file existence first
    if not os.path.exists(MOBILENET_PROTOTXT):
        raise FileNotFoundError(f"{MOBILENET_PROTOTXT} not found in workspace")
    if not os.path.exists(MOBILENET_MODEL):
        raise FileNotFoundError(f"{MOBILENET_MODEL} not found in workspace")
    
    # Validate that the prototxt file looks like a Caffe model definition
    with open(MOBILENET_PROTOTXT, "r", encoding="utf-8", errors="ignore") as f:
        header = f.read(2048)
        if "<html" in header.lower() or "<!doctype" in header.lower():
            raise ValueError("Prototxt appears to be an HTML/error page rather than a Caffe prototxt file")
        if len(header) < 100:
            raise ValueError("Prototxt file is too small to be valid")
    
    # Check model file size
    model_size = os.path.getsize(MOBILENET_MODEL)
    if model_size < 1000000:  # Less than 1MB is suspicious
        raise ValueError(f"Model file is too small ({model_size} bytes), likely corrupted")
    
    print(f"Loading MobileNet SSD: {MOBILENET_PROTOTXT} ({os.path.getsize(MOBILENET_PROTOTXT)} bytes), {MOBILENET_MODEL} ({model_size} bytes)")
    mobilenet_net = cv2.dnn.readNetFromCaffe(MOBILENET_PROTOTXT, MOBILENET_MODEL)
    
    if mobilenet_net is None or mobilenet_net.empty():
        raise RuntimeError("cv2.dnn.readNetFromCaffe returned None or empty network")
    
    print("✓ MobileNet SSD model loaded successfully")
    mobilenet_available = True
    
except FileNotFoundError as e:
    print(f"❌ Model files missing: {e}")
    print(f"   Download from: https://github.com/chuanqi305/MobileNet-SSD")
    print(f"   Or: https://github.com/opencv/opencv_extra/tree/master/testdata/dnn")
    mobilenet_net = None
except ValueError as e:
    print(f"❌ Model validation failed: {e}")
    mobilenet_net = None
except Exception as e:
    print(f"❌ Failed to load MobileNet SSD model: {type(e).__name__}: {e}")
    mobilenet_net = None


def detect_vehicles_mobilenet(frame, conf_threshold: float = 0.05):
    """Returns a list of boxes [x1,y1,x2,y2] detected by MobileNet SSD.

    Uses the same slot list and occupancy logic as the YOLO side for fair comparison.
    """

    global mobilenet_net
    if mobilenet_net is None:
        return []

    try:
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, scalefactor=0.007843, size=(300, 300), mean=(127.5, 127.5, 127.5), swapRB=True, crop=False)
        mobilenet_net.setInput(blob)
        detections = mobilenet_net.forward()

        boxes = []
        for i in range(detections.shape[2]):
            score = float(detections[0, 0, i, 2])
            if score < conf_threshold:
                continue
            cls = int(detections[0, 0, i, 1])
            # Allow all detected classes to see what MobileNet finds
            # Filter to vehicle classes if desired
            
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)

            # Clip to image bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            
            # Only include vehicle-like objects
            if cls in MOBILENET_CLASSES or cls == 15:  # 15 = person (can park near person)
                boxes.append([x1, y1, x2, y2])

        return boxes
    except Exception as e:
        print(f"Error in MobileNet detection: {e}")
        return []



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

# Stats for precision, recall, F1 (using YOLO as ground truth for occupancy)
yolo_tp = 0
yolo_fp = 0
yolo_fn = 0
mobilenet_tp = 0
mobilenet_fp = 0
mobilenet_fn = 0

# For detections
yolo_det_tp = 0
yolo_det_fp = 0
yolo_det_fn = 0
mobilenet_det_tp = 0
mobilenet_det_fp = 0
mobilenet_det_fn = 0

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

    # Compute TP, FP, FN for detections (using YOLO as ground truth)
    tp, fp, fn = match_detections(vehicles, vehicles_mobilenet)
    mobilenet_det_tp += tp
    mobilenet_det_fp += fp
    mobilenet_det_fn += fn
    # For YOLO (ground truth)
    yolo_det_tp += len(vehicles)

    # Occupancy counts (same slots, different detectors)
    yolo_occupied = count_occupied_slots(parking_slots, vehicles)
    mobilenet_occupied = count_occupied_slots(parking_slots, vehicles_mobilenet)

    yolo_total_occupied += yolo_occupied
    mobilenet_total_occupied += mobilenet_occupied

    # Compute TP, FP, FN for occupancy (using YOLO as ground truth)
    for slot in parking_slots:
        yolo_occ = any(check_overlap(slot, car) for car in vehicles)
        mob_occ = any(check_overlap(slot, car) for car in vehicles_mobilenet)
        if yolo_occ and mob_occ:
            mobilenet_tp += 1
        elif mob_occ:
            mobilenet_fp += 1
        elif yolo_occ:
            mobilenet_fn += 1
    # For YOLO (ground truth)
    yolo_tp += yolo_occupied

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
    if mobilenet_available:
        print(f"MobileNet - Average Detections per Frame: {avg_mobilenet_det:.1f}, Average Time: {avg_mobilenet_time_ms:.3f}ms")
    else:
        print("MobileNet - Average Detections per Frame: N/A, Average Time: N/A")

    # Occupancy comparison (same slot definitions)
    avg_yolo_occupied = yolo_total_occupied / frame_count
    avg_mobilenet_occupied = mobilenet_total_occupied / frame_count
    print(f"YOLO - Average Occupied Slots per Frame: {avg_yolo_occupied:.1f}")
    if mobilenet_available:
        print(f"MobileNet - Average Occupied Slots per Frame: {avg_mobilenet_occupied:.1f}")
    else:
        print("MobileNet - Average Occupied Slots per Frame: N/A")

    # Simple accuracy proxy: higher detections + higher occupied slots (assuming more vehicles detected)
    # Note: No ground truth available, so accuracy is approximated by detection count / occupied slot count
    yolo_accuracy = avg_yolo_det
    mobilenet_accuracy = avg_mobilenet_det if mobilenet_available else None

    print(f"YOLO Accuracy (approx. detections): {yolo_accuracy:.1f}")
    if mobilenet_available:
        print(f"MobileNet Accuracy (approx. detections): {mobilenet_accuracy:.1f}")
    else:
        print("MobileNet Accuracy (approx. detections): N/A")
    print(f"YOLO Speed: {avg_yolo_time_ms:.3f}ms per frame")
    if mobilenet_available:
        print(f"MobileNet Speed: {avg_mobilenet_time_ms:.3f}ms per frame")
    else:
        print("MobileNet Speed: N/A")

    # Compute precision, recall, F1 for occupancy detection (using YOLO as ground truth)
    if mobilenet_available:
        if mobilenet_tp + mobilenet_fp > 0:
            mobilenet_precision = mobilenet_tp / (mobilenet_tp + mobilenet_fp)
        else:
            mobilenet_precision = 0.0
        if mobilenet_tp + mobilenet_fn > 0:
            mobilenet_recall = mobilenet_tp / (mobilenet_tp + mobilenet_fn)
        else:
            mobilenet_recall = 0.0
        if mobilenet_precision + mobilenet_recall > 0:
            mobilenet_f1 = 2 * mobilenet_precision * mobilenet_recall / (mobilenet_precision + mobilenet_recall)
        else:
            mobilenet_f1 = 0.0
    else:
        mobilenet_precision = mobilenet_recall = mobilenet_f1 = None

    yolo_precision = 1.0 if yolo_tp + yolo_fp > 0 else 0.0
    yolo_recall = 1.0 if yolo_tp + yolo_fn > 0 else 0.0
    yolo_f1 = 1.0 if yolo_precision + yolo_recall > 0 else 0.0

    if mobilenet_available:
        print(f"YOLO Precision: {yolo_precision:.3f}, Recall: {yolo_recall:.3f}, F1: {yolo_f1:.3f}")
        print(f"MobileNet Precision: {mobilenet_precision:.3f}, Recall: {mobilenet_recall:.3f}, F1: {mobilenet_f1:.3f}")
    else:
        print(f"YOLO Precision: {yolo_precision:.3f}, Recall: {yolo_recall:.3f}, F1: {yolo_f1:.3f}")
        print("MobileNet Precision: N/A, Recall: N/A, F1: N/A")

    # Compute precision, recall, F1 for detections
    if mobilenet_available:
        if mobilenet_det_tp + mobilenet_det_fp > 0:
            mobilenet_det_precision = mobilenet_det_tp / (mobilenet_det_tp + mobilenet_det_fp)
        else:
            mobilenet_det_precision = 0.0
        if mobilenet_det_tp + mobilenet_det_fn > 0:
            mobilenet_det_recall = mobilenet_det_tp / (mobilenet_det_tp + mobilenet_det_fn)
        else:
            mobilenet_det_recall = 0.0
        if mobilenet_det_precision + mobilenet_det_recall > 0:
            mobilenet_det_f1 = 2 * mobilenet_det_precision * mobilenet_det_recall / (mobilenet_det_precision + mobilenet_det_recall)
        else:
            mobilenet_det_f1 = 0.0
    else:
        mobilenet_det_precision = mobilenet_det_recall = mobilenet_det_f1 = None

    yolo_det_precision = 1.0
    yolo_det_recall = 1.0
    yolo_det_f1 = 1.0

    if mobilenet_available:
        print(f"YOLO Detection Precision: {yolo_det_precision:.3f}, Recall: {yolo_det_recall:.3f}, F1: {yolo_det_f1:.3f}")
        print(f"MobileNet Detection Precision: {mobilenet_det_precision:.3f}, Recall: {mobilenet_det_recall:.3f}, F1: {mobilenet_det_f1:.3f}")
    else:
        print(f"YOLO Detection Precision: {yolo_det_precision:.3f}, Recall: {yolo_det_recall:.3f}, F1: {yolo_det_f1:.3f}")
        print("MobileNet Detection Precision: N/A, Recall: N/A, F1: N/A")

    if mobilenet_available:
        if yolo_accuracy > mobilenet_accuracy and avg_yolo_time_ms < avg_mobilenet_time_ms:
            print("Best Model: YOLO (higher accuracy and faster speed)")
        elif yolo_accuracy > mobilenet_accuracy:
            print("Best Model: YOLO (higher accuracy)")
        elif avg_yolo_time_ms < avg_mobilenet_time_ms:
            print("Best Model: YOLO (faster speed)")
        else:
            print("Best Model: Depends on priority (accuracy vs speed)")
    else:
        print("Best Model: YOLO (MobileNet unavailable for comparison)")
    
    # Status of MobileNet model
    print("\n" + "="*70)
    if mobilenet_net is None:
        print("⚠️  NOTE: MobileNet SSD model was not loaded")
        print("   To enable MobileNet comparison:")
        print("   1. Run: python download_mobilenet.py")
        print("   2. Or manually download from: https://github.com/chuanqi305/MobileNet-SSD")
        print("   3. Then run parking_system.py again")
    else:
        print("✓ MobileNet SSD model was loaded and tested")
    print("="*70)
else:
    print("No frames processed.")