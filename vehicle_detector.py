import cv2
from ultralytics import YOLO

# Load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

# Open parking video
cap = cv2.VideoCapture("parking_video.mp4")

vehicle_classes = [2,3,5,7] 
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Run YOLO detection
    results = model(frame)

    vehicle_count = 0

    for r in results:

        boxes = r.boxes.xyxy
        classes = r.boxes.cls

        for box, cls in zip(boxes, classes):

            cls = int(cls)

            # Detect only vehicles
            if cls in vehicle_classes:

                x1, y1, x2, y2 = map(int, box)

                vehicle_count += 1

                # Draw bounding box
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

                cv2.putText(frame,"Vehicle",
                            (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0,255,0),
                            2)

    # Display vehicle count
    cv2.putText(frame,
                f"Vehicles Detected: {vehicle_count}",
                (30,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,255,255),
                2)

    cv2.imshow("Vehicle Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()