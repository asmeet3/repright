from ultralytics import YOLO

model = YOLO("yolov8x.pt")

def detect_people(image):
    results = model(image)[0]
    boxes = []

    for box in results.boxes:
        if int(box.cls[0]) == 0:  # person
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            boxes.append((x1, y1, x2, y2))

    return boxes