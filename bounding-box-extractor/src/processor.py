import cv2
import os
from .detector import detect_people

def process_image(image, output_dir, image_name):
    boxes = detect_people(image)

    boxes = sorted(boxes, key=lambda x: x[0])  # left → right

    paths = []

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        crop = image[y1:y2, x1:x2]

        path = os.path.join(output_dir, f"{image_name}_p{i+1}.jpg")
        cv2.imwrite(path, crop)

        paths.append(path)

    return paths