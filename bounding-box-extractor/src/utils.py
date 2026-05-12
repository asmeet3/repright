def add_padding(box, img_shape, padding=20):
    x1, y1, x2, y2 = box
    h, w = img_shape[:2]

    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    return (x1, y1, x2, y2)