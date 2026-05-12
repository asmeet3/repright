from PIL import Image, ImageOps

def add_padding_and_make_square(img: Image.Image) -> Image.Image:
    width, height = img.size

    # Step 1: Add 10% padding on top and bottom
    pad_tb = int(0.10 * height)

    img_with_tb = ImageOps.expand(
        img,
        border=(0, pad_tb, 0, pad_tb),  # left, top, right, bottom
        fill="white"
    )

    new_width, new_height = img_with_tb.size

    # Step 2: Make square by padding left/right or top/bottom
    max_side = max(new_width, new_height)

    delta_w = max_side - new_width
    delta_h = max_side - new_height

    padding = (
        delta_w // 2,              # left
        delta_h // 2,              # top
        delta_w - (delta_w // 2),  # right
        delta_h - (delta_h // 2)   # bottom
    )

    square_img = ImageOps.expand(
        img_with_tb,
        border=padding,
        fill="white"
    )

    return square_img