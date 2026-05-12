import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import zipfile

st.set_page_config(layout="wide")

# ---------------- SIDEBAR ---------------- #
st.sidebar.title("Controls")

uploaded_files = st.sidebar.file_uploader(
    "Upload Images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

transform_option = st.sidebar.selectbox("Select Transformation", [
    "Stretch Height",
    "Stretch Width",
    "Horizontal Flip",
    "Rotate",
    "Perspective Transform",
])

# ---------------- SLIDERS ---------------- #

if transform_option == "Stretch Height":
    stretch_h_pct = st.sidebar.slider(
        "Stretch Height %",
        min_value=1,
        max_value=100,
        value=5,
        step=1,
        help="Percentage to increase image height"
    )

elif transform_option == "Stretch Width":
    stretch_w_pct = st.sidebar.slider(
        "Stretch Width %",
        min_value=1,
        max_value=100,
        value=10,
        step=1,
        help="Percentage to increase image width"
    )

elif transform_option == "Rotate":
    rotation_angle = st.sidebar.slider(
        "Rotation Angle (°)",
        min_value=-180,
        max_value=180,
        value=5,
        step=1,
        help="Positive = counter-clockwise, Negative = clockwise"
    )

elif transform_option == "Perspective Transform":
    st.sidebar.markdown("### Perspective Side")

    perspective_side = st.sidebar.selectbox(
        "Select Side to Narrow",
        ["Top", "Bottom", "Left", "Right"],
        help=(
            "Top   → narrows the image from the top edge\n"
            "Bottom → narrows the image from the bottom edge\n"
            "Left  → narrows the image from the left edge\n"
            "Right → narrows the image from the right edge"
        )
    )

    perspective_pct = st.sidebar.slider(
        "Narrowing Amount %",
        min_value=-50,
        max_value=50,
        value=5,
        step=1,
        help=(
            "Positive → narrows the selected side inward\n"
            "Negative → widens the selected side outward"
        )
    )

   

preview = st.sidebar.checkbox("Enable Preview", value=True)
process_btn = st.sidebar.button("Process Images")

# ---------------- FUNCTIONS ---------------- #

def read_image(file):
    image = Image.open(file).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

def stretch_height(img, pct):
    h, w = img.shape[:2]
    new_h = int(h * (1 + pct / 100))
    return cv2.resize(img, (w, new_h))

def stretch_width(img, pct):
    h, w = img.shape[:2]
    new_w = int(w * (1 + pct / 100))
    return cv2.resize(img, (new_w, h))

def rotate(img, angle):
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h))

def perspective_transform(img, side, pct):
    
    h, w = img.shape[:2]

    offset_x = int(pct / 100 * w)
    offset_y = int(pct / 100 * h)

    # Default: corners stay at original positions
    tl = [0,     0    ]
    tr = [w - 1, 0    ]
    bl = [0,     h - 1]
    br = [w - 1, h - 1]

    if side == "Top":
        # Move TL rightward and TR leftward → top edge narrows
        tl[0] += offset_x
        tr[0] -= offset_x

    elif side == "Bottom":
        # Move BL rightward and BR leftward → bottom edge narrows
        bl[0] += offset_x
        br[0] -= offset_x

    elif side == "Left":
        # Move TL downward and BL upward → left edge narrows
        tl[1] += offset_y
        bl[1] -= offset_y

    elif side == "Right":
        # Move TR downward and BR upward → right edge narrows
        tr[1] += offset_y
        br[1] -= offset_y

    # pyrefly: ignore [bad-argument-type]
    src = np.float32([
        [0,     0    ],
        [w - 1, 0    ],
        [0,     h - 1],
        [w - 1, h - 1],
    ])

    # pyrefly: ignore [bad-argument-type]
    dst = np.float32([tl, tr, bl, br])

    # pyrefly: ignore [no-matching-overload]
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        img, matrix, (w, h),
        borderMode=cv2.BORDER_REPLICATE
    )

def apply_transform(img):
    if transform_option == "Stretch Height":
        return stretch_height(img, stretch_h_pct)
    elif transform_option == "Stretch Width":
        return stretch_width(img, stretch_w_pct)
    elif transform_option == "Horizontal Flip":
        return cv2.flip(img, 1)
    elif transform_option == "Rotate":
        return rotate(img, rotation_angle)
    elif transform_option == "Perspective Transform":
        return perspective_transform(img, perspective_side, perspective_pct)
    return img

# ---------------- STATE ---------------- #

if "processed_images" not in st.session_state:
    st.session_state.processed_images = []

# ---------------- PROCESS ---------------- #

if process_btn:
    if not uploaded_files:
        st.warning("Please upload images first.")
    else:
        st.session_state.processed_images = []

        for file in uploaded_files:
            img = read_image(file)
            transformed = apply_transform(img)

            transformed_rgb = cv2.cvtColor(transformed, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(transformed_rgb)

            st.session_state.processed_images.append(
                (file.name, img, pil_img)
            )

# ---------------- DISPLAY ---------------- #

st.title("Image Augmentation Tool")

if st.session_state.processed_images and preview:
    st.subheader("Before vs After Comparison")

    for name, original, transformed in st.session_state.processed_images:
        col1, col2 = st.columns(2)

        with col1:
            st.image(
                cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
                caption=f"Original: {name}",
                use_container_width=True
            )

        with col2:
            st.image(
                transformed,
                caption=f"Augmented: {name}",
                use_container_width=True
            )

# ---------------- DOWNLOAD ---------------- #

if st.session_state.processed_images:
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, "w") as zip_file:
        for name, _, img in st.session_state.processed_images:
            img_bytes = io.BytesIO()
            img.save(img_bytes, format="PNG")
            zip_file.writestr(f"aug_{name}", img_bytes.getvalue())

    st.download_button(
        label="📥 Download Augmented Images",
        data=zip_buffer.getvalue(),
        file_name="augmented_images.zip",
        mime="application/zip"
    )
