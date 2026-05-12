import streamlit as st
import os
import zipfile
from io import BytesIO
from PIL import Image
import numpy as np
import cv2

from src.processor import process_image

# ---------------------------
# Config
# ---------------------------
st.set_page_config(page_title="Squat Person Extractor", layout="wide")

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------
# Helper: zip outputs
# ---------------------------
def create_zip(file_paths):
    zip_buffer = BytesIO()

    with zipfile.ZipFile(zip_buffer, "w") as zip_file:
        for file_path in file_paths:
            zip_file.write(file_path, os.path.basename(file_path))

    zip_buffer.seek(0)
    return zip_buffer


# ---------------------------
# UI
# ---------------------------
st.title("🏋️ Squat Person Extractor")
st.write("Upload images → detect people → get individual crops")

uploaded_files = st.file_uploader(
    "Upload images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

# ---------------------------
# Processing
# ---------------------------
all_outputs = []

if uploaded_files:
    progress_bar = st.progress(0)
    total_files = len(uploaded_files)

    for idx, uploaded_file in enumerate(uploaded_files):
        st.divider()
        st.subheader(f"Processing: {uploaded_file.name}")

        # Load image
        pil_image = Image.open(uploaded_file).convert("RGB")
        st.image(pil_image, caption="Original Image", use_container_width=True)

        # Convert PIL → OpenCV
        image = np.array(pil_image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        image_name = os.path.splitext(uploaded_file.name)[0]

        # Run processing
        output_paths = process_image(image, OUTPUT_DIR, image_name)

        if len(output_paths) == 0:
            st.warning("No people detected.")
            continue

        st.success(f"Detected {len(output_paths)} people")

        # Display crops
        cols = st.columns(len(output_paths))
        for i, path in enumerate(output_paths):
            cols[i].image(path, caption=f"Person {i+1}")

        all_outputs.extend(output_paths)

        # Update progress
        progress_bar.progress((idx + 1) / total_files)

    st.divider()

    # ---------------------------
    # Download section
    # ---------------------------
    if all_outputs:
        zip_buffer = create_zip(all_outputs)

        st.download_button(
            label="📦 Download All Cropped Images (ZIP)",
            data=zip_buffer,
            file_name="cropped_people.zip",
            mime="application/zip"
        )

    st.success("✅ Processing complete!")