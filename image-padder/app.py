import streamlit as st
from PIL import Image
import io
import zipfile

# pyrefly: ignore [missing-import]
from utils import add_padding_and_make_square

st.set_page_config(page_title="Image Padding Tool", layout="centered")

st.title("🖼️ Image Padding & Squaring Tool")
st.write("Upload multiple images. The app will add 10% top/bottom padding and make them square.")

uploaded_files = st.file_uploader(
    "Upload Images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:
    processed_images = []

    for file in uploaded_files:
        img = Image.open(file).convert("RGB")

        processed = add_padding_and_make_square(img)

        buffer = io.BytesIO()
        processed.save(buffer, format="PNG")
        buffer.seek(0)

        processed_images.append((file.name, buffer))

        # Preview
        st.image(processed, caption=f"Processed: {file.name}", use_container_width=True)

    # Create ZIP for download
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        for name, img_buffer in processed_images:
            zf.writestr(f"processed_{name}.png", img_buffer.read())

    zip_buffer.seek(0)

    st.download_button(
        label="📦 Download All as ZIP",
        data=zip_buffer,
        file_name="processed_images.zip",
        mime="application/zip"
    )
