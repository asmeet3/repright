import io
import zipfile
import numpy as np
import streamlit as st
from PIL import Image

# --- Page Config ---
st.set_page_config(
    page_title="Image Editor",
    page_icon="🖼️",
)

# --- Core Algorithm Functions ---
def build_brilliance_lut(strength: float) -> np.ndarray:
    lut = np.arange(256, dtype=np.float64)
    t = lut / 255.0
    
    shadow_weight = (1.0 - t) ** 2
    highlight_weight = t ** 2
    midtone_weight = 4.0 * t * (1.0 - t)
    
    shadow_delta = strength * 0.30 * shadow_weight
    highlight_delta = -strength * 0.25 * highlight_weight
    midtone_delta = strength * 0.05 * midtone_weight
    
    adjusted = np.clip(t + shadow_delta + highlight_delta + midtone_delta, 0.0, 1.0)
    return (adjusted * 255.0).astype(np.uint8)

def apply_brilliance_lut(img: Image.Image, lut: np.ndarray) -> Image.Image:
    img_ycbcr = img.convert("YCbCr")
    arr = np.array(img_ycbcr, dtype=np.uint8)
    arr[:, :, 0] = lut[arr[:, :, 0]]
    return Image.fromarray(arr, mode="YCbCr").convert("RGB")

def decrease_brilliance(img: Image.Image, strength: float) -> Image.Image:
    return apply_brilliance_lut(img.convert("RGB"), build_brilliance_lut(-strength))

def increase_exposure(img: Image.Image, strength: float) -> Image.Image:
    arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    gamma = 1.0 - strength * 0.55
    arr = np.clip(arr ** gamma, 0.0, 1.0)
    lift = strength * 0.15
    arr = np.clip(arr + lift, 0.0, 1.0)
    return Image.fromarray((arr * 255).astype(np.uint8))

# --- Helpers ---
def pil_to_bytes(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()

def build_zip(processed: list) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in processed:
            zf.writestr(item["filename"], item["data"])
    return buf.getvalue()

# --- Interface ---
st.title("Batch Image Editor")

with st.sidebar:
    st.header("Settings")
    feature = st.selectbox("Action", ["Decrease Brilliance", "Increase Exposure"])
    strength = st.slider("Strength", 0.05, 1.0, 0.5, 0.05)
    output_format = st.selectbox("Format", ["PNG", "JPEG", "WEBP"])
    show_preview = st.checkbox("Show Preview", value=True)

uploaded_files = st.file_uploader(
    "Upload Images", 
    type=["png", "jpg", "jpeg", "webp", "bmp"], 
    accept_multiple_files=True
)

if uploaded_files:
    if st.button("Process Images"):
        processed_items = []
        ext = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[output_format]
        
        progress_bar = st.progress(0)
        
        for i, uf in enumerate(uploaded_files):
            orig = Image.open(uf)
            
            if feature == "Decrease Brilliance":
                result = decrease_brilliance(orig, strength)
            else:
                result = increase_exposure(orig, strength)
            
            stem = uf.name.rsplit(".", 1)[0]
            img_bytes = pil_to_bytes(result, output_format)
            
            processed_items.append({
                "filename": f"{stem}_edited.{ext}",
                "data": img_bytes,
                "orig": orig,
                "result": result,
                "label": uf.name
            })
            progress_bar.progress((i + 1) / len(uploaded_files))
        
        st.success(f"Processed {len(processed_items)} images.")

        # --- Downloads ---
        if len(processed_items) == 1:
            st.download_button("Download Image", processed_items[0]["data"], processed_items[0]["filename"])
        else:
            st.download_button("Download ZIP", build_zip(processed_items), "edited_images.zip")

        # --- Preview ---
        if show_preview:
            st.divider()
            for item in processed_items:
                st.write(f"**File:** {item['label']}")
                col1, col2 = st.columns(2)
                col1.image(item["orig"], caption="Original", use_container_width=True)
                col2.image(item["result"], caption="Edited", use_container_width=True)
else:
    st.info("Please upload images to start.")