import streamlit as st
import numpy as np
import cv2
from PIL import Image
from src.pipeline import FoodQualityPipeline

st.set_page_config(page_title="Dry Food Image Processing", layout="wide")

st.title("🔬 Dry Food Image Enhancement and Segmentation")
st.markdown(
    "A classical image-processing demonstration that makes intensity-based regions "
    "in dry-food images easier to inspect."
)

# Sidebar: pipeline parameters
st.sidebar.header("⚙️ Pipeline Parameters")
blur_ksize = st.sidebar.slider("Gaussian Blur Kernel", min_value=1, max_value=15, value=5, step=2)
open_ksize = st.sidebar.slider("Morphological Opening Kernel", min_value=1, max_value=15, value=3, step=2)
close_ksize = st.sidebar.slider("Morphological Closing Kernel", min_value=1, max_value=15, value=5, step=2)
invert_mask = st.sidebar.checkbox(
    "Invert Binary Mask",
    help="Enable this when the structures of interest are darker than the background.",
)
crop_borders = st.sidebar.checkbox(
    "Crop Black Screenshot Borders",
    value=True,
    help="Remove predominantly black video or screenshot borders before processing.",
)

uploaded_file = st.file_uploader("Upload an Image (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Convert the uploaded file to OpenCV's BGR format.
    pil_image = Image.open(uploaded_file).convert("RGB")
    img_rgb = np.array(pil_image)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # Run the pipeline.
    pipeline = FoodQualityPipeline()
    results = pipeline.run(
        img_bgr,
        blur_ksize=blur_ksize,
        open_ksize=open_ksize,
        close_ksize=close_ksize,
        invert_mask=invert_mask,
        crop_borders=crop_borders,
    )

    # Show the three processing stages side by side.
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Original Image")
        st.image(results["original_rgb"], width="stretch")

    with col2:
        st.subheader("Enhanced Image")
        st.image(results["enhanced"], width="stretch", clamp=True)

    with col3:
        st.subheader("Binary Mask")
        st.image(results["final_mask"], width="stretch", clamp=True)

    with st.expander("Workflow and Limitation"):
        st.markdown(
            "**Workflow:** RGB → HSI intensity → histogram equalization → Otsu "
            "thresholding → morphological opening → morphological closing.\n\n"
            "**Limitation:** The mask only represents intensity-based regions. It is "
            "not validation or classification of mold, defects, or any material."
        )
else:
    st.info("Upload a food image above to begin the analysis.")
