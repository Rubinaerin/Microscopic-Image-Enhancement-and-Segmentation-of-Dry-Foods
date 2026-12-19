import streamlit as st
import numpy as np
import cv2
import matplotlib.pyplot as plt
import csv
from io import StringIO
from pathlib import Path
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
    results = pipeline.run_with_details(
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

    st.subheader("Processing Details")
    detail_col1, detail_col2 = st.columns(2)
    with detail_col1:
        st.markdown("**HSI Intensity Channel**")
        st.image(
            results["intensity"],
            caption="Intensity component used for enhancement and thresholding.",
            width="stretch",
            clamp=True,
        )
    with detail_col2:
        st.markdown("**Otsu Mask Before Morphology**")
        st.image(
            results["otsu_mask"],
            caption="Initial threshold result before noise removal and gap filling.",
            width="stretch",
            clamp=True,
        )

    st.subheader("Histogram Comparison")
    figure, axis = plt.subplots(figsize=(10, 3.2))
    axis.hist(
        results["intensity"].ravel(), bins=256, range=(0, 256),
        color="#64748b", alpha=0.65, label="Original intensity"
    )
    axis.hist(
        results["enhanced"].ravel(), bins=256, range=(0, 256),
        color="#dc2626", alpha=0.45, label="Enhanced intensity"
    )
    axis.axvline(
        results["otsu_threshold"], color="#111827", linestyle="--",
        label=f"Otsu threshold: {results['otsu_threshold']:.1f}"
    )
    axis.set(xlim=(0, 255), xlabel="Pixel intensity", ylabel="Pixel count")
    axis.legend()
    axis.grid(alpha=0.2)
    st.pyplot(figure, width="stretch")
    plt.close(figure)

    st.subheader("Quality-Control Summary")
    metrics = results["metrics"]
    metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
    metric_col1.metric("QC Status", str(metrics["qc_status"]))
    metric_col2.metric("Segmented Area", f"{metrics['anomaly_ratio_pct']:.2f}%")
    metric_col3.metric("Regions", int(metrics["contour_count"]))
    metric_col4.metric("Largest Region", f"{metrics['largest_contour_pct']:.2f}%")
    metric_col5.metric("Otsu Threshold", f"{results['otsu_threshold']:.1f}")

    st.caption(
        "QC status and segmented-area values are exploratory because threshold calibration "
        "with manually annotated reference masks has not yet been completed."
    )

    safe_stem = Path(uploaded_file.name).stem.replace(" ", "_")
    mask_ok, mask_png = cv2.imencode(".png", results["final_mask"])
    if not mask_ok:
        st.error("The binary mask could not be encoded for download.")
    else:
        download_col1, download_col2 = st.columns(2)
        with download_col1:
            st.download_button(
                "Download Binary Mask (PNG)",
                data=mask_png.tobytes(),
                file_name=f"{safe_stem}_binary_mask.png",
                mime="image/png",
                width="stretch",
            )

        qc_row = {
            "source_file": uploaded_file.name,
            "otsu_threshold": round(results["otsu_threshold"], 2),
            **metrics,
        }
        csv_buffer = StringIO()
        writer = csv.DictWriter(csv_buffer, fieldnames=qc_row.keys())
        writer.writeheader()
        writer.writerow(qc_row)
        with download_col2:
            st.download_button(
                "Download QC Summary (CSV)",
                data=csv_buffer.getvalue().encode("utf-8-sig"),
                file_name=f"{safe_stem}_qc_summary.csv",
                mime="text/csv",
                width="stretch",
            )

    with st.expander("Detected Region Details"):
        if results["regions"]:
            st.dataframe(results["regions"], width="stretch", hide_index=True)
        else:
            st.info("No regions above the minimum area threshold were detected.")

    with st.expander("Workflow and Limitation"):
        st.markdown(
            "**Workflow:** RGB → HSI intensity → histogram equalization → Otsu "
            "thresholding → morphological opening → morphological closing.\n\n"
            "**Limitation:** The mask only represents intensity-based regions. It is "
            "not validation or classification of mold, defects, or any material."
        )
else:
    st.info("Upload a food image above to begin the analysis.")
