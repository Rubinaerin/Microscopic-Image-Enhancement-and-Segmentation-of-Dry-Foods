# Microscopic Image Enhancement and Segmentation of Dry Foods

This project demonstrates a classical image-processing workflow for making
intensity-based regions in dry-food images easier to inspect. It follows the
project brief without identifying or classifying any material.

## Workflow

1. Convert the RGB image to HSI and use its intensity channel.
2. Apply histogram equalization to improve contrast.
3. Generate a binary mask with Otsu thresholding.
4. Apply morphological opening to reduce isolated noise.
5. Apply morphological closing to fill narrow gaps and connect nearby regions.
6. Compare the original image, enhanced image, and final binary mask.

## Project structure

```text
app.py                    Streamlit interactive demo
src/pipeline.py           Reusable image-processing pipeline
scripts/run_comparison.py Batch comparison-image generator
data/raw/                 Input JPG or PNG images, including microscopy samples
data/processed/           Generated comparison images
data/SOURCES.md           Source and permission record for supplied samples
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the interactive application

```bash
streamlit run app.py
```

Upload a JPG or PNG image and adjust the Gaussian blur, opening, and closing
kernel sizes in the sidebar. Enable **Invert Binary Mask** when darker
structures should be represented in white. The interface displays the original
image, the histogram-equalized intensity image, and the final binary mask.

**Crop Black Screenshot Borders** is enabled by default. It removes predominantly
black video or screenshot margins before enhancement and thresholding. Disable it
for intentionally dark images where an edge may contain relevant content.

## Generate comparison images in batch

Place input images anywhere under `data/raw/`, then run:

```bash
python scripts/run_comparison.py
```

The script saves a three-panel comparison image for every supported input in
`data/processed/`.

## Supplied microscopy samples

The repository includes cornflakes microscopy screenshots at 40x and 100x,
plus three dried fruit chips microscopy screenshots. Their source and permission
record are available in [`data/SOURCES.md`](data/SOURCES.md).

The screenshots contain video overlays and capture artifacts, including
magnification labels, circular field-of-view edges, air-bubble-like rings, and
occasional bright reflections. Their acquisition conditions were not controlled
by this project, so they are illustrative examples rather than experimental data.

## Limitation

The binary mask represents intensity-based regions only. It does not validate
or classify mold, defects, or any particular material. The example outputs
illustrate the processing workflow and are not experimental results.
