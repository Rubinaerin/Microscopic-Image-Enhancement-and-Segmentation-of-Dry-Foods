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
scripts/compare_methods.py IoU/Dice evaluation of enhancement methods
scripts/batch_process.py  Folder or ZIP batch QC processor
scripts/watch_folder.py   Automated folder watcher for new images
scripts/live_camera.py    Live USB camera or microscope QC preview
src/automation.py         Shared automation helpers
tests/                    Pytest unit tests
data/raw/                 Input JPG or PNG images, including microscopy samples
data/processed/           Generated comparison images
data/masks/               Hand-drawn binary reference masks (when available)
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

## Controlled presentation demo

For a short, repeatable live demonstration, use the following supplied images and
keep the listed settings. This avoids choosing an untested image during the
presentation.

| Image | Settings | Point to demonstrate |
| --- | --- | --- |
| `data/raw/microscopy/cornflakes_100x_a.png` | Crop borders **on**; invert mask **on** | Selecting darker structures as foreground |
| `data/raw/microscopy/dried_fruit_chips_a.png` | Crop borders **on**; invert mask **off** | Selecting brighter surface regions as foreground |

In the Streamlit app, upload one image at a time and use the default kernel
values (Gaussian 5, opening 3, closing 5). During the demonstration, point out
the original image, enhanced image, final mask, histogram, Otsu threshold, and
uncalibrated QC cards. The exported mask and CSV can then be downloaded directly
from the interface.

## Example result and QC output

The following comparison was generated from `cornflakes_100x_a.png` using the
batch reporting configuration: HSI intensity, CLAHE, bilateral denoising, Otsu
thresholding, and morphology. It is an illustrative processing result, not a
validated defect diagnosis.

![Original image, enhanced intensity image, and final binary mask for a 100x cornflakes sample](data/processed/compare_cornflakes_100x_a.png)

| Sample | Foreground mode | Segmented area | Regions | Largest region | Raw QC status |
| --- | --- | ---: | ---: | ---: | --- |
| `cornflakes_100x_a.png` | Bright | 52.24% | 34 | 47.57% | RISKLI* |
| `dried_fruit_chips_a.png` | Bright | 37.53% | 90 | 26.76% | RISKLI* |

\*The raw QC status uses an exploratory 5% mask-area threshold. It is not
calibrated against manually annotated reference masks and must not be interpreted
as a food-safety decision.

## Generate comparison images in batch

Place input images anywhere under `data/raw/`, then run:

```bash
python scripts/run_comparison.py
```

The script saves a three-panel comparison image for every supported input in
`data/processed/`.

## Compare enhancement methods

The project includes a script to compare no equalization, histogram
equalization, and CLAHE against hand-drawn reference masks using IoU and Dice.

First, export the cropped microscopy images to annotate:

```bash
python scripts/compare_methods.py --prepare
```

Open three or four images from `data/annotation/` in an image editor. Draw the
chosen foreground in solid white and the background in solid black, then save
each mask with the same filename under `data/masks/`. Draw masks without
consulting the pipeline output to avoid bias.

Use the image-specific foreground definitions in
[`data/ANNOTATION_PROTOCOL.md`](data/ANNOTATION_PROTOCOL.md) to keep annotations
consistent.

Compute the scores with white representing bright structures:

```bash
python scripts/compare_methods.py
```

Use `--invert` when the reference foreground represents darker structures.
Cornflakes and dried fruit chips can be scored separately when they use
different foreground definitions:

```bash
python scripts/compare_methods.py --invert --pattern "cornflakes*"
python scripts/compare_methods.py --pattern "dried*"
```

The script saves score tables to `results/`. These scores describe only the
annotated sample; do not claim general method superiority from this small set.

### Preliminary reference-mask evaluation

Two cornflakes microscopy images were manually annotated following the
[annotation protocol](data/ANNOTATION_PROTOCOL.md). The aggregate output is
available in [`results/scores_dark_cornflakes.csv`](results/scores_dark_cornflakes.csv).

| Method | Mean IoU | Mean Dice |
| --- | ---: | ---: |
| No enhancement | **0.370** | **0.494** |
| Histogram equalization | 0.303 | 0.428 |
| CLAHE | 0.367 | 0.475 |

On the clearer `cornflakes_40x.png` sample, CLAHE achieved the best score
(IoU 0.640; Dice 0.781). The more ambiguous `cornflakes_100x_a.png` sample
had low scores for every method because of diffuse boundaries and screenshot
artifacts. Therefore, these preliminary two-image averages should be read as
an illustration of sensitivity to image quality, not as a general ranking of
enhancement methods.

## Batch processing and folder automation

Process every supported image in a folder:

```bash
python scripts/batch_process.py --input data/raw/microscopy
```

Process a ZIP archive without extracting it manually:

```bash
python scripts/batch_process.py --input incoming_images.zip --output results/batch_run
```

Each run saves binary masks under the selected output directory and a
`batch_qc_summary.csv` containing the `run_with_details(...)` QC metrics.

To process images automatically as they are copied into a folder:

```bash
python scripts/watch_folder.py --watch-dir incoming --output results/watched
```

The watcher processes newly created or moved JPG and PNG files. Press `Ctrl+C`
to stop it.

## Live camera or microscope feed

Connect a USB microscope or camera, then run:

```bash
python scripts/live_camera.py --camera 0
```

The live preview displays FPS, the uncalibrated QC status, and mask ratio.
Press `S` to save the current camera frame and binary mask in `data/snapshots/`.
Press `Q` or `Esc` to close the preview. Try another camera index such as `1`
if the default camera is unavailable.

## Tests

```bash
pytest
```

The tests cover HSI edge handling, black-border cropping, the
`run_with_details(...)` result contract, and batch output generation.

## Docker

Start the Streamlit app and folder watcher together:

```bash
docker compose up --build
```

Open `http://localhost:8501` for the app. Copy images into `incoming/` to have
the watcher process them automatically. Batch results are written to `results/`.

## Architecture

```mermaid
flowchart LR
    A[Image / ZIP / Camera] --> B[Input adapters]
    B --> C[FoodQualityPipeline.run_with_details]
    C --> D[Enhanced image]
    C --> E[Binary mask]
    C --> F[Metrics and regions]
    E --> G[Batch masks / live preview]
    F --> H[CSV / PDF reports]
    I[Streamlit app] --> C
    J[Folder watcher] --> B
```

## Development log

| Week | Scope | Deliverable |
| --- | --- | --- |
| 1 | Core classical pipeline | HSI conversion, histogram equalization, Otsu, morphology |
| 2 | Interactive demonstration | Streamlit parameter controls and comparison outputs |
| 3 | QC reporting | Mask ratio, contour metrics, CSV and PDF exports |
| 4 | Method comparison | CLAHE/denoising options and batch comparison outputs |
| 5 | Automation | Folder/ZIP batch processing and watchdog integration |
| 6 | Live operation | OpenCV camera stream, FPS overlay, snapshot saving |
| 7 | Region descriptors | Hue, intensity variation, circularity, and basic categories |
| 8 | Delivery | Pytest suite, Docker setup, architecture diagram, and documentation |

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
