# Reference Mask Annotation Protocol

Create reference masks from the cropped images in `data/annotation/`. Use solid
white (`255`) for the foreground and solid black (`0`) for the background. Save
each mask as a PNG with the same filename in `data/masks/`.

Do not view a pipeline mask while drawing the corresponding reference mask. This
keeps the evaluation independent of the method being measured.

| Image | Foreground definition | Evaluation mode |
| --- | --- | --- |
| `cornflakes_40x.png` | Dark cornflake fragments only. | `--invert` |
| `cornflakes_100x_a.png` | Dark cornflake regions only; exclude circular bubble-like artifacts and the `100x` overlay. | `--invert` |
| `dried_fruit_chips_a.png` | Bright surface regions of the dried fruit chips. | Default |
| `dried_fruit_chips_c.png` | Light-colored surface strips only; exclude the bright reflection in the upper-right area. | Default |

Start with `cornflakes_40x.png`. The boundary in `cornflakes_100x_a.png` is less
distinct, so annotate it only after the foreground convention is clear.

If time permits, two annotators should independently draw one shared image. Any
substantial disagreement should be reported as a limitation of the reference
mask rather than resolved by changing the pipeline output.

## Score commands

```bash
python scripts/compare_methods.py --invert --pattern "cornflakes*"
python scripts/compare_methods.py --pattern "dried*"
```

The resulting CSV files are saved in `results/`. Report results as observations
for this annotated sample only, not as a general claim that one enhancement
method is universally superior.
