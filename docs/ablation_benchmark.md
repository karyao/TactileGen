# YOLO augmentation ablation benchmark

## Status

The full benchmark was rerun on December 30, 2026. All three checkpoints were
scored on the same 11,242 cleaned PlotQA test charts. The earlier measurements
in the [experiments guide](experiments.md#measured-clean-test-bar-detection)
remain unchanged; the tables below report this rerun.

## Original plan (completed)

Compare the existing vertical-bar baseline with checkpoints trained without
mosaic augmentation and without HSV augmentation. Use the same cleaned PlotQA
test split (`dataset_yolo_vbars_clean`, 11,242 images) for every model.

1. Verify that the two checkpoint files are distinct and that their embedded
   training arguments identify the expected ablation.
2. Smoke-test each checkpoint on eight test images with the project's evaluator.
3. Run full `evaluate` for each checkpoint: vertical-bar precision, recall, F1,
   and exact bar-count accuracy at confidence 0.25 and box IoU 0.5.
4. Run full `validate` for each checkpoint: overall mAP50, overall mAP50–95,
   and vertical-bar mAP50–95.
5. Compare the reports with the existing baseline using the same test split.

The original baseline reports were written to `output/yolo_test/metrics.json`
and `output/yolo_map_test/metrics.json`. The ignored `output/` directory is not
included in a fresh clone; the measured baseline values are in the
[experiments guide](experiments.md#measured-clean-test-bar-detection). Each
ablation command uses its own output directory to prevent overwrites. A
training argument pointing to a cleaned dataset is useful provenance but
cannot, by itself, prove that the test images were excluded from training.

The three checkpoints record the same cleaned-dataset path, YOLOv8s pretrained
model, 50 epochs, seed 0, image size 640, and batch size 16. Their saved
augmentation settings differ as intended: the baseline has mosaic 1.0 and HSV
(0.015, 0.7, 0.4); `no_mosaic` has mosaic 0 with the baseline HSV settings;
`no_hsv` has mosaic 1.0 with all three HSV values at 0.

## Reproduce the benchmark

Run from the repository root. Create the virtual environment as shown in the
[README](../README.md#set-up-and-run-the-app), install the `model` extra, and
prepare the cleaned PlotQA split using [dataset setup](dataset_setup.md).
The commands below use MPS on Apple Silicon. Change `--device` for your machine.
On macOS or Linux:

```bash
PY=.venv/bin/python
$PY -m pip install -e '.[model]'
run_model() {
  name=$1
  weights=$2
  $PY -m src.baseline.yolo_bars evaluate \
    --weights "$weights" --data-root dataset_yolo_vbars_clean \
    --split test --limit 8 --device mps \
    --output-dir "output/${name}_smoke"
  $PY -m src.baseline.yolo_bars evaluate \
    --weights "$weights" --data-root dataset_yolo_vbars_clean \
    --split test --batch 16 --device mps \
    --match-iou 0.5 --match-iou 0.75 --match-iou 0.9 \
    --output-dir "output/${name}_test"
  $PY -m src.baseline.yolo_bars validate \
    --weights "$weights" --data-root dataset_yolo_vbars_clean \
    --split test --batch 16 --device mps \
    --output-dir "output/${name}_map_test"
}
run_model baseline models/yolo_vbars/best.pt
run_model no_mosaic models/best_no_mosaic.pt
run_model no_hsv models/best_no_hsv.pt
```

## Measured results: December 30, 2026

The official PlotQA test split was converted to vertical-bar labels. Cleanup
kept all 11,242 test charts and removed none. No train or validation images
were used in this rerun. Each model used the same test labels, image size 640,
batch size 16, MPS device, confidence 0.25, and NMS IoU 0.70. The runtime was
Python 3.12.4, PyTorch 2.16.0, and Ultralytics 8.4.266. The code was commit
`44451dee4eea1b18dfeb1380e21dfbba5c698a05` before these results were added.

One-to-one vertical-bar box matching:

| Model | Match IoU | Precision | Recall | F1 | Exact bar count |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.50 | 0.9918 | 0.9417 | 0.9661 | 0.7916 |
| No mosaic | 0.50 | 0.9924 | 0.9431 | 0.9671 | 0.7943 |
| No HSV | 0.50 | 0.9898 | 0.9421 | 0.9653 | 0.7903 |
| Baseline | 0.75 | 0.9830 | 0.9334 | 0.9575 | 0.7916 |
| No mosaic | 0.75 | 0.9846 | 0.9357 | 0.9595 | 0.7943 |
| No HSV | 0.75 | 0.9810 | 0.9337 | 0.9568 | 0.7903 |
| Baseline | 0.90 | 0.9557 | 0.9075 | 0.9310 | 0.7916 |
| No mosaic | 0.90 | 0.9572 | 0.9096 | 0.9328 | 0.7943 |
| No HSV | 0.90 | 0.9536 | 0.9077 | 0.9301 | 0.7903 |

Standard Ultralytics box validation on the same test split:

| Model | Overall mAP50 | Overall mAP50–95 | Vertical-bar mAP50–95 |
| --- | ---: | ---: | ---: |
| Baseline | 0.8296 | 0.8108 | 0.9275 |
| No mosaic | 0.8281 | 0.8057 | 0.9304 |
| No HSV | 0.8296 | 0.8069 | 0.9254 |

No mosaic had the highest bar F1, exact count, and vertical-bar mAP in this
rerun. The baseline had the highest overall mAP50–95. These scores measure
detection, not OCR, chart understanding, or tactile output. The checkpoints'
saved training arguments alone do not prove the test split was held out.
