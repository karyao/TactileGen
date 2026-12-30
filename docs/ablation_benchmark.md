# YOLO augmentation ablation benchmark

## Status

This is an unfinished benchmark plan. The [experiments guide](experiments.md#measured-clean-test-bar-detection)
records comparisons for the baseline, no-mosaic, and no-HSV checkpoints at
box-matching IoU 0.75 and 0.90. The IoU 0.5 and mAP runs requested below have
no results recorded here. Do not treat the commands as completed measurements.

## Original plan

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
   Record measured values when the remaining runs are complete.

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

## Commands for remaining runs

Run from the repository root. Create the virtual environment as shown in the
[README](../README.md#set-up-and-run-the-app), install the `model` extra, and
prepare the cleaned PlotQA split using [dataset setup](dataset_setup.md).
On macOS or Linux:

```bash
PY=.venv/bin/python
$PY -m pip install -e '.[model]'
$PY -m src.baseline.yolo_bars evaluate --weights models/best_no_mosaic.pt --data-root dataset_yolo_vbars_clean --split test --limit 8 --output-dir output/no_mosaic_smoke
$PY -m src.baseline.yolo_bars evaluate --weights models/best_no_hsv.pt --data-root dataset_yolo_vbars_clean --split test --limit 8 --output-dir output/no_hsv_smoke

$PY -m src.baseline.yolo_bars evaluate --weights models/best_no_mosaic.pt --data-root dataset_yolo_vbars_clean --split test --output-dir output/no_mosaic_test
$PY -m src.baseline.yolo_bars validate --weights models/best_no_mosaic.pt --data-root dataset_yolo_vbars_clean --split test --output-dir output/no_mosaic_map_test
$PY -m src.baseline.yolo_bars evaluate --weights models/best_no_hsv.pt --data-root dataset_yolo_vbars_clean --split test --output-dir output/no_hsv_test
$PY -m src.baseline.yolo_bars validate --weights models/best_no_hsv.pt --data-root dataset_yolo_vbars_clean --split test --output-dir output/no_hsv_map_test
```

## Recorded results and gaps

The [strict-IoU comparisons](experiments.md#measured-clean-test-bar-detection)
are recorded elsewhere. IoU 0.5 and mAP results for the two ablation
checkpoints are not published in this repository.
