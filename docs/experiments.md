# Experiments and reproduction

This guide records inference and evaluation commands for [TactileGen](../README.md).
Run them from the repository root. For PlotQA downloads and preparation, follow
[dataset setup](dataset_setup.md); the data is not included in this repository.

## Architecture

Dataset preparation supports the experiments below. The app and image-to-SVG
command use a bundled checkpoint, so they do not need PlotQA. The SVG pages
still need review before embossing.

```mermaid
flowchart LR
    A["PlotQA data"] --> B["Prepare and clean YOLO splits"]
    B --> C["Detector training experiments"]

    D["Chart image"] --> E["YOLO detection"]
    F["Bundled checkpoint"] --> E
    E --> G["Resolve bar orientation"]
    G --> H["OCR and legend matching"]
    D --> H
    H --> I["Reconstruct bar chart"]
    I --> J["Check and correct chart text"]
    J --> K["Tactile layout and rule checks"]
    K --> L["SVG pages for review"]
```

The OpenCV predictors and evaluators provide a separate chart-detection
benchmark. See [chart stage contracts](contracts.md) for the current data
formats between stages.

## Trained YOLO detector baseline

The checkpoint at `models/yolo_vbars/best.pt` can run on this machine; it does
not require the original training computer. Install its runtime in a Python
environment (Python 3.12 is supported here):

```bash
python3.12 -m pip install -e '.[model]'
```

Smoke-test one image. The command writes a `DetectionFrame` JSON file and an
overlay with predicted vertical bars:

```bash
python3.12 -m src.baseline.yolo_bars predict --image dataset_yolo_vbars_clean/images/test/22415.png --source-key test/22415.png --output-dir output/yolo_prediction
```

Single-image prediction uses a confidence threshold of `0.25` and an NMS IoU
threshold of `0.70`. Override them with `--confidence` and `--nms-iou` when
needed. NMS IoU controls duplicate suppression; it is separate from the `0.5`
ground-truth box-matching IoU used by the evaluator below.

Score the checkpoint on the cleaned test split with the same IoU 0.5,
one-to-one bar matching used by the OpenCV baseline. The fixed confidence
threshold is 0.25; `--limit 8` gives a quick smoke test before the full run.
The evaluator saves `metrics.json`, eight contract JSON examples, and eight
overlays.

Pass `--match-iou` to change the ground-truth box-matching threshold. Repeat
the flag to score several thresholds from the same inference pass; in that
case, `metrics.json` contains a `matching_results` list.

```bash
python3.12 -m src.baseline.yolo_bars evaluate --data-root dataset_yolo_vbars_clean --split test --weights models/yolo_vbars/best.pt --match-iou 0.75 --match-iou 0.90 --output-dir output/yolo_test_strict
```

```bash
python3.12 -m src.baseline.yolo_bars evaluate --data-root dataset_yolo_vbars_clean --split test --weights models/yolo_vbars/best.pt --output-dir output/yolo_test
```

For the OpenCV comparison, use the [vertical-bar baseline](#opencv-vertical-bar-baseline) below.

For standard detection mAP, run Ultralytics validation separately on the same
test split. Its mAP and the fixed-threshold bar metrics answer different
questions, so report both with their settings:

```bash
python3.12 -m src.baseline.yolo_bars validate --data-root dataset_yolo_vbars_clean --split test --weights models/yolo_vbars/best.pt --output-dir output/yolo_map_test
```

The checkpoint records `dataset_yolo_vbars_clean/data.yaml` as its training
dataset. Verify that provenance before treating the test score as held-out;
the embedded path alone does not prove which images were used in training.

### Measured clean-test bar detection

Both detectors were evaluated on all 11,242 cleaned test images with one-to-one
box matching at IoU 0.5. YOLO used confidence 0.25.

| Detector | Precision | Recall | F1 | Exact bar count |
| --- | ---: | ---: | ---: | ---: |
| OpenCV | 0.9537 | 0.7630 | 0.8477 | 0.4745 |
| YOLO `best.pt` | 0.9917 | 0.9416 | 0.9660 | 0.7917 |

Stricter one-to-one box matching on the same 11,242 images, with confidence
0.25 and NMS IoU 0.70 unchanged, produced:

| Model | Match IoU | Precision | Recall | F1 | Exact bar count |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO baseline | 0.75 | 0.9830 | 0.9333 | 0.9575 | 0.7917 |
| YOLO baseline | 0.90 | 0.9558 | 0.9075 | 0.9310 | 0.7917 |
| YOLO, no mosaic | 0.75 | **0.9846** | **0.9357** | **0.9595** | **0.7941** |
| YOLO, no mosaic | 0.90 | **0.9572** | **0.9097** | **0.9329** | **0.7941** |
| YOLO, no HSV | 0.75 | 0.9810 | 0.9337 | 0.9568 | 0.7903 |
| YOLO, no HSV | 0.90 | 0.9536 | 0.9077 | 0.9301 | 0.7903 |

Exact bar-count accuracy is independent of the matching threshold because it
compares prediction and label counts, not box overlap.

The machine-readable reports are `output/opencv_clean_test/metrics.json` and
`output/yolo_test/metrics.json`. These values measure bar detection; they do
not measure OCR, chart interpretation, or tactile rendering.

## Gemma chart extraction accuracy baseline

See the [Gemma PlotQA baseline](evaluations/gemma-plotqa-v3/baseline.md) for results
on vertical and horizontal bar charts, scoring rules, and the saved run outputs.

## OCR baseline against PlotQA text

The measured full-test results and interpretation are recorded in the
[Tesseract OCR baseline report](ocr_baseline.md).

The [OCR comparison](ocr_comparison.md) places the published Tesseract and
RapidOCR results side by side and summarizes the title-fix improvements.

The OCR evaluator reports two complementary tracks. The oracle track crops the
authoritative PlotQA text boxes and isolates recognition quality. The
end-to-end track runs the trained detector first, matches predicted text boxes
to same-role PlotQA boxes at IoU 0.5, and counts missed and spurious boxes in
the pipeline score. Exact duplicate PlotQA text annotations are removed before
scoring.

Install both model and OCR dependencies, then smoke-test ten cleaned test
images. Increase `--workers` when the local Tesseract installation can support
parallel subprocesses:

```bash
python3.12 -m pip install -e '.[model,ocr]'
python3.12 -m src.baseline.ocr evaluate \
  --annotations data/plotqa/test/annotations.json \
  --data-root dataset_yolo_vbars_clean \
  --weights models/yolo_vbars/best.pt \
  --limit 10 \
  --workers 2 \
  --output-dir output/ocr_test_smoke
```

Remove `--limit` for the full 11,242-image clean-test baseline. The command
writes aggregate and per-role exact-match, character-error-rate, and
word-error-rate metrics to `metrics.json`, plus one diagnostic row per region
to `regions.csv`. Normalized matching ignores case and repeated whitespace but
preserves punctuation and numeric symbols.

The scoring core accepts any implementation of the shared `OCRBackend`
protocol. Register another backend factory with
`src.baseline.ocr.register_engine()` to compare it using the same extraction,
matching, normalization, and report schema.

To compare the PP-OCRv6-small recognition model through RapidOCR's ONNX
Runtime backend, install its optional dependencies and select the registered
engine. RapidOCR text detection is disabled; both evaluator tracks continue to
use the PlotQA or YOLO boxes described above. The measured full-test results
are recorded in the [RapidOCR baseline report](rapidocr_baseline.md).

The final engine and title-fix deltas are summarized in the
[OCR comparison](ocr_comparison.md).

## Legend-to-bar matching accuracy

Legend matching has separate oracle and end-to-end tracks. The oracle track
uses authoritative PlotQA boxes and legend text to isolate OpenCV matching.
The end-to-end track runs YOLO and OCR first, then reports bar-detection and
final series-assignment metrics. Its per-bar diagnostics include OCR confidence,
but do not independently score legend detection or OCR recognition. Both tracks
write aggregate metrics to `metrics.json` and diagnostics to `assignments.csv`.

```bash
.venv/bin/python -m src.baseline.legend_matching evaluate \
  --annotations data/plotqa/val/annotations.json \
  --data-root dataset_yolo_vbars_clean \
  --split val \
  --track both \
  --limit 100 \
  --output-dir output/legend_matching_val_smoke
```

Use `calibrate` on validation data to compare the checked-in error and margin
grid. Never calibrate on the test split.

```bash
.venv/bin/python -m src.baseline.legend_matching calibrate \
  --annotations data/plotqa/val/annotations.json \
  --data-root dataset_yolo_vbars_clean \
  --split val \
  --output-dir output/legend_matching_calibration
```

The selected runtime settings use a 15% proportional interior inset,
`max_error=0.03`, and `min_margin=0.01`. On the untouched test split's 9,334
charts with usable legends, the oracle track scored **0.9996 accepted
precision**, **0.9201 recall**, and **0.9582 F1** over 119,252 eligible bars.
It assigned every bar correctly on **0.7505** of charts. The similar validation
result was 0.9997 precision, 0.9224 recall, 0.9594 F1, and 0.7596 chart-level
accuracy over 117,946 bars. These figures isolate color matching with
authoritative boxes and text; they do not represent full YOLO/OCR performance.

```bash
python3.12 -m pip install -e '.[model,ocr]'
python3.12 -m src.baseline.ocr evaluate \
  --engine rapidocr \
  --annotations data/plotqa/test/annotations.json \
  --data-root dataset_yolo_vbars_clean \
  --weights models/yolo_vbars/best.pt \
  --limit 10 \
  --workers 1 \
  --output-dir output/rapidocr_test_smoke
```

The first recognition call initializes the ONNX model. Start with one worker;
each additional evaluator worker creates and retains its own backend instance.
The shared `--language` value is recorded in the report but does not select a
different PP-OCRv6 model because this model is multilingual.

Remove `--limit` and use `--workers 8` for the published 11,242-image run. It
achieved **99.21%** normalized exact accuracy on authoritative boxes and
**99.04%** through the end-to-end YOLO and OCR pipeline. The command writes its
artifacts to `output/rapidocr_test`.

Standard Ultralytics validation on the same test split gave overall box
mAP50 **0.8325** and mAP50–95 **0.8141** across the roles present in these
charts. Vertical-bar mAP50–95 was **0.9317**. Its machine-readable report is
`output/yolo_map_test/metrics.json`.

## OpenCV vertical-bar baseline

Use the virtual environment from the [README](../README.md). The app install
already includes OpenCV; for this baseline alone, install the base package:

```bash
.venv/bin/python -m pip install -e .
```

On Windows PowerShell, replace `.venv/bin/python` with
`.\.venv\Scripts\python.exe` in these commands.

The OpenCV predictor detects vertical bars from pixels. Try the bundled chart:

```bash
.venv/bin/python -m src.baseline.opencv_bars predict --image tests/fixtures/contracts/val/example.png --output-dir output/opencv_prediction
```

Follow [dataset setup](dataset_setup.md) to prepare cleaned PlotQA splits.
Then evaluate the untouched test split; add `--limit 8` for a smoke test:

```bash
.venv/bin/python -m src.baseline.opencv_bars evaluate --data-root dataset_yolo_vbars_clean --split test --output-dir output/opencv_clean_test
```

Evaluation compares predictions with YOLO labels at box IoU 0.5. It reports
precision, recall, F1, and exact bar-count accuracy. A train-split run is only
a smoke test, not an unbiased accuracy estimate.

## Experimental four-type OpenCV baseline

This predictor covers `hbar_categorical`, `vbar_categorical`, `dot_line`, and
`line`. It reports chart-type accuracy and data-mark detection. The known-type
result is diagnostic only: it uses annotations to select a detector.

Prepare the full validation split in a new `dataset_yolo_all` directory:

```bash
.venv/bin/python -m src.dataset.prepare_plotqa --annotations data/plotqa/val/annotations.json --images data/plotqa/val/png --output dataset_yolo_all --split val
.venv/bin/python -m src.baseline.opencv_charts predict --image tests/fixtures/contracts/val/example.png --output-dir output/chart_prediction
.venv/bin/python -m src.baseline.opencv_charts evaluate --data-root dataset_yolo_all --split val --limit-per-type 100 --output-dir output/chart_validation_sample
```

`--limit-per-type` selects a reproducible random sample (seed 0) from each
chart type. Remove it to evaluate the complete validation split. PlotQA
line-segment boxes are often very thin; interpret their box-IoU score
separately from bar and dot scores. Conversion reports zero-area annotations
that cannot be encoded as YOLO boxes.

To evaluate all test charts, prepare the test split in the same output root:

```bash
.venv/bin/python -m src.dataset.prepare_plotqa --annotations data/plotqa/test/annotations.json --images data/plotqa/test/png --output dataset_yolo_all --split test
.venv/bin/python -m src.baseline.opencv_charts evaluate --data-root dataset_yolo_all --split test --output-dir output/chart_test
```
