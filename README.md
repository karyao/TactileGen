# TactileGen

TactileGen is a research project that turns vertical and horizontal bar charts
into tactile SVGs for blind and low-vision students. It combines YOLO detection,
OCR, chart reconstruction, and braille layouts checked against BANA rules.
Generated graphics still need review before embossing.

```text
Chart image → YOLO detections → orientation gate → OCR → chart data → tactile SVG
```

## Set up and run the app

Install Git and Python 3.12. The repository includes a
[detector checkpoint](models/yolo_bars_hv/best.pt) and an
[example chart](tests/fixtures/contracts/val/example.png); no dataset download
is needed. Run the block for your shell in a terminal. If you already have the
repository, open a terminal in its root and start at the virtual environment
command.

The app accepts PNG, JPEG, or WebP images of vertical and horizontal
categorical bar charts, including grouped bars. Stacked bars, line graphs,
pie charts, histograms, and negative values are not supported. Images must be
20 MB or smaller and contain no more than 40 megapixels.

On macOS or Linux:

```bash
git clone https://github.com/karyao/TactileGen.git
cd TactileGen
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[app]'
.venv/bin/python -m src.gradio_app
```

On Windows PowerShell:

```powershell
git clone https://github.com/karyao/TactileGen.git
cd TactileGen
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[app]"
.\.venv\Scripts\python.exe -m src.gradio_app
```

Keep the terminal open and visit the URL it prints, normally
`http://127.0.0.1:7860`. In **Detector + OCR**, choose **Example chart** and
**Analyze chart**. Check the text and values. In **Chart text · editable**,
fill missing text; the example title is **AB**. Then select
**Generate tactile graphic**. You can also upload your own chart. The first
RapidOCR analysis may download OCR models. When generation finishes, review
**Tactile review pages**, then select **Download clean tactile SVGs (ZIP)** to
save the SVG files.

### Optional settings

- **OCR:** RapidOCR is the default. Tesseract and Hybrid need the Tesseract
  program and language data in addition to the Python package. On macOS with
  Homebrew, run `brew install tesseract`; on Ubuntu/Debian, run
  `sudo apt-get install tesseract-ocr tesseract-ocr-eng`. On Windows, install
  Tesseract with English data and add its folder to PATH. Check that
  `tesseract --version` works and `tesseract --list-langs` includes `eng`.
  Choose the engine in the **OCR engine** dropdown, or start with `--ocr hybrid`.
  Hybrid uses both engines. **Tesseract language** also applies to Hybrid.
- **Bar orientation:** Keep **Auto** unless the bar direction is wrong. Choose
  **Vertical** or **Horizontal**, then analyze again. This clears the previous
  review and SVG. **Clear** restores Auto. A manual choice needs detections in
  that direction.
- **Detection size:** choose **640**, **960**, or **1280** under **Advanced settings**,
  or start with `--imgsz 960`. The default is 640; the maximum is 1280. Larger
  sizes may help with small elements but use more memory and take longer.
- **Diagnostics:** download the ZIP under **Analysis details** and open `report.md`.
  Save it before starting another analysis or clearing the form.

See the [diagnostics guide](docs/analysis_diagnostics.md) for reports,
troubleshooting, and size comparisons.

## Tests

After setting up the app, run its tests from the repository root.

On macOS or Linux:

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest tests/gradio
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest tests/gradio
```

To run the full suite, including Gemma processor tests, install the optional
VLM app dependencies first.

On macOS or Linux:

```bash
.venv/bin/python -m pip install -e '.[vlm-app]' pytest
.venv/bin/python -m pytest -rs
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[vlm-app]" pytest
.\.venv\Scripts\python.exe -m pytest -rs
```

Some full-suite tests use real PlotQA charts and skip when the data is absent.
To run them, follow [Dataset setup](docs/dataset_setup.md) to download the
PlotQA test split. Copy or link `data/plotqa/test/png` to `data/png_test/png`
and `data/plotqa/test/annotations.json` to `data/annotations_test.json`.
You can use another root with the same layout by setting `TACTILEGEN_DATA`.
These tests also need Hybrid OCR: `.[vlm-app]` installs RapidOCR and
`pytesseract`, but Tesseract and its English data need separate installation.
The `-rs` option lists skipped tests and their reasons.

## Command-line tools

For CLI use without Gradio, clone the repository and create the virtual
environment as shown above. Install the OCR and model extras in place of the
app extra. If you already installed `.[app]`, skip this step: it includes
both sets of dependencies.

On macOS or Linux:

```bash
.venv/bin/python -m pip install -e '.[ocr,model]'
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[ocr,model]"
```

The examples below use the bundled chart and macOS/Linux commands. In
PowerShell, replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`.
Each command is one line so it can run in either shell. Replace the example
image path with your own chart when ready.

**Detect chart elements:** writes detection JSON and an annotated PNG. This
example uses the vertical + horizontal checkpoint; the standalone detector
otherwise defaults to [the vertical-bar checkpoint](models/yolo_vbars/best.pt).

```bash
.venv/bin/python -m src.baseline.yolo_bars predict --image tests/fixtures/contracts/val/example.png --output-dir output/demo --weights models/yolo_bars_hv/best.pt --imgsz 960
```

`predict`, `evaluate`, and `validate` accept `--imgsz` (default 640, maximum 1280).
Evaluation records the requested size in `metrics.json`.

**Read detected text:** standalone OCR defaults to RapidOCR. Use
`--engine tesseract` to select Tesseract.

```bash
.venv/bin/python -m src.ocr --image tests/fixtures/contracts/val/example.png --detections output/demo/example_detections.json --output output/demo/example_ocr.json
```

**Generate tactile SVGs:** the image pipeline uses the vertical + horizontal
checkpoint and defaults to RapidOCR. Use `--ocr tesseract` or `--ocr hybrid`
to select another engine. The Tesseract category reread runs only for those
two selections.
It prompts for missing text or reports why a chart cannot be reconstructed.

```bash
.venv/bin/python -m src.tactile.pipeline --image tests/fixtures/contracts/val/example.png --title AB --output output/tactile/example.svg
```

The example title is **AB**; OCR may miss it. The CLI may ask you to confirm
labels, and the generated SVG can still contain wrong text or values. Compare
the SVG with the chart image. If written, also check
`output/tactile/example.review.json` before embossing.

The pipeline picks the bar direction automatically. When the detector's
evidence is ambiguous, rerun with `--bar-orientation vertical` or
`--bar-orientation horizontal` to choose it explicitly. The gate's score and
share thresholds are heuristics, not calibrated probabilities: they enforce a
consistent direction, not detection correctness.

To try the layout without detection or OCR dependencies:

```bash
.venv/bin/python -m src.tactile --chart tests/fixtures/tactile/books_by_grade.json --output output/tactile/books_by_grade.svg --show-print
```

## Troubleshooting

- **Python 3.12 is missing:** install it, then check `python3.12 --version`
  on macOS/Linux or `py -3.12 --version` in PowerShell.
- **The app cannot start:** run the app install command again from the
  repository root with the virtual environment's Python. Check that
  `models/yolo_bars_hv/best.pt` exists.
- **Port 7860 is in use:** start the app with `--port 7861`. Open the URL it
  prints. The default host is `127.0.0.1`.
- **Tesseract or `eng` is missing:** use RapidOCR, or install Tesseract and
  English data as described under [Optional settings](#optional-settings).
- **A chart cannot be generated:** check its type and review the detected
  text and values. Download the ZIP under **Analysis details** and read
  `report.md`; see the [diagnostics guide](docs/analysis_diagnostics.md).

## Results and documentation

Experiments use [PlotQA](https://github.com/NiteshMethani/PlotQA/blob/master/PlotQA_Dataset.md),
which must be downloaded separately. Detection and OCR scores measure individual
stages, not the accuracy or tactile readability of the final graphic.

### Braille translation validation

TactileGen's uncontracted UEB encoder was checked against Liblouis 3.39.0
using the `en-ueb-g1.ctb` table on commit `f996418b972fea350fef71f51a6ab62099ca3dfb`.

| Check | Comparison | Result |
| --- | --- | --- |
| Forward translation | TactileGen and Liblouis produce the same braille cells for demo chart labels. | 63 of 63 unique labels matched |
| Round trip | Liblouis back-translates TactileGen's braille to the original label, with whitespace normalized. | 83 of 83 unique labels matched |

These results cover the tested labels. They do not measure OCR accuracy, chart
reconstruction accuracy, or physical tactile readability. See the
[tactile output guide](docs/tactile.md#braille-translation-validation) for
the test scope and details.

### Documentation

- [Dataset setup](docs/dataset_setup.md) — repeatable PlotQA and ChartQA downloads.
- [Experiments and reproduction](docs/experiments.md) — datasets, detection results,
  training, and evaluation commands.
- [YOLO ablation benchmark](docs/ablation_benchmark.md) — partial results and remaining runs.
- [OCR comparison](docs/ocr_comparison.md) — Tesseract and RapidOCR results.
- [Gemma baseline](docs/gemma_baseline.md) — optional image-to-chart Python API, CLI, and diagnostic artifacts.
- [Remote Gemma workflow](docs/gemma_remote_workflow.md) — copy an image, start the app, and connect through SSH.
- [Tactile output](docs/tactile.md) — layouts, BANA references, and limitations.
- [Analysis diagnostics](docs/analysis_diagnostics.md) — reports and troubleshooting.
- [Stage contracts](docs/contracts.md) and [Gradio structure](docs/gradio_structure.md)
  — developer documentation.
- [Orientation resolver tests](tests/test_bar_orientation.py) — resolver checks
  and the real mixed-detection regression fixture.
- [Real-chart dataset](docs/real_chart_data.md) — ChartDete-PMC downloads, class
  differences, and licensing.
