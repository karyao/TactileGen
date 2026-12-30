# TactileGen

TactileGen is a research project that turns vertical and horizontal bar charts
into tactile SVGs for blind and low-vision students. It combines YOLO detection,
OCR, chart reconstruction, and braille layouts checked against BANA rules.
Generated graphics still need review before embossing.

```text
Chart image → YOLO detections → orientation gate → OCR → chart data → tactile SVG
```

## Set up and run the app

Install Git and Python 3.12 first. The detector checkpoint and an example chart
are included in the repository; you do not need to download a dataset. Start in
a terminal and keep it open while using the app.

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

If you already cloned the repository, start with `cd TactileGen` from its parent
directory. Run later commands from the repository root. The commands use the
environment's Python directly, so activation is not required.
In the commands below, Windows users can replace `.venv/bin/python` with
`.\.venv\Scripts\python.exe`.

Open the local URL printed in the terminal (normally `http://127.0.0.1:7860`).
Choose **Example chart**, then **Analyze chart**. Review its text and values
before generating a tactile SVG. You can also upload your own chart. The first
RapidOCR analysis may download OCR models and take longer.

- **OCR:** RapidOCR is the default and may download models on first use. Choose
  RapidOCR, Tesseract, or Hybrid in the **OCR engine** dropdown. Hybrid runs both
  engines. Tesseract and Hybrid require the Tesseract executable and language
  data, installed separately from the Python package. On macOS with Homebrew,
  run `brew install tesseract`; on Ubuntu/Debian, run
  `sudo apt-get install tesseract-ocr tesseract-ocr-eng`. On Windows, install
  Tesseract with English language data and add its installation folder to PATH.
  Check that `tesseract --version` works and `tesseract --list-langs` includes
  `eng`. Use `--ocr hybrid` to select Hybrid
  at startup. **Tesseract language**
  also applies to Hybrid. The review panel flags potentially hidden bars.
- **Bar orientation:** leave **Auto** selected, or choose **Vertical** or
  **Horizontal** and analyze again if the direction is unclear. The result shows
  the selected direction, automatic/manual source, and suppressed detection count.
  Changing this preference clears prior review and generated outputs; **Clear**
  restores Auto. A manual choice requires usable detections in that direction.
- **Detection size:** choose **640**, **960**, or **1280** under **Advanced settings**,
  or start with `--imgsz 960`. The default is 640; the maximum is 1280. Larger
  sizes may help with small elements but use more memory and take longer.
- **Diagnostics:** download the ZIP under **Analysis details** and open `report.md`.
  Save it before starting another analysis or clearing the form.

The app uses [the vertical + horizontal checkpoint](models/yolo_bars_hv/best.pt).
See the [diagnostics guide](docs/analysis_diagnostics.md) for setup,
troubleshooting, and size comparisons.

## Tests

Install pytest in the app environment to run the app tests from the repository
root:

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest tests/gradio
```

The full suite also tests Gemma with real processor packages. Install the
optional VLM app dependencies before running it:

```bash
.venv/bin/python -m pip install -e '.[vlm-app]'
.venv/bin/python -m pytest
```

## Command-line tools

For CLI-only use, create the environment as above and install the OCR and model
dependencies instead of the app dependencies:

```bash
.venv/bin/python -m pip install -e '.[ocr,model]'
```

Gradio is optional. Replace `chart.png` with your image, or use
`tests/fixtures/contracts/val/example.png` to try the detector.

**Detect chart elements:** writes detection JSON and an annotated PNG.
The standalone detector defaults to [the vertical-bar checkpoint](models/yolo_vbars/best.pt);
pass `--weights models/yolo_bars_hv/best.pt` for both bar orientations.

```bash
.venv/bin/python -m src.baseline.yolo_bars predict --image chart.png --output-dir output/demo --imgsz 960
```

`predict`, `evaluate`, and `validate` accept `--imgsz` (default 640, maximum 1280).
Evaluation records the requested size in `metrics.json`.

**Read detected text:** standalone OCR defaults to RapidOCR. Use
`--engine tesseract` to select Tesseract.

```bash
.venv/bin/python -m src.ocr --image chart.png --detections output/demo/chart_detections.json --output output/demo/chart_ocr.json
```

**Generate tactile SVGs:** the image pipeline uses the vertical + horizontal
checkpoint and defaults to RapidOCR. Use `--ocr tesseract` or `--ocr hybrid`
to select another engine. The Tesseract category reread runs only for those
two selections.
It prompts for missing text or reports why a chart cannot be reconstructed.

```bash
.venv/bin/python -m src.tactile.pipeline --image chart.png --output output/tactile/chart.svg
```

The pipeline picks the bar direction automatically. When the detector's
evidence is ambiguous, rerun with `--bar-orientation vertical` or
`--bar-orientation horizontal` to choose it explicitly. The gate's score and
share thresholds are heuristics, not calibrated probabilities: they enforce a
consistent direction, not detection correctness.

To try the layout without detection or OCR dependencies:

```bash
.venv/bin/python -m src.tactile --chart tests/fixtures/tactile/books_by_grade.json --output output/tactile/books_by_grade.svg --show-print
```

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
- [YOLO ablation benchmark](docs/ablation_benchmark.md) — model comparisons.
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
