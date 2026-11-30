# Chart stage contracts (version 1)

These contracts let detection, OCR, chart interpretation, and tactile rendering
work against the same image and chart data. They do not add a user command or
change the existing dataset and OpenCV CLI output.

The Python types and 15 YOLO roles live in `src/contracts.py`. Normal stages
pass these objects in memory. `src/contract_io.py` reads and writes JSON for
small fixtures or optional inspection; the pipeline does not need a JSON file
between every stage.

Use `parse_bar_chart(data)` from `src.contract_io` to validate an already-decoded
schema-version-1 JSON object in memory. It returns `VerticalBarChart` for
`vbar_categorical` or `HorizontalBarChart` for `hbar_categorical`, preserving
category order and printed axis titles. It raises `ValueError` for invalid
contracts, including unknown fields, without modifying the input. The file
loader `load_bar_chart(path)` delegates to the same parser.

For VLM response text, use the dependency-free adapter:

```python
from src.baseline.vlm_response import parse_chart_response

result = parse_chart_response(raw_response, image="charts/sales.png")
chart = result.chart  # source_key is "vlm/sales.png"
placeholder_fields = result.placeholder_fields
```

The adapter accepts one complete JSON object, optionally enclosed in a single
`json` code fence. It rejects prose, multiple objects, duplicate keys, malformed
or truncated JSON, nonstandard numeric constants, and model error responses;
it does not repair output. An explicit `source_key=` overrides the filename
default. Either caller-derived key replaces any identity returned by the model.
The image path supplies filename context only; the adapter does not read it.
Gemma returns chart content without `schema_version` or `source_key`. The adapter
supplies the internal schema version, replacing any model-supplied version, so
existing JSON serialization and tactile rendering keep using version 1.

Only this adapter substitutes missing, null, or blank titles with `Untitled chart`,
`X axis`, and `Y axis`. `placeholder_fields` records substituted field names in
title/x-axis/y-axis order, separately from chart JSON. Nonblank titles, categories,
values, ordering, and supported optional fields pass through to contract validation.
The Stage 2 model prompt should request `null` for absent titles.

## Handoffs

| Result | Producer | Consumer | Contents |
| --- | --- | --- | --- |
| `DetectionFrame` | Detector | OCR and interpreter | Image size and identified chart elements with role, pixel box, and confidence. |
| `OCRFrame` | OCR | Interpreter | Text and confidence keyed by detection ID; role and location come from the matching detection. |
| `LegendMappingFrame` | Legend matcher | Presentation and interpreter | One validated series-assignment result per detected vertical bar. |
| `VerticalBarChart` | Interpreter | Tactile renderer | Title, axis titles, ordered categories, and one or more bar series with numeric values. |

Every result has a `source_key` such as `val/22410.png`. PlotQA reuses numeric
image IDs across splits, so the split or another namespace is required. The
keys in a set of stage results must agree. Detection IDs are unique within one
image; `join_text_regions()` checks that each OCR reference points to a text
role in the matching `DetectionFrame`.

`Box(x1, y1, x2, y2)` uses image pixels, a top-left origin, and exclusive right
and bottom edges. A frame's boxes must have positive area and lie within its
declared width and height. Confidence is a finite number from 0 to 1. The
role strings and their order match the existing `classes.txt` format; see
`CLASS_NAMES` and `CHART_MARK_ROLE`.

`LegendMappingFrame` temporarily stores legend-to-bar matches for one analysis.
Assignments follow the detected bar order and reference validated bars, swatches,
and labels. These matches are not written to JSON. `match_score` measures color
similarity, not the probability that a match is correct. `entries` lists every
legend swatch and label pair in legend order (top to bottom, then left to right),
with the label's OCR text, including pairs no bar matched; it is empty when no
legend could be paired.

OCR may contain an empty text string when a crop was attempted but unreadable.
The interpreter must either produce a complete `VerticalBarChart` or raise
`ChartInterpretationError`; it must not invent missing values. A series name
may be `None` when the source chart has no legend. Each series has one value
per category in the same order, except a series with `has_bars=False`: a legend
entry whose bars are not visible in the source chart (for example bars below an
axis that starts at zero). It must have a name and has no values, because
nothing was measured and "zero" would be wrong. A chart needs at least one
series with bars. In JSON, `has_bars` is written only when it is `false`. `rescued` (optional, one bool per value) marks values measured from pixels instead of a detected bar
(`SeriesSpec.value_rescued`, which includes inferred zeros); the tactile layout draws no value label for them. It is written
to JSON only when some value is rescued.

## Example fixtures

`tests/fixtures/contracts/` contains a small synthetic chart image plus
matching `detections.json`, `ocr.json`, and `vertical_bar_chart.json`. The PNG
lets future OCR work test cropping without downloading PlotQA. The JSON proves
the data handoffs; it does not claim Tesseract can read the synthetic text.

```python
from pathlib import Path
from src.contract_io import load_detection_frame, load_ocr_frame, load_vertical_bar_chart
from src.contracts import join_text_regions

root = Path("tests/fixtures/contracts")
detections = load_detection_frame(root / "detections.json")
ocr = load_ocr_frame(root / "ocr.json")
text_with_boxes = join_text_regions(detections, ocr)
chart = load_vertical_bar_chart(root / "vertical_bar_chart.json")
assert detections.source_key == ocr.source_key == chart.source_key
```

All three JSON files use `schema_version: 1`. JSON validation happens when a
fixture or optional interchange file is loaded. In-process stages use the
typed objects directly and should not serialize whole datasets or write a
file per image by default. Representative throughput and memory measurements
belong to the model and end-to-end pipeline tasks.

## VerticalBarSpec (schema 0.2)

`src/reconstruction/vertical.py` turns a `DetectionFrame`, OCR text and the image into a
`VerticalBarSpec`. Pass the in-memory legend result with
`reconstruct_vbar(frame, ocr_texts, image, legend_mapping=mapping)`. When the
mapping is omitted, reconstruction computes it from the same inputs. Unlike
`VerticalBarChart`, titles may be `None`, series values may be `None`, and
anything the interpreter could not resolve is listed in `flags` instead of
raising. `ChartInterpretationError` is raised only when there are no bars, no
x tick labels, or fewer than two consistent y ticks. `y_axis.min/max` span the
tick values and the calibrated plot edges; K/M/B tick suffixes are expanded
into the numbers and only `%` is kept as `unit`.

Flags (each is "could not resolve this", not "wrong"):

| Flag | Meaning |
| --- | --- |
| `title_missing`, `x_axis_title_missing`, `y_axis_title_missing` | No title box detected, or its text was empty. The field is `None`. |
| `title_touches_right_edge` | The title box reaches the right image edge; the text may be clipped. |
| `y_ticks_dropped:N` | N y tick labels were unreadable or inconsistent with the fitted line. |
| `category_reread:N` | With Tesseract or Hybrid selected, N unreadable or single-character category labels were re-read by Tesseract from rotated crops (psm 7) and passed the same rule. RapidOCR runs skip this reread. One `category_reread_index:J` flag per label; the pipeline's confirm step prints them as "re-read by fallback". Note, not a blocker. |
| `y_tick_negative_read` | Some y tick label was read with a minus sign, even if the fit dropped it. Marker only: OCR loses minus signs, so the tactile adapter treats the axis as starting at zero (negative-value clamp, `value_clipped_at_axis` as a note) only when the lowest surviving tick is >= 0 and this flag is absent. |
| `y_tick_decimal_repaired:N` | N surviving y tick labels were a zero followed by digits (e.g. `04`) and were read as `0.4`, because OCR had dropped the decimal point. On the full test split this repaired 27 of 28 charts that previously read 10 times too large, with no change to any chart that was already correct. Note, not a blocker. |
| `y_tick_leading_zero` | A repaired tick label sits on an axis where two scales fit equally well (`y_calibration_ambiguous`), so the repair cannot be trusted. A blocker that `--force` cannot skip. |
| `y_ticks_not_arithmetic`, `y_calibration_ambiguous` | Surviving ticks are not evenly spaced, or two tick subsets fit equally well. |
| `baseline_outside_plot`, `bar_baseline_offset` | The calibrated zero line is outside the plot, or bar bases sit far from it. |
| `value_clipped_at_axis` | A bar reaches or passes the plot edge beyond the last tick, so its value is a lower bound. For tactile output it is a note when the axis starts at zero (lowest surviving tick >= 0 and no `y_tick_negative_read`), and a blocker (not forceable) otherwise, because the layout cannot draw negative bars. |
| `category_count_mismatch`, `category_ambiguous` | Bars and x labels disagree in number, or two bars of a series map to one label. |
| `category_unreadable` | An x label is empty or has no letter or digit (e.g. a lone `|`); OCR confidence is not used. That category's confidence is set to 0.1 (`confidence["category[j]"]`). |
| `bars_mostly_missed:P` | Fewer than 60% of the category x series slots (counting only series with at least one detected bar; very short bars count as detected) had a detected bar, so most values were measured from pixels. P is the percentage of slots missed. Not raised when the pixel probe measured a nonzero bar in at least 40% of the slots (the undetected bars were visible slivers, not hidden ones). A blocker for tactile output that `--force` may skip: bars drawn below an axis that starts at zero are invisible to the probe and read as 0, so those values are wrong. |
| `short_bars_remeasured:N` | N detected bars shorter than max(6 px, 3% of the plot height) were left out of colour clustering and re-measured from pixels (`value_rescued` true), because their box is mostly outline and antialiasing. Only when the zero line is inside the plot and rescue is on. Note, not a blocker. |
| `bar_edge_corrected:N` | N positive bars' top edge, measured from pixels with the rescue's run-length probe, differed from the detector box edge by 5 px or more; the pixel value was used. Only when the zero line is inside the plot and rescue is on. Note, not a blocker. |
| `series_ambiguous` | Colour groups and legend entries could not be paired one-to-one. |
| `legend_entry_skipped:<reason>:<text>` | A legend entry no bar matched was not added as a series (see below). Reasons: `bars_not_settled`, `unreadable_text`, `low_confidence`, `outside_legend`, `duplicate_name`, `unreadable_swatch`. |
| `legend_order_differs` | The legend order disagrees with the left-to-right bar order, so series with bars keep the bar order and series with no visible bars follow. |
| `plot_area_missing` | No plot area detected; position filters were skipped. |
| `bars_rescued:N` | N values (including those of swatch-built series) had no detected bar and were measured from pixels (`SeriesSpec.value_rescued`, low `value_confidence`). |
| `value_inferred_zero` | At least one rescued value found no bar pixels and was set to 0.0. |

A legend entry that no bar matched becomes a `SeriesSpec` with `no_visible_bars=True`: its
`values` are all `None` (not measured, not zero), it carries the legend name and swatch colour, and it is not
`series_ambiguous`. The series are then listed in legend order, provided the series with bars keep their left-to-right
bar order within it. Phantom entries are guarded against: a series is added only when every bar was matched to some
entry (otherwise an unmatched entry may own bars that were merely hard to match) and only when the swatch
box, label box and OCR text are each read with confidence of at least `LEGEND_ENTRY_MIN_CONFIDENCE` (0.5), the
text is non-empty and not a repeat of another series' name, and the swatch lies inside the legend box. Every
other case is reported with a `legend_entry_skipped` flag.

Series colours are seeded from the legend swatches, so near-identical series colours stay separate when a legend is detected. Bar rescue and the category guard can be switched off with `rescue_bars=False` and `category_guard=False`.

### From a spec to a tactile chart

`src.tactile.completeness.spec_to_chart_with_notes` applies one rule before the layout: when the axis is known to start at 0 or above (lowest surviving y tick >= 0 and no y tick label read with a minus sign), every negative bar value becomes 0.0 and the note "Values below the axis minimum were set to 0" is printed, because such an axis cannot show values below it (a pixel-offset artefact, or a bar that is not drawn). With a negative y tick, or a minus sign read on any tick label, nothing is changed and the layout rejects negative values.

`python -m scripts.eval_reconstruct` measures the stage on PlotQA test charts.
