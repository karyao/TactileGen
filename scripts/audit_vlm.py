"""Score the Gemma VLM baseline on the end-to-end audit charts, and a fallback.

Uses the same PlotQA charts and the same correctness rules as
``scripts/audit_e2e.py``, so the three columns of the report compare directly:

* pipeline:  built (exit 0) and correct, from an ``audit_e2e.py run`` cache
* VLM:       Gemma returned a chart and it is correct
* fallback:  the pipeline's chart when it builds one, otherwise Gemma's

Two steps (Gemma needs a GPU; see notebooks/kaggle_vlm_audit.ipynb):

    # 1. run Gemma on a random subset of the charts an audit_e2e run selected
    python scripts/audit_vlm.py run --annotations data/plotqa/test/annotations.json \
        --images data/plotqa/test/png --cache output/audit/gemma/cache \
        --limit 2000 --seed 0 --subset 250

    # 2. compare with the ground truth and with the pipeline audit of the same charts
    python scripts/audit_vlm.py report --cache output/audit/gemma/cache \
        --pipeline-cache output/audit/baseline_640/cache --out output/audit/gemma/report

``--limit`` and ``--seed`` must match the pipeline audit so the charts are the
same; ``--subset`` then takes a fixed random share of them per orientation.
``run`` is resumable: charts Gemma already answered are skipped and failed
ones are retried. It stops if the first 10 charts of a run all fail.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_e2e as audit  # noqa: E402  same chart selection, ground truth and rules

STOP_AFTER = 10   # stop when the first charts of a run all fail: something systematic

# Gemma 3 4B copies the one-category, one-value example of the extractor's
# prompt (v1): it returns one value per series, or puts several series' keys in
# one object, and the strict parser rejects the chart. v2 is the same prompt
# with a three-category, two-series example and that rule spelled out.
PROMPT_V1_EXAMPLE = ('{"chart_type":"vbar_categorical","title":null,"x_axis_title":null,\n'
                     ' "y_axis_title":null,"categories":["Category"],"series":[{"name":null,"values":[1]}]}')
PROMPT_V2_EXAMPLE = ('{"chart_type":"vbar_categorical","title":null,"x_axis_title":null,\n'
                     ' "y_axis_title":null,"categories":["A","B","C"],\n'
                     ' "series":[{"name":"Series 1","values":[1,2,3]},{"name":"Series 2","values":[4,5,6]}]}')
PROMPT_V2_RULE = ("Each series is its own object in the series array, and each visible series has\n"
                  "exactly one value per category, so its values list is as long as categories.\n")


def use_prompt(version: str) -> str:
    """Point the extractor at prompt ``version`` ("v1" = the extractor's own)."""
    import src.baseline.gemma as gemma

    if not hasattr(gemma, "_ORIGINAL_PROMPT"):
        gemma._ORIGINAL_PROMPT = gemma.EXTRACTION_PROMPT
    prompt = gemma._ORIGINAL_PROMPT
    if version == "v2":
        if PROMPT_V1_EXAMPLE not in prompt:
            raise SystemExit("The extractor's prompt changed; update PROMPT_V1_EXAMPLE.")
        prompt = prompt.replace(PROMPT_V1_EXAMPLE, PROMPT_V2_EXAMPLE).replace(
            "chart_type must be", PROMPT_V2_RULE + "chart_type must be", 1)
        gemma.PROMPT_VERSION = "gemma-chart-v1-audit-v2"
    gemma.EXTRACTION_PROMPT = prompt
    return prompt


# --- step 1: run Gemma -----------------------------------------------------------

def select(annotations: Path, orientations: list[str], limit: int | None, seed: int,
           subset: int | None) -> list[dict]:
    """The charts ``audit_e2e.py run`` picks for these settings, then the first
    ``subset`` of them per orientation in a fixed shuffle, so a smaller subset
    is always part of a larger one."""
    types = [t for t, o in audit.CHART_TYPES.items() if o in orientations]
    records = audit._select(annotations, types, limit, seed)
    if subset is None:
        return records
    rng = random.Random(seed)
    chosen = []
    for chart_type in types:
        of_type = [r for r in records if r["type"] == chart_type]
        rng.shuffle(of_type)
        chosen += sorted(of_type[:subset], key=lambda r: r["image_index"])
    return chosen


def cmd_run(args) -> None:
    from src.baseline.gemma import GemmaChartExtractor, GemmaExtractionError

    use_prompt(args.prompt)
    records = select(args.annotations, args.orientations, args.limit, args.seed, args.subset)
    args.cache.mkdir(parents=True, exist_ok=True)
    (args.cache / "run_settings.json").write_text(json.dumps({
        "annotations": str(args.annotations), "images": str(args.images.resolve()),
        "model_id": args.model_id, "dtype": "float32" if args.split_gpus and args.dtype == "auto"
        else args.dtype, "split_gpus": args.split_gpus, "max_new_tokens": args.max_new_tokens,
        "orientations": args.orientations, "limit": args.limit, "seed": args.seed,
        "subset": args.subset, "prompt": args.prompt, "charts": len(records)}, indent=2) + "\n", encoding="utf-8")
    todo = [r for r in records if not _done(args.cache / f"{r['image_index']}.pkl")]
    print(f"{len(records)} charts selected, {len(todo)} to run (new or failed before)", flush=True)
    extractor = GemmaChartExtractor(model_id=args.model_id, device=args.device, dtype=args.dtype,
                                    max_new_tokens=args.max_new_tokens)
    if args.split_gpus:
        _load_across_gpus(extractor, args.model_id, args.dtype)
    failures = 0
    for n, record in enumerate(todo, 1):
        image = args.images / f"{record['image_index']}.png"
        row = {"id": str(record["image_index"]), "chart_type": record["type"], "record": record,
               "chart": None, "raw_response": None, "error": None, "error_stage": None}
        start = time.time()
        try:
            result = extractor.extract_result(image, source_key=f"plotqa/{image.name}")
            row.update(chart=result.chart, raw_response=result.raw_response,
                       metadata=result.metadata)
        except GemmaExtractionError as exc:
            row.update(error=str(exc), error_stage=exc.stage, raw_response=exc.raw_response,
                       metadata=exc.metadata)
            chart = _reparse(exc.raw_response, image) if exc.stage == "parsing" else None
            if chart is not None:
                row.update(chart=chart, error=None, error_stage=None, end_marker_stripped=True)
        if row["chart"] is None and row["error"]:
            print(f"{row['id']}: failed at {row['error_stage']}: {row['error']}", flush=True)
            if row["raw_response"]:
                print("    Gemma wrote:", repr(row["raw_response"][:400]), flush=True)
            if row["error_stage"] in ("dependencies", "device", "loading"):
                raise SystemExit(f"Gemma could not start ({row['error_stage']}): {row['error']}")
        row["seconds"] = round(time.time() - start, 2)
        failures = failures + 1 if row["chart"] is None else 0
        if failures == n == STOP_AFTER:
            # Nothing has worked yet: a setup problem, not a hard chart.
            raise SystemExit(f"The first {STOP_AFTER} charts all failed; see the errors above.")
        target = args.cache / f"{row['id']}.pkl"
        part = target.with_suffix(".tmp")
        part.write_bytes(pickle.dumps(row))
        part.replace(target)
        if n % 25 == 0 or n == len(todo):
            print(f"{n}/{len(todo)} done, last {row['seconds']} s", flush=True)


END_MARKERS = ("<end_of_turn>", "<eos>")


def _reparse(raw: str | None, image: Path):
    """Gemma's chart when the only problem is an end-of-turn marker left after
    the JSON (some checkpoints' tokenizers do not mark it special, so decoding
    keeps it). Parsed with the extractor's own strict parser; None otherwise."""
    from src.baseline.vlm_response import parse_chart_response

    if not raw:
        return None
    text = raw.strip()
    stripped = False
    while text.endswith(END_MARKERS):
        marker = next(m for m in END_MARKERS if text.endswith(m))
        text, stripped = text[: -len(marker)].rstrip(), True
    if not stripped:
        return None
    try:
        return parse_chart_response(text, image=image, source_key=f"plotqa/{image.name}").chart
    except ValueError:
        return None


def _done(path: Path) -> bool:
    """A cached chart that Gemma answered; failures are retried on the next run."""
    return path.exists() and pickle.loads(path.read_bytes()).get("chart") is not None


def _load_across_gpus(extractor, model_id: str, dtype: str) -> None:
    """Load Gemma spread over every visible GPU (two 15 GB T4s hold float32,
    which one cannot) and hand it to the extractor, which then skips loading.

    T4s have no native bfloat16 and Gemma 3 is unreliable in float16, so
    float32 across two GPUs is the safe choice on Kaggle."""
    import torch
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration

    dtype = "float32" if dtype == "auto" else dtype
    extractor._processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
    extractor._model = Gemma3ForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=getattr(torch, dtype), device_map="auto").eval()
    extractor._device, extractor._dtype = "cuda", dtype   # inputs go to the first GPU
    print("Gemma loaded across GPUs:", sorted({str(p.device) for p in extractor._model.parameters()}),
          flush=True)


# --- step 2: score ---------------------------------------------------------------

def score_chart(chart, truth: dict) -> dict:
    """Same rules as the pipeline audit: series and category counts, category
    text, series names and every value within 1% of the axis maximum."""
    if chart is None:
        return {"returned": False, "correct": False, "reason": "no_chart"}
    orientation = "horizontal" if type(chart).__name__.startswith("Horizontal") else "vertical"
    categories, gt_series = list(chart.categories), truth["series"]
    count_ok = len(categories) == len(truth["categories"])
    labels_ok = [audit._norm(c) for c in categories] == [audit._norm(c) for c in truth["categories"]]
    predicted = list(chart.series)
    if len(predicted) == 1 and len(gt_series) == 1:
        pairs = [(0, 0)]
    else:
        pairs, used = [], set()
        for i, series in enumerate(predicted):
            k = next((k for k, t in enumerate(gt_series) if k not in used and series.name
                      and audit._norm(series.name) == audit._norm(t["name"] or "")), None)
            if k is not None:
                used.add(k)
                pairs.append((i, k))
    series_ok = len(predicted) == len(gt_series) and len(pairs) == len(gt_series)
    names_ok = series_ok and (len(gt_series) == 1 or all(
        predicted[i].name and audit._norm(predicted[i].name) == audit._norm(gt_series[k]["name"] or "")
        for i, k in pairs))
    errors = []
    if count_ok:
        for i, k in pairs:
            # A legend entry with no visible bars stands for zeros.
            values = predicted[i].values if predicted[i].has_bars else (0.0,) * len(categories)
            for p, t in zip(values, gt_series[k]["values"]):
                if t is not None:
                    errors.append(abs(p - t) / truth["axis_max"])
    values_ok = count_ok and series_ok and bool(errors) and max(errors) <= audit.VALUE_TOL
    checks = {"orientation_ok": orientation == truth["orientation"], "count_ok": count_ok,
              "series_ok": series_ok, "labels_ok": labels_ok, "names_ok": names_ok,
              "values_ok": values_ok}
    reason = next((name for name in ("orientation_ok", "count_ok", "series_ok", "labels_ok",
                                     "names_ok", "values_ok") if not checks[name]), "")
    return {"returned": True, "correct": not reason, "reason": reason.replace("_ok", "_wrong"),
            "max_err_frac": max(errors) if errors else None, **checks}


def combine(pipeline_built: bool, pipeline_correct: bool, vlm_correct: bool) -> bool:
    """Fallback: keep the pipeline's chart when it builds one, otherwise use Gemma's.
    A built chart is never second-guessed, since its correctness is unknown at run time."""
    return pipeline_correct if pipeline_built else vlm_correct


def _pct(part: int, whole: int) -> str:
    return f"{part / whole:.1%}" if whole else "-"


def cmd_report(args) -> None:
    rows = []
    for path in sorted(args.cache.glob("*.pkl")):
        data = pickle.loads(path.read_bytes())
        truth = audit.ground_truth(data["record"])
        row = {"chart_id": data["id"], "orientation": truth["orientation"],
               "seconds": data.get("seconds"), "error_stage": data.get("error_stage") or "",
               "end_marker_stripped": bool(data.get("end_marker_stripped")),
               **score_chart(data.get("chart"), truth)}
        pipeline = args.pipeline_cache / path.name if args.pipeline_cache else None
        if pipeline is not None and pipeline.exists():
            p = audit.analyse(pickle.loads(pipeline.read_bytes()))
            row.update(pipeline_built=p["status"] == "built",
                       pipeline_correct=bool(p["built_and_correct"]),
                       pipeline_group=p["group"])
            row["fallback_correct"] = combine(row["pipeline_built"], row["pipeline_correct"],
                                              row["correct"])
        rows.append(row)
    if not rows:
        raise SystemExit(f"No cached charts in {args.cache}")
    args.out.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    import csv
    with (args.out / "vlm_audit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    settings = args.cache / "run_settings.json"
    lines = ["# Gemma VLM vs pipeline (end-to-end audit charts)", ""]
    if settings.exists():
        s = json.loads(settings.read_text(encoding="utf-8"))
        lines += [f"Model `{s['model_id']}` ({s['dtype']}), {s['charts']} charts "
                  f"(subset {s['subset']} of limit {s['limit']}, seed {s['seed']}). "
                  f"Pipeline cache `{args.pipeline_cache or 'none'}`.", ""]
    for orientation in ("vertical", "horizontal"):
        part = [r for r in rows if r["orientation"] == orientation]
        if not part:
            continue
        n = len(part)
        both = [r for r in part if "pipeline_built" in r]
        vlm = sum(r["correct"] for r in part)
        lines += [f"## {orientation.capitalize()} bars ({n} charts)", "",
                  "| | correct |", "|---|---|"]
        if both:
            m = len(both)
            pipe = sum(r["pipeline_correct"] for r in both)
            fall = sum(r["fallback_correct"] for r in both)
            either = sum(r["pipeline_correct"] or r["correct"] for r in both)
            lines += [f"| pipeline (built and correct) | {pipe}/{m} = **{_pct(pipe, m)}** |",
                      f"| Gemma | {sum(r['correct'] for r in both)}/{m} = "
                      f"**{_pct(sum(r['correct'] for r in both), m)}** |",
                      f"| fallback: pipeline, else Gemma when blocked | {fall}/{m} = **{_pct(fall, m)}** |",
                      f"| either one correct (upper bound) | {either}/{m} = {_pct(either, m)} |", ""]
            blocked = [r for r in both if not r["pipeline_built"]]
            lines += [f"Pipeline blocked {len(blocked)} charts; Gemma got "
                      f"{sum(r['correct'] for r in blocked)} of them right "
                      f"({_pct(sum(r['correct'] for r in blocked), len(blocked))}).", ""]
            lines += ["Gemma on each pipeline failure group:", "",
                      "| pipeline group | charts | Gemma correct |", "|---|---|---|"]
            groups = Counter(r["pipeline_group"] or "pipeline_correct" for r in both)
            for group, count in groups.most_common():
                hit = sum(r["correct"] for r in both if (r["pipeline_group"] or "pipeline_correct") == group)
                lines.append(f"| {group} | {count} | {hit} ({_pct(hit, count)}) |")
            lines.append("")
        else:
            lines += [f"| Gemma | {vlm}/{n} = **{_pct(vlm, n)}** |", ""]
        lines += ["Why Gemma's chart is wrong (first failed check):", "",
                  "| reason | charts |", "|---|---|"]
        for reason, count in Counter(r["reason"] for r in part if not r["correct"]).most_common():
            lines.append(f"| {reason} | {count} |")
        stages = Counter(r["error_stage"] for r in part if r["error_stage"])
        if stages:
            lines += ["", "Gemma returned no chart: " + ", ".join(
                f"{stage} {count}" for stage, count in stages.most_common()) + "."]
        stripped = sum(r["end_marker_stripped"] for r in part)
        lines += ["", f"{stripped} answers had an end-of-turn marker after the JSON, "
                  "removed before parsing."]
        seconds = sorted(r["seconds"] for r in part if r["seconds"] is not None)
        if seconds:
            lines += ["", f"Median {seconds[len(seconds) // 2]:.1f} s per chart.", ""]
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run Gemma on the audit charts and cache each result")
    run.add_argument("--annotations", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--cache", type=Path, required=True)
    run.add_argument("--orientations", nargs="+", choices=("vertical", "horizontal"),
                     default=["vertical", "horizontal"])
    run.add_argument("--limit", type=int, help="as in the pipeline audit (charts per orientation)")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--subset", type=int, help="charts per orientation to run Gemma on")
    run.add_argument("--model-id", default="google/gemma-3-4b-it",
                     help="Hugging Face ID or a local checkpoint folder")
    run.add_argument("--device", default="auto")
    run.add_argument("--dtype", default="auto")
    run.add_argument("--max-new-tokens", type=int, default=1024)
    run.add_argument("--prompt", choices=("v1", "v2"), default="v2",
                     help="v1: the extractor's own prompt; v2: with a multi-value example")
    run.add_argument("--split-gpus", action="store_true",
                     help="spread the model over all GPUs (float32 on two T4s)")
    report = sub.add_parser("report", help="score the cached charts against the ground truth")
    report.add_argument("--cache", type=Path, required=True)
    report.add_argument("--pipeline-cache", type=Path,
                        help="audit_e2e.py cache of the same charts (omit for Gemma alone)")
    report.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    {"run": cmd_run, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
