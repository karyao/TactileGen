"""Validate an image and run the chart analysis stages, without depending on Gradio."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
import logging
from pathlib import Path
from typing import Any

from src.bar_orientation import (
    MIN_BAR_CONFIDENCE,
    MIN_ORIENTATION_SCORE,
    MIN_ORIENTATION_SHARE,
    BarOrientationResult,
    resolve_bar_orientation,
)
from src.contracts import (
    ChartInterpretationError,
    TEXT_ROLES,
    DetectionFrame,
    LegendMappingFrame,
    OCRFrame,
    VerticalBarSpec,
)
from src.detection import DEFAULT_IMGSZ, run_detection, validate_imgsz
from src.diagnostics.tracking import AnalysisDiagnostics
from src.gradio_ui.settings import (
    MAX_UPLOAD_BYTES,
    MAX_IMAGE_PIXELS,
    SUPPORTED_FORMATS,
    DEFAULT_OCR_LANGUAGE,
    OCR_WARNING,
    LEGEND_WARNING,
    RECONSTRUCTION_WARNING,
    LOGGER,
)
from src.reconstruction.legend_matcher import filter_bars_by_legend, match_legend_to_bars
from src.bar_filter import drop_unmatched_bars
from src.ocr import run_ocr
from src.presentation import render_detection_overlay, summarize_detections
from src.reconstruction.vertical import reconstruct_vbar
from src.reconstruction.horizontal import (
    reconstruct_hbar,
)
from src.tactile.completeness import (
    Completeness,
    check_completeness,
    completeness_from_error,
    cut_off_flags,
)
from src.ocr.rapidocr import RapidOCRBackend
from src.ocr.config import DEFAULT_OCR_ENGINE
from src.tactile.category_reread import reread_categories, should_reread_categories


class UploadValidationError(ValueError):
    """An upload problem that is safe to explain in the browser."""


@dataclass(frozen=True)
class AnalysisResult:
    """Successful stages and warnings from one analysis, ready for presentation."""

    summary: str
    overlay_rgb: Any
    detection_count: int
    detection_frame: DetectionFrame
    ocr_frame: OCRFrame | None
    ocr_warning: str | None
    legend_mapping: LegendMappingFrame | None = None
    legend_warning: str | None = None
    spec: VerticalBarSpec | None = None
    completeness: Completeness | None = None
    reconstruction_warning: str | None = None
    diagnostics: AnalysisDiagnostics | None = None
    orientation_result: BarOrientationResult | None = None


@dataclass(frozen=True)
class _ValidatedImage:
    path: Path
    pixels: Any


@dataclass(frozen=True)
class _OCRResult:
    frame: OCRFrame | None
    warning: str | None


@dataclass(frozen=True)
class _LegendResult:
    frame: DetectionFrame
    mapping: LegendMappingFrame | None
    warning: str | None
    mismatched_bar_ids: tuple[str, ...]
    removed_bar_ids: tuple[str, ...]
    selection_error: str | None


@dataclass(frozen=True)
class _ReconstructionResult:
    spec: VerticalBarSpec | None
    completeness: Completeness | None
    warning: str | None


def orientation_summary(result: BarOrientationResult) -> str:
    """Describe the decision and any required rerun in the browser."""
    if result.status == "resolved":
        return (
            f"**Bar orientation: {result.orientation}** ({result.source}). "
            f"Suppressed {len(result.suppressed_ids)} opposite-orientation detections."
        )
    explanations = {
        "no_qualifying_bars": "No usable bars were detected.",
        "insufficient_evidence": "The detected bars provide too little evidence.",
        "ambiguous_orientation": "The detected bars provide conflicting orientation evidence.",
        "requested_orientation_unavailable": (
            f"No usable {result.preference} bars were detected. "
            "Check the requested orientation or image."
        ),
    }
    return (
        "Bar orientation is unclear. Choose Vertical or Horizontal and analyze again. "
        + explanations[result.reason]
        + " OCR, legend matching, and reconstruction were skipped."
    )


def _report_progress(progress, fraction: float, description: str) -> None:
    if progress is not None:
        progress(fraction, desc=description)


def decode_upload(image_path: str | Path | None):
    """Validate uploaded content and return its server path and BGR pixels."""
    import cv2
    from PIL import Image, UnidentifiedImageError

    if image_path is None:
        raise UploadValidationError("Choose a chart image before analyzing it.")
    path = Path(image_path)
    if not path.is_file():
        raise UploadValidationError("Choose a chart image before analyzing it.")
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise UploadValidationError("The image must be 20 MB or smaller.")
    try:
        with Image.open(path) as source:
            if source.format not in SUPPORTED_FORMATS:
                raise UploadValidationError("Upload a PNG, JPEG, or WebP image.")
            width, height = source.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise UploadValidationError(
                    "The decoded image must contain no more than 40 megapixels."
                )
            source.verify()
    except UploadValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise UploadValidationError(
            "The decoded image must contain no more than 40 megapixels."
        ) from exc
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise UploadValidationError(
            "The uploaded image could not be read. Try exporting it again."
        ) from exc

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise UploadValidationError(
            "The uploaded image could not be read. Try exporting it again."
        )
    return path, image


def _stage(diagnostics: AnalysisDiagnostics | None, name: str, **kwargs):
    return diagnostics.stage(name, **kwargs) if diagnostics is not None else nullcontext()


def _validate_image(image_path, imgsz, progress, diagnostics) -> _ValidatedImage:
    if diagnostics is not None:
        diagnostics.detection_request(imgsz)
    with _stage(diagnostics, "validation"):
        try:
            validate_imgsz(imgsz)
        except ValueError as exc:
            raise UploadValidationError(str(exc)) from exc
        _report_progress(progress, 0.05, "Validating image")
        path, image = decode_upload(image_path)
        if diagnostics is not None:
            diagnostics.record["image"] = {
                "name": path.name,
                "width": image.shape[1],
                "height": image.shape[0],
            }
        return _ValidatedImage(path, image)


def _detect(model, source: _ValidatedImage, confidence, nms_iou, device, imgsz,
            progress, diagnostics) -> DetectionFrame:
    with _stage(diagnostics, "detection"):
        _report_progress(progress, 0.20, "Detecting chart elements")
        options = {"diagnostics": diagnostics} if diagnostics is not None else {}
        frame = run_detection(
            model, source.path, confidence=confidence, nms_iou=nms_iou,
            device=device, imgsz=imgsz, **options,
        )
        if source.pixels.shape[:2] != (frame.height, frame.width):
            raise ValueError("image dimensions do not match the detection frame")
        if diagnostics is not None:
            diagnostics.snapshot("detections", frame)
            diagnostics.source_images(source.pixels, frame)
            diagnostics.record["counts"].update(
                detections=len(frame.detections),
                text_regions=sum(d.role in TEXT_ROLES for d in frame.detections),
            )
        return frame


def _resolve_orientation(raw_frame, preference, diagnostics) -> BarOrientationResult:
    with _stage(diagnostics, "orientation_resolution"):
        result = resolve_bar_orientation(raw_frame, preference)
        if diagnostics is not None:
            resolved = result.status == "resolved"
            effective = result.effective_frame
            diagnostics.event(
                "orientation_resolution",
                "bar_orientation_resolved" if resolved else "bar_orientation_uncertain",
                preference=result.preference,
                status=result.status,
                source=result.source,
                reason=result.reason,
                orientation=result.orientation,
                vertical_score=result.vertical_score,
                horizontal_score=result.horizontal_score,
                min_bar_confidence=MIN_BAR_CONFIDENCE,
                min_orientation_score=MIN_ORIENTATION_SCORE,
                min_orientation_share=MIN_ORIENTATION_SHARE,
                suppressed_ids=list(result.suppressed_ids),
                raw_detections=len(raw_frame.detections),
                effective_detections=len(effective.detections) if resolved else None,
            )
            if resolved:
                assert effective is not None
                diagnostics.snapshot("effective_detections", effective)
                diagnostics.record["counts"]["effective_detections"] = len(effective.detections)
            else:
                diagnostics.warning("bar_orientation_uncertain", "orientation_resolution")
        return result


def _read_text(model, image, frame, backend, backend_factory, language,
               progress, diagnostics) -> _OCRResult:
    _report_progress(progress, 0.60, "Reading detected text")
    try:
        with _stage(diagnostics, "ocr"):
            selected_backend = (
                backend_factory() if backend_factory is not None
                else backend if backend is not None else RapidOCRBackend()
            )
            if diagnostics is not None:
                diagnostics.capture_metadata(model, selected_backend, language)
            options = {"diagnostics": diagnostics} if diagnostics is not None else {}
            ocr_frame = run_ocr(image, frame, selected_backend, language, **options)
            if diagnostics is not None:
                diagnostics.snapshot("ocr", ocr_frame)
                readable = sum(bool(r.text.strip()) for r in ocr_frame.regions)
                diagnostics.record["counts"].update(
                    ocr_returned_regions=len(ocr_frame.regions), ocr_readable=readable,
                    ocr_empty=len(ocr_frame.regions) - readable,
                )
                diagnostics.log(
                    "ocr text_regions=%s returned=%s readable=%s empty=%s",
                    diagnostics.record["counts"]["text_regions"], len(ocr_frame.regions),
                    readable, len(ocr_frame.regions) - readable,
                )
            return _OCRResult(ocr_frame, None)
    except Exception:
        if diagnostics is not None:
            diagnostics.warning("ocr_unavailable", "ocr")
        else:
            LOGGER.exception("Chart text recognition failed")
        return _OCRResult(None, OCR_WARNING)


def _match_legend(image, initial_frame, ocr_frame, horizontal,
                  keep_legend_matches, progress, diagnostics) -> _LegendResult:
    _report_progress(progress, 0.80, "Matching legend series")
    frame = initial_frame
    mapping = None
    warning = None
    mismatched_bar_ids = ()
    removed_bar_ids = []
    selection_error = None
    options = {"diagnostics": diagnostics} if diagnostics is not None else {}
    try:
        with _stage(diagnostics, "legend_matching"):
            if not horizontal:
                frame = drop_unmatched_bars(
                    frame, match_legend_to_bars(image, frame, ocr_frame, resolve_by_colour=False)
                ) or frame
            colour_filter = filter_bars_by_legend(
                image, frame, ocr_frame,
                bar_role="horizontal_bar" if horizontal else "vertical_bar",
                **options,
            )
            mapping = colour_filter.mapping
            mismatched_bar_ids = colour_filter.mismatched_bar_ids
            if mismatched_bar_ids:
                warning = (
                    f"{len(mismatched_bar_ids)} candidate bar detection(s) could not be "
                    "matched to the legend. Reconstruction may exclude some candidates; "
                    "review the series assignments."
                )
            if diagnostics is not None:
                diagnostics.snapshot("legend", mapping)
                diagnostics.record["counts"]["colour_mismatched_bars"] = len(mismatched_bar_ids)
                diagnostics.record["counts"]["colour_kept_bars"] = sum(
                    item.outcome == "kept" for item in colour_filter.decisions)
            if keep_legend_matches:
                kept_ids = {item.bar_id for item in colour_filter.decisions
                            if item.outcome == "kept"}
                role = "horizontal_bar" if horizontal else "vertical_bar"
                removed_bar_ids = [d.id for d in frame.detections
                                   if d.role == role and d.id not in kept_ids]
                frame = replace(frame, detections=tuple(
                    d for d in frame.detections if d.role != role or d.id in kept_ids))
                mapping = replace(mapping, assignments=tuple(
                    a for a in mapping.assignments if a.bar_id in kept_ids))
                mismatched_bar_ids = ()
                warning = None
                if not kept_ids:
                    selection_error = (
                        "No bars could be verified against a detected legend colour. "
                        "Turn off Keep only legend-matched bars to review more detected bars, "
                        "or use an image with a clearer legend."
                    )
                if diagnostics is not None:
                    diagnostics.event("legend_matching", "legend_bar_selection",
                        kept_bar_ids=sorted(kept_ids), removed_bar_ids=removed_bar_ids)
                    diagnostics.snapshot("selected_detections", frame)
                    diagnostics.record["counts"]["legend_removed_bars"] = len(removed_bar_ids)
    except Exception:
        if diagnostics is not None:
            diagnostics.warning("legend_matching_unavailable", "legend_matching")
        else:
            LOGGER.exception("Legend-to-bar matching failed")
        warning = LEGEND_WARNING
    return _LegendResult(frame, mapping, warning, tuple(mismatched_bar_ids),
                         tuple(removed_bar_ids), selection_error)


def _reconstruction_candidate(image, legend, ocr_frame, horizontal,
                              keep_legend_matches, diagnostics):
    options = {"diagnostics": diagnostics} if diagnostics is not None else {}
    reconstruct = reconstruct_hbar if horizontal else reconstruct_vbar
    reconstructed = reconstruct(
        legend.frame, ocr_frame, image, legend_mapping=legend.mapping,
        mismatched_bar_ids=legend.mismatched_bar_ids,
        **({} if horizontal else options),
        **({"rescue_bars": False} if keep_legend_matches else {}),
    )
    edge_flags = cut_off_flags(legend.frame, image, **options)
    return replace(
        reconstructed,
        flags=[*reconstructed.flags, *edge_flags,
               *([f"legend_bars_removed:{len(legend.removed_bar_ids)}"]
                 if legend.removed_bar_ids else [])],
    )


def _retry_category_labels(candidate, orientation_frame, image, ocr_engine,
                           orientation, diagnostics):
    if not should_reread_categories(ocr_engine, orientation, candidate):
        return candidate, False
    try:
        retried = reread_categories(candidate, orientation_frame, image)
    except Exception as exc:
        if diagnostics is not None:
            diagnostics.exception("reconstruction", exc)
            diagnostics.log("stage=category_reread outcome=failed type=%s message=%s",
                            type(exc).__name__, str(exc).replace("\n", " ")[:240],
                            level=logging.ERROR)
            diagnostics.warning("category_reread_unavailable", "reconstruction")
        else:
            LOGGER.exception("Category label retry was unavailable")
        return candidate, True
    if diagnostics is not None:
        for flag in retried.flags:
            if flag.startswith("category_reread_index:"):
                index = int(flag.split(":", 1)[1])
                diagnostics.event(
                    "reconstruction", "category_reread",
                    category_index=index,
                    original_text=candidate.categories[index],
                    recovered_text=retried.categories[index],
                )
    return retried, False


def _record_candidate(candidate, diagnostics):
    if diagnostics is not None:
        diagnostics.snapshot("spec", candidate)
        diagnostics.record["spec_flags"] = list(candidate.flags)
        for flag in candidate.flags:
            diagnostics.warning(flag.split(":", 1)[0], "reconstruction", flag=flag)


def _reconstruct(image, orientation_frame, legend: _LegendResult, ocr_frame,
                 orientation, ocr_engine, keep_legend_matches, progress,
                 diagnostics) -> _ReconstructionResult:
    _report_progress(progress, 0.90, "Reconstructing chart values")
    frame = legend.frame
    spec = None
    completeness = None
    warning = None
    options = {"diagnostics": diagnostics} if diagnostics is not None else {}
    horizontal = orientation == "horizontal"
    if legend.selection_error:
        completeness = Completeness("cannot_build", blockers=[legend.selection_error])
        if diagnostics is not None:
            diagnostics.skip("reconstruction", "no verified legend matches")
    elif ocr_frame is None or legend.mapping is None:
        warning = RECONSTRUCTION_WARNING
        if diagnostics is not None:
            dependencies = (("ocr", ocr_frame), ("legend_matching", legend.mapping))
            missing = [name for name, value in dependencies if value is None]
            diagnostics.skip("reconstruction", "unavailable dependencies: " + ", ".join(missing))
            diagnostics.warning("reconstruction_unavailable", "reconstruction")
    else:
        try:
            with _stage(diagnostics, "reconstruction", blocked_errors=(ChartInterpretationError,)):
                candidate = _reconstruction_candidate(
                    image, legend, ocr_frame, horizontal, keep_legend_matches, diagnostics,
                )
                candidate, retry_unavailable = _retry_category_labels(
                    candidate, orientation_frame, image, ocr_engine, orientation, diagnostics,
                )
                _record_candidate(candidate, diagnostics)
                assessment = check_completeness(candidate, **options)
                if retry_unavailable:
                    assessment = replace(assessment, notes=[
                        *assessment.notes,
                        "Category label retry was unavailable; review the original labels.",
                    ])
                spec = candidate
                completeness = assessment
        except ChartInterpretationError as exc:
            if diagnostics is not None:
                diagnostics.warning("chart_interpretation_blocked", "reconstruction")
            completeness = completeness_from_error(exc, frame)
        except Exception:
            if diagnostics is not None:
                diagnostics.warning("reconstruction_unavailable", "reconstruction")
            else:
                LOGGER.exception("Chart reconstruction failed")
            warning = RECONSTRUCTION_WARNING
    if diagnostics is not None and completeness is not None:
        diagnostics.record["completeness_status"] = completeness.status
        diagnostics.snapshot("completeness", completeness)
    return _ReconstructionResult(spec, completeness, warning)


def _uncertain_frame(raw_frame, orientation_result, diagnostics) -> DetectionFrame:
    frame = replace(raw_frame, detections=tuple(
        d for d in raw_frame.detections
        if d.role not in ("vertical_bar", "horizontal_bar")
    ))
    if diagnostics is not None:
        reason = "bar_orientation_uncertain: " + orientation_result.reason
        for name in ("ocr", "legend_matching", "reconstruction"):
            diagnostics.skip(name, reason)
    return frame


def _present(image, frame, ocr_frame, legend_mapping, orientation_result,
             keep_legend_matches, removed_bar_ids, progress, diagnostics):
    import cv2

    with _stage(diagnostics, "presentation"):
        _report_progress(progress, 0.95, "Rendering annotations")
        overlay = render_detection_overlay(image, frame, legend_mapping=legend_mapping)
        if diagnostics is not None:
            diagnostics.image("annotated.png", overlay)
        rgb_overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        summary = summarize_detections(frame, ocr=ocr_frame, legend_mapping=legend_mapping)
        summary = orientation_summary(orientation_result) + "\n\n" + summary
        if keep_legend_matches and orientation_result.status == "resolved":
            summary += (f"\n\n**Legend bar selection:** removed {len(removed_bar_ids)} "
                        "bar detection(s) without a verified legend colour match.")
        _report_progress(progress, 1.0, "Analysis result ready")
        return summary, rgb_overlay


def analyze_image(
    model,
    image_path: str | Path,
    confidence: float,
    nms_iou: float,
    *,
    bar_orientation: str = "auto",
    keep_legend_matches: bool = False,
    imgsz: int = DEFAULT_IMGSZ,
    language: str = DEFAULT_OCR_LANGUAGE,
    ocr_engine: str = DEFAULT_OCR_ENGINE,
    ocr_backend=None,
    ocr_backend_factory: Callable[[], Any] | None = None,
    device: str | None = None,
    progress: Callable[..., None] | None = None,
    diagnostics: AnalysisDiagnostics | None = None,
) -> AnalysisResult:
    """Detect, resolve bar orientation, then read and reconstruct one chart.

    Uncertain orientation returns non-bar annotations without starting OCR.
    ``detection_frame`` contains effective detections, or the non-bar display
    frame when uncertain; diagnostics retain the raw detector output.
    """
    if ocr_backend is not None and ocr_backend_factory is not None:
        raise ValueError("Supply either ocr_backend or ocr_backend_factory, not both")

    source = _validate_image(image_path, imgsz, progress, diagnostics)
    raw_frame = _detect(model, source, confidence, nms_iou, device, imgsz,
                        progress, diagnostics)
    orientation_result = _resolve_orientation(raw_frame, bar_orientation, diagnostics)

    if orientation_result.status == "resolved":
        orientation_frame = orientation_result.effective_frame
        assert orientation_frame is not None
        ocr = _read_text(model, source.pixels, orientation_frame, ocr_backend,
                         ocr_backend_factory, language, progress, diagnostics)
        legend = _match_legend(source.pixels, orientation_frame, ocr.frame,
                               orientation_result.orientation == "horizontal",
                               keep_legend_matches, progress, diagnostics)
        reconstruction = _reconstruct(
            source.pixels, orientation_frame, legend, ocr.frame,
            orientation_result.orientation, ocr_engine, keep_legend_matches,
            progress, diagnostics,
        )
        frame = legend.frame
        legend_mapping = legend.mapping
        removed_bar_ids = legend.removed_bar_ids
    else:
        frame = _uncertain_frame(raw_frame, orientation_result, diagnostics)
        ocr = _OCRResult(None, None)
        legend = _LegendResult(frame, None, None, (), (), None)
        reconstruction = _ReconstructionResult(None, None, None)
        legend_mapping = None
        removed_bar_ids = ()

    summary, rgb_overlay = _present(
        source.pixels, frame, ocr.frame, legend_mapping, orientation_result,
        keep_legend_matches, removed_bar_ids, progress, diagnostics,
    )
    return AnalysisResult(
        summary=summary,
        overlay_rgb=rgb_overlay,
        detection_count=len(frame.detections),
        detection_frame=frame,
        ocr_frame=ocr.frame,
        ocr_warning=ocr.warning,
        legend_mapping=legend_mapping,
        legend_warning=legend.warning,
        spec=reconstruction.spec,
        completeness=reconstruction.completeness,
        reconstruction_warning=reconstruction.warning,
        diagnostics=diagnostics,
        orientation_result=orientation_result,
    )
