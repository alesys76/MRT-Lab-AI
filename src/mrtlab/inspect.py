"""Metadata-only inspector. Never outputs raw DICOM strings, identifiers or paths."""
import math
import re
from collections import defaultdict
from pathlib import Path

TAGS = [
    "Modality", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID",
    "SeriesDescription", "SeriesNumber", "ImageType", "ScanOptions",
    "MRAcquisitionType", "ImageOrientationPatient", "NumberOfFrames",
    "RepetitionTime", "EchoTime", "SliceThickness", "PixelSpacing",
    "MagneticFieldStrength", "Rows", "Columns", "SharedFunctionalGroupsSequence",
    "PerFrameFunctionalGroupsSequence",
]


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def plane(iop):
    try:
        a, b, c, d, e, f = map(float, iop)
        v = (b*f-c*e, c*d-a*f, a*e-b*d)
        norm = math.sqrt(sum(x*x for x in v))
        if not math.isfinite(norm) or norm < 0.01:
            return "unknown"
        axis = max(range(3), key=lambda i: abs(v[i]))
        return ("SAG", "COR", "AX")[axis] if abs(v[axis])/norm >= 0.9 else "oblique"
    except (TypeError, ValueError):
        return "unknown"


def classify(ds):
    desc = str(ds.get("SeriesDescription", "")).upper()
    words = set(re.findall(r"[A-Z0-9]+", desc))
    options = ds.get("ScanOptions", [])
    if isinstance(options, str):
        options = [options]
    tokens = {str(x).upper() for x in options}
    contrast = next((w for w in ("PD", "T1", "T2", "STIR", "QDESS", "DESS") if w in words), "unknown")
    if "LOCALIZER" in words or "SCOUT" in words:
        kind = "localizer"
    elif "SWIFT" in words:
        kind = "swift-named"
    else:
        kind = "other"
    return {
        "series_number": number(ds.get("SeriesNumber")),
        "plane": plane(ds.get("ImageOrientationPatient")),
        "contrast_hint": contrast,
        "fat_suppression_hint": "present" if {"FS", "FATSAT", "SPAIR"}.intersection(words | tokens) else "unknown",
        "variant": kind,
        "acquisition": str(ds.get("MRAcquisitionType")) if ds.get("MRAcquisitionType") in ("2D", "3D") else "unknown",
        "tr_ms": number(ds.get("RepetitionTime")),
        "te_ms": number(ds.get("EchoTime")),
        "slice_mm": number(ds.get("SliceThickness")),
        "field_t": number(ds.get("MagneticFieldStrength")),
        "rows": number(ds.get("Rows")),
        "columns": number(ds.get("Columns")),
    }


def inspect_directory(root):
    import pydicom
    root = Path(root)
    if not root.is_dir():
        raise ValueError("directory missing")
    series = defaultdict(list)
    ignored = 0
    duplicates = 0
    seen = set()
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=TAGS)
            if ds.get("Modality") != "MR":
                continue
            key = (ds.get("StudyInstanceUID"), ds.get("SeriesInstanceUID"))
            if not all(key):
                ignored += 1
                continue
            sop = ds.get("SOPInstanceUID")
            if sop and sop in seen:
                duplicates += 1
                continue
            if sop:
                seen.add(sop)
            series[key].append(ds)
        except (OSError, ValueError, pydicom.errors.InvalidDicomError):
            ignored += 1
    output = []
    for instances in series.values():
        head = classify(instances[0])
        frames = [number(ds.get("NumberOfFrames", 1)) for ds in instances]
        enhanced = any(ds.get("SharedFunctionalGroupsSequence") is not None or
                       ds.get("PerFrameFunctionalGroupsSequence") is not None or
                       (f or 0) > 1 for ds, f in zip(instances, frames))
        variations = sorted(k for k in head if any(classify(ds)[k] != head[k] for ds in instances[1:]))
        head.update({
            "instances": len(instances),
            "frames": sum(int(f) for f in frames) if all(f is not None and f >= 1 for f in frames) else None,
            "enhanced_or_multiframe": enhanced,
            "varying_fields": variations,
            "inference_ready": False,
        })
        output.append(head)
    output.sort(key=lambda s: (s["series_number"] is None, s["series_number"] or 0, s["variant"]))
    return {"series_count": len(output), "study_count": len({k[0] for k in series}),
            "duplicate_sop_skipped": duplicates, "unreadable_or_unidentified": ignored,
            "series": output, "note": "Metadata hints only; no pixel/geometry QC; no inference."}
