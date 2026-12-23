"""Local dual-model DirectML benchmark runner (rsna_resnet18 + raptor_coatnet).

Never outputs PHI, patient names, UIDs, or private paths. Research software only;
produces raw logits and sigmoid-transformed scores without diagnostic thresholds.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .adapters.raptor_coatnet import (
    EXPECTED_SHA256 as RAPTOR_CKPT_SHA256,
    RSNA_CLASSES,
    ContractError as RaptorContractError,
    load_and_preprocess_study as load_raptor_study,
    sha256_file,
)
from .adapters.raptor_coatnet_onnx import (
    create_onnx_session as create_raptor_session,
    run_onnx_session as run_raptor_onnx,
)
from .adapters.rsna_resnet18 import (
    ContractError as ResnetContractError,
    load_and_preprocess_study as load_resnet_study,
)
from .adapters.rsna_resnet18_onnx import (
    create_onnx_session as create_resnet_session,
    run_onnx_session as run_resnet_onnx,
)
from .inspect import classify, number

DEFAULT_RESNET_ONNX = Path("models/rsna_resnet18_fp32_opset17.onnx")
DEFAULT_RAPTOR_ONNX = Path("models/raptor_coatnet_fp32_opset17.onnx")
DISCLAIMER = (
    "Forschungssoftware — Rohscores (Logits / Sigmoid-Transformierte), "
    "keine Wahrscheinlichkeiten, keine klinische Diagnose oder Entwarnung."
)


def _stage_filtered_mr_study(dicom_dir: Path, stage_dir: Path) -> Dict[str, Any]:
    """Stages only non-SWIFT, non-localizer MR DICOMs into stage_dir without PHI."""
    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError("missing_dependency:pydicom") from exc

    if not dicom_dir.is_dir():
        raise FileNotFoundError("dicom_directory_missing")

    series_files: Dict[Tuple[str, str], List[Tuple[Path, Any]]] = defaultdict(list)
    seen_sops = set()
    duplicates = 0
    unreadable_skipped = 0

    for path in sorted(dicom_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=False)
        except Exception:
            unreadable_skipped += 1
            continue
        if ds.get("Modality") != "MR":
            continue
        study_uid = ds.get("StudyInstanceUID")
        series_uid = ds.get("SeriesInstanceUID")
        sop_uid = ds.get("SOPInstanceUID")
        if not study_uid or not series_uid or not sop_uid:
            unreadable_skipped += 1
            continue
        if sop_uid in seen_sops:
            duplicates += 1
            continue
        seen_sops.add(sop_uid)
        series_files[(str(study_uid), str(series_uid))].append((path, ds))

    study_uids = {k[0] for k in series_files}
    if len(study_uids) == 0:
        raise ValueError("no_mr_series_found")
    if len(study_uids) > 1:
        raise ValueError("multiple_studies_in_input")

    swift_skipped = 0
    localizer_skipped = 0
    kept_series = 0
    staged_count = 0

    for (_, _), items in series_files.items():
        variant = classify(items[0][1])["variant"]
        if variant == "localizer":
            localizer_skipped += 1
            continue
        if variant == "swift-named":
            swift_skipped += 1
            continue
        kept_series += 1
        for src_path, _ in items:
            staged_count += 1
            dst_path = stage_dir / f"s{kept_series:02d}_{staged_count:05d}.dcm"
            try:
                os.link(src_path, dst_path)
            except OSError:
                shutil.copy2(src_path, dst_path)

    if kept_series == 0:
        raise ValueError("no_original_non_swift_non_localizer_series")

    warnings: List[str] = []
    if swift_skipped:
        warnings.append(f"swift_series_skipped:{swift_skipped}")
    if localizer_skipped:
        warnings.append(f"localizer_series_skipped:{localizer_skipped}")
    if duplicates:
        warnings.append(f"duplicate_sop_skipped:{duplicates}")
    if unreadable_skipped:
        warnings.append(f"non_mr_or_unreadable_skipped:{unreadable_skipped}")
    if kept_series != 4:
        warnings.append(f"unexpected_original_series_count:{kept_series}")

    return {
        "original_series_count": kept_series,
        "staged_instances": staged_count,
        "swift_series_skipped": swift_skipped,
        "localizer_series_skipped": localizer_skipped,
        "duplicate_sop_skipped": duplicates,
        "warnings": warnings,
    }


def _run_resnet_branch(
    staged_dir: Path,
    onnx_path: Path,
    provider: str,
    filter_warnings: List[str],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if not onnx_path.is_file():
        return {
            "model_id": "rsna_resnet18",
            "execution_status": "blocked",
            "backend": provider,
            "onnx_sha256": None,
            "preprocess_ms": 0.0,
            "inference_ms": 0.0,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "warnings": filter_warnings + ["onnx_model_missing"],
            "scores": None,
        }

    onnx_sha = sha256_file(onnx_path)
    try:
        t_prep = time.perf_counter()
        prep = load_resnet_study(staged_dir)
        preprocess_ms = round((time.perf_counter() - t_prep) * 1000.0, 3)

        sess = create_resnet_session(onnx_path, provider, allow_cpu_fallback=False)
        try:
            backend_name = "onnx_directml" if provider == "DmlExecutionProvider" else "onnx_cpu"
            res = run_resnet_onnx(
                sess,
                prep["images"],
                prep["metadata"],
                prep["series_mask"],
                backend_name=backend_name,
                onnx_sha256=onnx_sha,
            )
        finally:
            del sess
        res["warnings"] = filter_warnings + list(prep["warnings"]) + list(res.get("warnings", []))
        res["preprocess_ms"] = preprocess_ms
        res["inference_ms"] = res["runtime_ms"]
        res["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        res["onnx_sha256"] = onnx_sha
        return res
    except (ResnetContractError, Exception) as exc:
        err_code = str(exc) if isinstance(exc, ResnetContractError) else type(exc).__name__
        return {
            "model_id": "rsna_resnet18",
            "execution_status": "error",
            "backend": provider,
            "onnx_sha256": onnx_sha,
            "preprocess_ms": 0.0,
            "inference_ms": 0.0,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "warnings": filter_warnings + [err_code],
            "scores": None,
        }


def _run_raptor_branch(
    staged_dir: Path,
    onnx_path: Path,
    provider: str,
    filter_warnings: List[str],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if not onnx_path.is_file():
        return {
            "model_id": "raptor_coatnet",
            "execution_status": "blocked",
            "backend": provider,
            "onnx_sha256": None,
            "preprocess_ms": 0.0,
            "inference_ms": 0.0,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "warnings": filter_warnings + ["onnx_model_missing"],
            "scores": None,
        }

    onnx_sha = sha256_file(onnx_path)
    try:
        t_prep = time.perf_counter()
        prep = load_raptor_study(staged_dir)
        preprocess_ms = round((time.perf_counter() - t_prep) * 1000.0, 3)

        sess = create_raptor_session(onnx_path, provider, allow_cpu_fallback=False)
        try:
            backend_name = "onnx_directml" if provider == "DmlExecutionProvider" else "onnx_cpu"
            res = run_raptor_onnx(
                sess,
                prep["windows"],
                backend_name=backend_name,
                onnx_sha256=onnx_sha,
            )
        finally:
            del sess
        res["warnings"] = filter_warnings + list(prep["warnings"]) + list(res.get("warnings", []))
        res["preprocess_ms"] = preprocess_ms
        res["inference_ms"] = res["runtime_ms"]
        res["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        res["onnx_sha256"] = onnx_sha
        return res
    except (RaptorContractError, Exception) as exc:
        err_code = str(exc) if isinstance(exc, RaptorContractError) else type(exc).__name__
        return {
            "model_id": "raptor_coatnet",
            "execution_status": "error",
            "backend": provider,
            "onnx_sha256": onnx_sha,
            "preprocess_ms": 0.0,
            "inference_ms": 0.0,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "warnings": filter_warnings + [err_code],
            "scores": None,
        }


def run_dual_model_benchmark(
    dicom_dir: Path | str,
    resnet_onnx: Path | str = DEFAULT_RESNET_ONNX,
    raptor_onnx: Path | str = DEFAULT_RAPTOR_ONNX,
    provider: str = "DmlExecutionProvider",
) -> Dict[str, Any]:
    """Runs rsna_resnet18 and raptor_coatnet on filtered MR series without PHI."""
    run_id = str(uuid.uuid4())
    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp) / "study"
        stage_dir.mkdir(parents=True, exist_ok=True)
        filter_info = _stage_filtered_mr_study(Path(dicom_dir), stage_dir)

        resnet_res = _run_resnet_branch(
            stage_dir, Path(resnet_onnx), provider, list(filter_info["warnings"])
        )
        raptor_res = _run_raptor_branch(
            stage_dir, Path(raptor_onnx), provider, list(filter_info["warnings"])
        )

    rows = []
    for cls in RSNA_CLASSES:
        r18_scores = resnet_res.get("scores")
        rap_scores = raptor_res.get("scores")
        rows.append(
            {
                "class": cls,
                "rsna_resnet18_raw_logit": (
                    r18_scores["raw_logits"][cls] if r18_scores else None
                ),
                "rsna_resnet18_sigmoid": (
                    r18_scores["sigmoid_scores"][cls] if r18_scores else None
                ),
                "raptor_coatnet_raw_logit": (
                    rap_scores["raw_logits"][cls] if rap_scores else None
                ),
                "raptor_coatnet_sigmoid": (
                    rap_scores["sigmoid_scores"][cls] if rap_scores else None
                ),
            }
        )

    return {
        "run_id": run_id,
        "disclaimer": DISCLAIMER,
        "provider": provider,
        "series_filter": filter_info,
        "models": {
            "rsna_resnet18": {
                "execution_status": resnet_res["execution_status"],
                "backend": resnet_res["backend"],
                "onnx_sha256": resnet_res["onnx_sha256"],
                "preprocess_ms": resnet_res["preprocess_ms"],
                "inference_ms": resnet_res["inference_ms"],
                "total_ms": resnet_res["total_ms"],
                "warnings": resnet_res["warnings"],
            },
            "raptor_coatnet": {
                "execution_status": raptor_res["execution_status"],
                "backend": raptor_res["backend"],
                "onnx_sha256": raptor_res["onnx_sha256"],
                "checkpoint_sha256_expected": RAPTOR_CKPT_SHA256,
                "preprocess_ms": raptor_res["preprocess_ms"],
                "inference_ms": raptor_res["inference_ms"],
                "total_ms": raptor_res["total_ms"],
                "warnings": raptor_res["warnings"],
            },
        },
        "table": rows,
    }


def _fmt_num(val: Optional[float]) -> str:
    return "n/a" if val is None else f"{val:+.4f}"


def format_benchmark_markdown(report: Dict[str, Any]) -> str:
    sf = report["series_filter"]
    m1 = report["models"]["rsna_resnet18"]
    m2 = report["models"]["raptor_coatnet"]
    lines = [
        f"# Lokaler Modellvergleich (`{report['run_id']}`)",
        "",
        f"> {report['disclaimer']}",
        "",
        f"- **Provider:** `{report['provider']}`",
        f"- **Serienfilter:** `{sf['original_series_count']}` Original-MRT-Serien (`{sf['staged_instances']}` Slices), "
        f"`{sf['swift_series_skipped']}` SWIFT übersprungen, `{sf['localizer_series_skipped']}` Localizer übersprungen",
        "",
        "| Klasse | ResNet18 Logit | ResNet18 Sigmoid | Raptor Logit | Raptor Sigmoid |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["table"]:
        lines.append(
            f"| {row['class']} | {_fmt_num(row['rsna_resnet18_raw_logit'])} | "
            f"{_fmt_num(row['rsna_resnet18_sigmoid'])} | "
            f"{_fmt_num(row['raptor_coatnet_raw_logit'])} | "
            f"{_fmt_num(row['raptor_coatnet_sigmoid'])} |"
        )
    lines.extend(
        [
            "",
            "## Laufzeiten & Warnungen",
            f"- **rsna_resnet18:** Status `{m1['execution_status']}`, "
            f"Preprocess `{m1['preprocess_ms']} ms`, Inferenz `{m1['inference_ms']} ms`, "
            f"Gesamt `{m1['total_ms']} ms`, Warnungen: `{m1['warnings']}`",
            f"- **raptor_coatnet:** Status `{m2['execution_status']}`, "
            f"Preprocess `{m2['preprocess_ms']} ms`, Inferenz `{m2['inference_ms']} ms`, "
            f"Gesamt `{m2['total_ms']} ms`, Warnungen: `{m2['warnings']}`",
        ]
    )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Lokaler DirectML-Benchmark (ResNet18 + Raptor CoAtNet)")
    parser.add_argument("--dicom-dir", type=Path, default=Path("data/dicom"))
    parser.add_argument("--resnet-onnx", type=Path, default=DEFAULT_RESNET_ONNX)
    parser.add_argument("--raptor-onnx", type=Path, default=DEFAULT_RAPTOR_ONNX)
    parser.add_argument("--provider", default="DmlExecutionProvider")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    report = run_dual_model_benchmark(
        dicom_dir=args.dicom_dir,
        resnet_onnx=args.resnet_onnx,
        raptor_onnx=args.raptor_onnx,
        provider=args.provider,
    )
    md = format_benchmark_markdown(report)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_path = args.out_dir / f"benchmark_{report['run_id']}.md"
    json_path = args.out_dir / f"benchmark_{report['run_id']}.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(md)
    print(f"\nGespeichert: {md_path} | {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
