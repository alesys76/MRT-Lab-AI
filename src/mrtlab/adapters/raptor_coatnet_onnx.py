"""ONNX FP32 export and CPU/DirectML parity runner for raptor_coatnet."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .raptor_coatnet import (
    EXPECTED_SHA256,
    K_EVAL,
    MODEL_ID,
    MODEL_RES,
    PREPROCESSING_VERSION,
    REVISION,
    RSNA_CLASSES,
    ContractError,
    load_verified_raptor_model,
    sha256_file,
)


def export_raptor_coatnet_onnx(
    checkpoint_path: Path | str,
    output_onnx_path: Path | str,
    expected_sha256: str = EXPECTED_SHA256,
    opset_version: int = 17,
) -> Dict[str, Any]:
    """Exports verified raptor_coatnet CPU model to static FP32 ONNX."""
    import onnx
    import torch

    model, actual_sha = load_verified_raptor_model(
        checkpoint_path, expected_sha256=expected_sha256
    )
    dummy_windows = torch.zeros((1, K_EVAL, 3, MODEL_RES, MODEL_RES), dtype=torch.float32)

    out_path = Path(output_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        (dummy_windows,),
        str(out_path),
        input_names=["windows"],
        output_names=["raw_logits"],
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
        external_data=False,
    )

    onnx.checker.check_model(str(out_path))
    return {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "checkpoint_sha256": actual_sha,
        "onnx_sha256": sha256_file(out_path),
        "onnx_size_bytes": out_path.stat().st_size,
        "opset_version": opset_version,
        "dtype": "float32",
        "static_shapes": {
            "windows": [1, K_EVAL, 3, MODEL_RES, MODEL_RES],
            "raw_logits": [1, len(RSNA_CLASSES)],
        },
    }


def _summarize_profile(profile_file: Path) -> Dict[str, Any]:
    events = json.loads(profile_file.read_text(encoding="utf-8"))
    provider_counts: Dict[str, int] = {}
    cpu_fallback_ops: Dict[str, int] = {}
    for ev in events:
        args = ev.get("args") or {}
        prov = args.get("provider")
        if not prov:
            continue
        provider_counts[prov] = provider_counts.get(prov, 0) + 1
        if prov == "CPUExecutionProvider":
            op_name = str(args.get("op_name", "unknown"))
            cpu_fallback_ops[op_name] = cpu_fallback_ops.get(op_name, 0) + 1
    return {
        "provider_node_counts": provider_counts,
        "gpu_node_observed": provider_counts.get("DmlExecutionProvider", 0) > 0,
        "cpu_fallback_ops": cpu_fallback_ops,
    }


def create_onnx_session(
    onnx_path: Path | str,
    provider: str,
    profile_dir: Optional[Path | str] = None,
    allow_cpu_fallback: bool = False,
) -> Any:
    import onnxruntime as ort

    available = ort.get_available_providers()
    if provider not in available:
        raise ContractError(f"provider_unavailable:{provider}")

    opts = ort.SessionOptions()
    if provider == "DmlExecutionProvider":
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if profile_dir is not None:
        Path(profile_dir).mkdir(parents=True, exist_ok=True)
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(profile_dir) / f"prof_raptor_{provider}")

    providers = (
        [provider, "CPUExecutionProvider"]
        if (provider != "CPUExecutionProvider" and allow_cpu_fallback)
        else [provider]
    )
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)


def run_onnx_session(
    session: Any,
    windows: np.ndarray,
    backend_name: str,
    onnx_sha256: Optional[str] = None,
    collect_profile: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw = session.run(
        ["raw_logits"],
        {"windows": windows.astype(np.float32, copy=False)},
    )[0]
    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    if not np.isfinite(raw).all():
        raise ContractError("non_finite_onnx_logits")
    raw_1d = raw.reshape(-1)
    sig_1d = 1.0 / (1.0 + np.exp(-raw_1d))

    profile_summary = None
    if collect_profile:
        prof_path = Path(session.end_profiling())
        profile_summary = _summarize_profile(prof_path)

    return {
        "run_id": str(uuid.uuid4()),
        "model_id": MODEL_ID,
        "revision": REVISION,
        "sha256": onnx_sha256,
        "preprocessing_version": PREPROCESSING_VERSION,
        "backend": backend_name,
        "execution_status": "success",
        "warnings": [],
        "scores": {
            "raw_logits": {cls: float(raw_1d[i]) for i, cls in enumerate(RSNA_CLASSES)},
            "sigmoid_scores": {cls: float(sig_1d[i]) for i, cls in enumerate(RSNA_CLASSES)},
        },
        "runtime_ms": runtime_ms,
        "profile": profile_summary,
    }
