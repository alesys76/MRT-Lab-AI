"""ONNX FP32 export and CPU/DirectML parity runner for rsna_resnet18."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .rsna_resnet18 import (
    EXPECTED_SHA256,
    IMAGE_SIZE,
    MAX_SERIES,
    MODEL_ID,
    NUM_SLICES,
    PREPROCESSING_VERSION,
    REVISION,
    RSNA_CLASSES,
    ContractError,
    _build_resnet18_mil_model,
    sha256_file,
    verify_checkpoint,
)


def export_rsna_resnet18_onnx(
    checkpoint_path: Path | str,
    output_onnx_path: Path | str,
    expected_sha256: str = EXPECTED_SHA256,
    opset_version: int = 17,
) -> Dict[str, Any]:
    """Exports verified rsna_resnet18 CPU model to static FP32 ONNX."""
    ckpt = Path(checkpoint_path)
    ok, actual_sha, reason = verify_checkpoint(ckpt, expected_sha256=expected_sha256)
    if not ok:
        raise ContractError(reason or "checkpoint_invalid")

    import onnx
    import torch

    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model = _build_resnet18_mil_model()
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    dummy_images = torch.zeros(
        (1, MAX_SERIES, NUM_SLICES, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32
    )
    dummy_meta = torch.zeros((1, MAX_SERIES, 10), dtype=torch.float32)
    dummy_mask = torch.ones((1, MAX_SERIES), dtype=torch.float32)

    out_path = Path(output_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        (dummy_images, dummy_meta, dummy_mask),
        str(out_path),
        input_names=["images", "metadata", "series_mask"],
        output_names=["raw_logits"],
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
        external_data=False,
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    return {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "checkpoint_sha256": actual_sha,
        "onnx_sha256": sha256_file(out_path),
        "onnx_size_bytes": out_path.stat().st_size,
        "opset_version": opset_version,
        "dtype": "float32",
        "static_shapes": {
            "images": [1, MAX_SERIES, NUM_SLICES, 1, IMAGE_SIZE, IMAGE_SIZE],
            "metadata": [1, MAX_SERIES, 10],
            "series_mask": [1, MAX_SERIES],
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
        opts.profile_file_prefix = str(Path(profile_dir) / f"prof_{provider}")

    providers = [provider, "CPUExecutionProvider"] if (provider != "CPUExecutionProvider" and allow_cpu_fallback) else [provider]
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)


def run_onnx_session(
    session: Any,
    images: np.ndarray,
    metadata: np.ndarray,
    series_mask: np.ndarray,
    backend_name: str,
    onnx_sha256: Optional[str] = None,
    collect_profile: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw = session.run(
        ["raw_logits"],
        {
            "images": images.astype(np.float32, copy=False),
            "metadata": metadata.astype(np.float32, copy=False),
            "series_mask": series_mask.astype(np.float32, copy=False),
        },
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
