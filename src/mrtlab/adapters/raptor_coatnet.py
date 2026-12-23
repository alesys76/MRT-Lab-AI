"""Isolated CPU reference adapter for raptor_coatnet (no network, no unsafe pickle)."""

from __future__ import annotations

import hashlib
import math
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..inspect import classify, number

MODEL_ID = "raptor_coatnet"
REVISION = "kaggle_v2_epoch12"
EXPECTED_SHA256 = "89606f05849838529e1b4658d28fb049623205d9853371548403bca460361ded"
PREPROCESSING_VERSION = "raptor_coatnet_v1"
ARCH_NAME = "coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k"

RSNA_CLASSES: Tuple[str, ...] = (
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
)

SLOTS: Tuple[Tuple[str, int, int], ...] = (
    ("Sagittal", 1, 18),
    ("Sagittal", 0, 14),
    ("Coronal", 1, 12),
    ("Coronal", 0, 8),
    ("Axial", -1, 12),
)
MAXS = 64
CROP_MM = 140.0
IMG_SIZE = 336
MODEL_RES = 384
K_EVAL = 42
P_MIN = 2.0
P_MAX = 98.0
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

_PLANE_MAP = {"SAG": "Sagittal", "COR": "Coronal", "AX": "Axial"}


class ContractError(ValueError):
    """Raised when input data or checkpoint violates the adapter contract."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint(
    checkpoint_path: Path, expected_sha256: str = EXPECTED_SHA256
) -> Tuple[bool, Optional[str], Optional[str]]:
    if not checkpoint_path.is_file():
        return False, None, "checkpoint_missing"
    actual = sha256_file(checkpoint_path)
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        return False, actual, "checkpoint_sha256_mismatch"
    return True, actual, None


def resize_2d_bilinear(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Deterministic pure-NumPy 2D bilinear resize to (target_h, target_w)."""
    if img.ndim != 2:
        raise ContractError("expected_2d_slice")
    h, w = img.shape
    if h == target_h and w == target_w:
        return img.astype(np.float32, copy=False)
    if h <= 0 or w <= 0:
        raise ContractError("empty_slice_dimensions")

    y_coords = np.linspace(0, h - 1, target_h, dtype=np.float32)
    x_coords = np.linspace(0, w - 1, target_w, dtype=np.float32)
    y0 = np.floor(y_coords).astype(np.intp)
    x0 = np.floor(x_coords).astype(np.intp)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (y_coords - y0)[:, None]
    wx = (x_coords - x0)[None, :]

    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _compute_normal_projection(ds: Any) -> float:
    iop = getattr(ds, "ImageOrientationPatient", None)
    ipp = getattr(ds, "ImagePositionPatient", None)
    if iop is None or ipp is None or len(iop) != 6 or len(ipp) != 3:
        raise ContractError("missing_iop_or_ipp")
    try:
        iop_f = [float(v) for v in iop]
        ipp_f = [float(v) for v in ipp]
    except (TypeError, ValueError) as exc:
        raise ContractError("invalid_iop_or_ipp") from exc
    if not all(math.isfinite(v) for v in iop_f + ipp_f):
        raise ContractError("non_finite_iop_or_ipp")

    row = np.array(iop_f[:3], dtype=np.float64)
    col = np.array(iop_f[3:], dtype=np.float64)
    normal = np.cross(row, col)
    norm_val = float(np.linalg.norm(normal))
    if norm_val < 1e-6:
        raise ContractError("degenerate_iop_normal")
    normal = normal / norm_val
    return float(np.dot(np.array(ipp_f, dtype=np.float64), normal))


def _extract_pixel_slice(ds: Any) -> np.ndarray:
    try:
        arr = ds.pixel_array.astype(np.float32)
    except Exception as exc:
        raise ContractError("unreadable_pixel_data") from exc
    if arr.ndim != 2 or arr.size == 0:
        raise ContractError("unsupported_pixel_ndim")
    slope = number(getattr(ds, "RescaleSlope", None))
    intercept = number(getattr(ds, "RescaleIntercept", None))
    if slope is not None:
        arr = arr * float(slope)
    if intercept is not None:
        arr = arr + float(intercept)
    if str(getattr(ds, "PhotometricInterpretation", "")).strip() == "MONOCHROME1":
        arr = float(np.max(arr)) - arr
    return arr


def _series_plane_and_fluid(ds: Any) -> Tuple[Optional[str], int]:
    info = classify(ds)
    plane = _PLANE_MAP.get(info["plane"])
    contrast = info["contrast_hint"]
    fat_present = info["fat_suppression_hint"] == "present"
    if contrast in ("T2", "STIR") or (contrast == "PD" and fat_present):
        fluid = 1
    elif contrast == "T1" or (contrast == "PD" and not fat_present):
        fluid = 0
    else:
        fluid = -1
    return plane, fluid


def _select_slot_indices(n: int, k: int) -> List[int]:
    if n <= 0:
        raise ContractError("empty_series")
    if n == 1:
        return [0] * k
    lo = int(n * 0.06)
    hi = max(int(n * 0.94) - 1, lo)
    return np.linspace(lo, hi, k).round().astype(int).tolist()


def _center_crop_mm(img: np.ndarray, pixel_spacing_mm: float) -> np.ndarray:
    h, w = img.shape
    cpx = min(int(round(CROP_MM / max(pixel_spacing_mm, 1e-3))), min(h, w))
    cpx = max(cpx, 1)
    y0 = (h - cpx) // 2
    x0 = (w - cpx) // 2
    return img[y0 : y0 + cpx, x0 : x0 + cpx]


def _eval_centers(mask: np.ndarray, depth: int = MAXS, k: int = K_EVAL) -> List[int]:
    valid = np.where(mask > 0)[0]
    if len(valid) < 3:
        valid = np.arange(min(3, depth))
    lo = int(valid.min())
    hi = int(valid.max())
    cs = [c for c in range(lo + 1, hi) if c - 1 >= lo and c + 1 <= hi]
    if not cs:
        cs = [int(np.clip(c, 1, depth - 2)) for c in valid]
    if len(cs) >= k:
        idxs = np.linspace(0, len(cs) - 1, k).round().astype(int)
        return [cs[i] for i in idxs]
    idxs = np.linspace(0, len(cs) - 1, k).round().astype(int)
    return [cs[i] for i in idxs]


def build_eval_windows(vol: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Builds [1, K_EVAL, 3, MODEL_RES, MODEL_RES] float32 windows from [64, 336, 336] uint8."""
    if vol.shape != (MAXS, IMG_SIZE, IMG_SIZE):
        raise ContractError("invalid_volume_shape")
    mask = (vol.reshape(MAXS, -1).sum(axis=1) > 0).astype(np.uint8)
    valid = np.where(mask > 0)[0]
    lo = int(valid.min()) if len(valid) else 0
    hi = int(valid.max()) if len(valid) else 0
    centers = _eval_centers(mask, MAXS, K_EVAL)

    windows = np.empty((K_EVAL, 3, MODEL_RES, MODEL_RES), dtype=np.float32)
    for w_idx, c in enumerate(centers):
        for ch_idx, s_idx in enumerate((c - 1, c, c + 1)):
            s_norm = vol[s_idx].astype(np.float32) / 255.0
            s_res = resize_2d_bilinear(s_norm, MODEL_RES, MODEL_RES)
            windows[w_idx, ch_idx] = s_res
        windows[w_idx] = (windows[w_idx] - IMAGENET_MEAN) / IMAGENET_STD

    meta = {
        "valid_lo": lo,
        "valid_hi": hi,
        "active_slice_count": int(mask.sum()),
        "centers": centers,
    }
    return windows[None, ...].astype(np.float32), meta


def load_and_preprocess_study(study_dir: Path) -> Dict[str, Any]:
    """Loads, validates, and preprocesses a single MR study directory for Raptor-CoAtNet."""
    try:
        import pydicom
    except ImportError as exc:
        raise ContractError("missing_dependency:pydicom") from exc

    root = Path(study_dir)
    if not root.is_dir():
        raise ContractError("study_directory_missing")

    series_map: Dict[Tuple[str, str], List[Any]] = defaultdict(list)
    seen_sops = set()
    duplicates = 0
    warnings: List[str] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            ds = pydicom.dcmread(path, force=False)
        except Exception as exc:
            raise ContractError("invalid_dicom_file") from exc

        if ds.get("Modality") != "MR":
            continue

        study_uid = ds.get("StudyInstanceUID")
        series_uid = ds.get("SeriesInstanceUID")
        sop_uid = ds.get("SOPInstanceUID")
        if not study_uid or not series_uid or not sop_uid:
            raise ContractError("missing_dicom_uids")

        if sop_uid in seen_sops:
            duplicates += 1
            continue
        seen_sops.add(sop_uid)

        num_frames = number(ds.get("NumberOfFrames", 1))
        if (
            ds.get("SharedFunctionalGroupsSequence") is not None
            or ds.get("PerFrameFunctionalGroupsSequence") is not None
            or num_frames is None
            or num_frames > 1
        ):
            raise ContractError("unsupported_multiframe_or_enhanced_dicom")

        series_map[(str(study_uid), str(series_uid))].append(ds)

    if duplicates:
        warnings.append(f"duplicate_sop_skipped:{duplicates}")

    study_uids = {k[0] for k in series_map}
    if len(study_uids) == 0:
        raise ContractError("no_mr_series_found")
    if len(study_uids) > 1:
        raise ContractError("multiple_studies_in_input")

    valid_series: List[Dict[str, Any]] = []
    localizers_skipped = 0
    for (_, series_uid), instances in series_map.items():
        if classify(instances[0])["variant"] == "localizer":
            localizers_skipped += 1
            continue
        plane, fluid = _series_plane_and_fluid(instances[0])
        valid_series.append(
            {
                "series_uid": series_uid,
                "series_number": number(instances[0].get("SeriesNumber")),
                "plane": plane,
                "fluid": fluid,
                "instances": instances,
            }
        )

    if localizers_skipped:
        warnings.append(f"localizer_series_skipped:{localizers_skipped}")
    if not valid_series:
        raise ContractError("no_non_localizer_series")

    valid_series.sort(
        key=lambda item: (
            item["series_number"] is None,
            item["series_number"] or 0.0,
            hashlib.sha256(item["series_uid"].encode("utf-8")).hexdigest(),
        )
    )

    used_uids = set()
    vol = np.zeros((MAXS, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    slot_ranges: List[Tuple[str, int, int, int, bool]] = []
    idx = 0

    for plane_req, fluid_req, k in SLOTS:
        picked = None
        for item in valid_series:
            if item["series_uid"] in used_uids:
                continue
            if item["plane"] == plane_req and (fluid_req == -1 or item["fluid"] == fluid_req):
                picked = item
                break
        if picked is None:
            for item in valid_series:
                if item["series_uid"] in used_uids:
                    continue
                if item["plane"] == plane_req:
                    picked = item
                    break

        if picked is None:
            warnings.append(f"missing_slot:{plane_req}_{fluid_req}")
            slot_ranges.append((f"{plane_req}_{fluid_req}", idx, idx + k, k, False))
            idx += k
            continue

        used_uids.add(picked["series_uid"])
        instances = picked["instances"]

        shapes = {
            (int(ds.Rows), int(ds.Columns))
            for ds in instances
            if hasattr(ds, "Rows") and hasattr(ds, "Columns")
        }
        if len(shapes) != 1:
            raise ContractError("inconsistent_or_missing_slice_dimensions")

        spacings = {
            tuple(round(float(v), 4) for v in ds.PixelSpacing)
            for ds in instances
            if hasattr(ds, "PixelSpacing") and ds.PixelSpacing is not None
        }
        if len(spacings) > 1:
            raise ContractError("inconsistent_pixel_spacing_in_series")

        ordered = sorted(
            instances,
            key=lambda ds: (
                _compute_normal_projection(ds),
                number(ds.get("InstanceNumber")) is None,
                number(ds.get("InstanceNumber")) or 0.0,
            ),
        )
        picks = _select_slot_indices(len(ordered), k)
        raw_slices = [_extract_pixel_slice(ordered[p]) for p in picks]

        all_px = np.concatenate([s.reshape(-1) for s in raw_slices])
        loq, hiq = np.percentile(all_px, [P_MIN, P_MAX])

        ps_raw = getattr(ordered[0], "PixelSpacing", None)
        if ps_raw is not None and len(ps_raw) >= 1 and number(ps_raw[0]) is not None:
            ps_mm = float(ps_raw[0])
        else:
            ps_mm = 0.5
            warnings.append("pixel_spacing_fallback:0.5")

        for offset, raw in enumerate(raw_slices):
            normed = np.clip((raw - float(loq)) / (float(hiq) - float(loq) + 1e-6), 0.0, 1.0)
            cropped = _center_crop_mm(normed, ps_mm)
            resized = resize_2d_bilinear(cropped, IMG_SIZE, IMG_SIZE)
            vol[idx + offset] = np.clip(resized * 255.0, 0.0, 255.0).round().astype(np.uint8)

        slot_ranges.append((f"{plane_req}_{fluid_req}", idx, idx + k, k, True))
        idx += k

    windows, win_meta = build_eval_windows(vol)
    for slot_name, s_lo, s_hi, _, present in slot_ranges:
        if not present and s_lo > win_meta["valid_lo"] and (s_hi - 1) < win_meta["valid_hi"]:
            warnings.append(f"missing_interior_slot_zero_sampled:{slot_name}")

    return {
        "volume": vol,
        "windows": windows,
        "warnings": warnings,
        "window_meta": win_meta,
    }


def _build_raptor_coatnet_model():
    """Builds the RaptorClassifier (CoAtNet + attention pooling) architecture.

    Adapted from dreaddevelopment's RSNA Knee MRI Kaggle notebooks
    (inference: knee-mri-twelve-findings-from-a-single-model;
    training: knee-mri-training-the-twelve-finding-model; Apache License 2.0).
    Modified in MRT-Lab AI: isolated CPU loading, strict SHA-256 verification,
    weights_only=True enforcement, and explicit DICOM contract checks.
    """
    import timm
    import torch
    import torch.nn as nn

    class RaptorClassifier(nn.Module):
        def __init__(self, arch: str = ARCH_NAME, n_classes: int = len(RSNA_CLASSES)):
            super().__init__()
            self.backbone = timm.create_model(
                arch,
                pretrained=False,
                num_classes=0,
                in_chans=3,
                global_pool="avg",
            )
            f_dim = self.backbone.num_features
            self.norm = nn.LayerNorm(f_dim)
            self.att = nn.Sequential(
                nn.Linear(f_dim, 256),
                nn.Tanh(),
                nn.Dropout(0.2),
                nn.Linear(256, n_classes),
            )
            self.clsW = nn.Parameter(torch.zeros(n_classes, f_dim))
            self.clsb = nn.Parameter(torch.zeros(n_classes))

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            b, k, c, h, w = x.shape
            feats = self.backbone(x.view(b * k, c, h, w))
            return feats.view(b, k, -1)

        def head(self, feats: torch.Tensor) -> torch.Tensor:
            h = self.norm(feats)
            a = torch.softmax(self.att(h), dim=1)
            pooled = torch.einsum("bkn,bkf->bnf", a, h)
            return (pooled * self.clsW).sum(dim=-1) + self.clsb

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.encode(x))

    return RaptorClassifier()


def load_verified_raptor_model(
    checkpoint_path: Path | str,
    expected_sha256: str = EXPECTED_SHA256,
) -> Tuple[Any, str]:
    """Loads Raptor-CoAtNet safely with weights_only=True and strict contract checks."""
    ckpt = Path(checkpoint_path)
    ok, actual_sha, reason = verify_checkpoint(ckpt, expected_sha256=expected_sha256)
    if not ok or actual_sha is None:
        raise ContractError(reason or "checkpoint_invalid")

    import torch

    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ContractError("unsafe_or_incompatible_checkpoint")
    if checkpoint.get("arch") != ARCH_NAME:
        raise ContractError("checkpoint_arch_mismatch")
    if int(checkpoint.get("res", -1)) != MODEL_RES:
        raise ContractError("checkpoint_res_mismatch")
    if tuple(checkpoint.get("lab", ())) != RSNA_CLASSES:
        raise ContractError("checkpoint_labels_mismatch")

    model = _build_raptor_coatnet_model()
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model, actual_sha


def _error_result(
    run_id: str,
    sha256: Optional[str],
    status: str,
    warnings: List[str],
    t0: float,
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "sha256": sha256,
        "preprocessing_version": PREPROCESSING_VERSION,
        "backend": "pytorch_cpu",
        "execution_status": status,
        "warnings": warnings,
        "scores": None,
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def run_cpu_inference(
    study_dir: Path | str,
    checkpoint_path: Path | str,
    expected_sha256: str = EXPECTED_SHA256,
) -> Dict[str, Any]:
    """Runs isolated CPU inference with strict checkpoint & DICOM contract checks."""
    t0 = time.perf_counter()
    run_id = str(uuid.uuid4())
    ckpt = Path(checkpoint_path)

    ok, actual_sha, reason = verify_checkpoint(ckpt, expected_sha256=expected_sha256)
    if not ok:
        status = "blocked" if reason == "checkpoint_missing" else "error"
        return _error_result(run_id, actual_sha, status, [reason or "checkpoint_invalid"], t0)

    try:
        import timm  # noqa: F401
        import torch
    except ImportError:
        return _error_result(run_id, actual_sha, "error", ["missing_dependency:torch_or_timm"], t0)

    try:
        model, actual_sha = load_verified_raptor_model(ckpt, expected_sha256=expected_sha256)
    except ContractError as exc:
        return _error_result(run_id, actual_sha, "error", [str(exc)], t0)
    except Exception:
        return _error_result(run_id, actual_sha, "error", ["unsafe_or_incompatible_checkpoint"], t0)

    try:
        prep = load_and_preprocess_study(Path(study_dir))
    except ContractError as exc:
        return _error_result(run_id, actual_sha, "error", [str(exc)], t0)

    warnings = list(prep["warnings"])
    with torch.no_grad():
        logits = model(torch.from_numpy(prep["windows"]))
        if not torch.isfinite(logits).all():
            return _error_result(run_id, actual_sha, "error", warnings + ["non_finite_logits"], t0)
        raw_np = logits.squeeze(0).cpu().numpy()
        sig_np = torch.sigmoid(logits).squeeze(0).cpu().numpy()

    return {
        "run_id": run_id,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "sha256": actual_sha,
        "preprocessing_version": PREPROCESSING_VERSION,
        "backend": "pytorch_cpu",
        "execution_status": "success",
        "warnings": warnings,
        "scores": {
            "raw_logits": {cls: float(raw_np[i]) for i, cls in enumerate(RSNA_CLASSES)},
            "sigmoid_scores": {cls: float(sig_np[i]) for i, cls in enumerate(RSNA_CLASSES)},
        },
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
