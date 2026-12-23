"""Isolated CPU reference adapter for rsna_resnet18 (no network, no unsafe pickle)."""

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

MODEL_ID = "rsna_resnet18"
REVISION = "a254152c1e7cf4aa1d7391cb9260d54a4185118c"
EXPECTED_SHA256 = "68bd5d3fd040fa6e4c464d99d2c7dcacaebd2a40388ec0902133d4e26be0f791"
PREPROCESSING_VERSION = "rsna_resnet18_v1"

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

IMAGE_SIZE = 224
NUM_SLICES = 16
MAX_SERIES = 6
P_MIN = 1.0
P_MAX = 99.0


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


def resize_2d_bilinear(img: np.ndarray, target_size: int = IMAGE_SIZE) -> np.ndarray:
    """Deterministic pure-NumPy 2D bilinear resize to (target_size, target_size)."""
    if img.ndim != 2:
        raise ContractError("expected_2d_slice")
    h, w = img.shape
    if h == target_size and w == target_size:
        return img.astype(np.float32, copy=False)
    if h <= 0 or w <= 0:
        raise ContractError("empty_slice_dimensions")

    y_coords = np.linspace(0, h - 1, target_size, dtype=np.float32)
    x_coords = np.linspace(0, w - 1, target_size, dtype=np.float32)
    y0 = np.floor(y_coords).astype(np.intp)
    x0 = np.floor(x_coords).astype(np.intp)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (y_coords - y0)[:, None]
    wx = (x_coords - x0)[None, :]

    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def normalize_percentile(
    img: np.ndarray, p_min: float = P_MIN, p_max: float = P_MAX
) -> np.ndarray:
    """Per-slice percentile clipping [p_min, p_max] mapped to [0.0, 1.0]."""
    arr = img.astype(np.float32, copy=False)
    low = float(np.percentile(arr, p_min))
    high = float(np.percentile(arr, p_max))
    if high > low + 1e-4:
        arr = np.clip(arr, low, high)
        arr = (arr - low) / (high - low)
    else:
        max_val = float(np.max(arr))
        arr = arr / (max_val + 1e-6) if max_val > 0 else np.zeros_like(arr)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def encode_series_metadata_from_header(ds: Any) -> np.ndarray:
    """Encodes 10-dim series metadata [fluid(3), fat(3), plane(4)] from DICOM headers."""
    vec = np.zeros(10, dtype=np.float32)
    info = classify(ds)

    fat_present = info["fat_suppression_hint"] == "present"
    if fat_present:
        vec[4] = 1.0
    else:
        vec[5] = 1.0  # unknown (absence of tag != confirmed non-FS)

    contrast = info["contrast_hint"]
    if contrast in ("T2", "STIR") or (contrast == "PD" and fat_present):
        vec[1] = 1.0  # fluid-sensitive
    elif contrast == "T1":
        vec[0] = 1.0  # non-fluid-sensitive
    else:
        vec[2] = 1.0  # unknown

    plane_val = info["plane"]
    if plane_val == "AX":
        vec[6] = 1.0
    elif plane_val == "COR":
        vec[7] = 1.0
    elif plane_val == "SAG":
        vec[8] = 1.0
    else:
        vec[9] = 1.0
    return vec


def compute_normal_projection(ds: Any) -> float:
    """Projects ImagePositionPatient onto IOP row x col normal vector."""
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


def _sample_indices(total: int, num_samples: int = NUM_SLICES) -> List[int]:
    if total <= 0:
        raise ContractError("empty_series")
    if total <= num_samples:
        idx = list(range(total))
        while len(idx) < num_samples:
            idx.append(total - 1)
        return idx
    return np.linspace(0, total - 1, num_samples, dtype=int).tolist()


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


def load_and_preprocess_study(study_dir: Path) -> Dict[str, Any]:
    """Loads, validates, and preprocesses a single MR study directory."""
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

    valid_series: List[Tuple[str, List[Any]]] = []
    localizers_skipped = 0
    for (_, series_uid), instances in series_map.items():
        if classify(instances[0])["variant"] == "localizer":
            localizers_skipped += 1
            continue
        valid_series.append((series_uid, instances))

    if localizers_skipped:
        warnings.append(f"localizer_series_skipped:{localizers_skipped}")

    if not valid_series:
        raise ContractError("no_non_localizer_series")
    if len(valid_series) > MAX_SERIES:
        raise ContractError("too_many_series_for_model_slots")

    valid_series.sort(
        key=lambda item: (
            number(item[1][0].get("SeriesNumber")) is None,
            number(item[1][0].get("SeriesNumber")) or 0.0,
            hashlib.sha256(item[0].encode("utf-8")).hexdigest(),
        )
    )

    volumes: List[np.ndarray] = []
    metas: List[np.ndarray] = []
    masks: List[float] = []

    for _, instances in valid_series:
        shapes = {(int(ds.Rows), int(ds.Columns)) for ds in instances if hasattr(ds, "Rows") and hasattr(ds, "Columns")}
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
                compute_normal_projection(ds),
                number(ds.get("InstanceNumber")) is None,
                number(ds.get("InstanceNumber")) or 0.0,
            ),
        )
        if len(ordered) < NUM_SLICES:
            warnings.append("series_slice_count_lt_16")

        indices = _sample_indices(len(ordered), NUM_SLICES)
        slices = []
        for idx in indices:
            raw = _extract_pixel_slice(ordered[idx])
            resized = resize_2d_bilinear(raw, IMAGE_SIZE)
            normed = normalize_percentile(resized, P_MIN, P_MAX)
            slices.append(normed[None, :, :])

        volumes.append(np.stack(slices, axis=0))
        metas.append(encode_series_metadata_from_header(ordered[0]))
        masks.append(1.0)

    missing_slots = MAX_SERIES - len(volumes)
    if missing_slots > 0:
        warnings.append(f"missing_series_slots:{missing_slots}")
        unk_meta = np.array([0, 0, 1, 0, 0, 1, 0, 0, 0, 1], dtype=np.float32)
        for _ in range(missing_slots):
            volumes.append(np.zeros((NUM_SLICES, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32))
            metas.append(unk_meta.copy())
            masks.append(0.0)

    return {
        "images": np.stack(volumes, axis=0)[None, ...].astype(np.float32),
        "metadata": np.stack(metas, axis=0)[None, ...].astype(np.float32),
        "series_mask": np.array(masks, dtype=np.float32)[None, ...],
        "warnings": warnings,
    }


def _build_resnet18_mil_model():
    """Builds the HierarchicalKneeMRIModel architecture.

    Adapted from SlockAhuja/rsna-knee-mri-model
    (https://github.com/SlockAhuja/rsna-knee-mri-model, MIT License,
    Copyright (c) 2026 Slock Ahuja).
    Modified in MRT-Lab AI: isolated CPU loading, strict SHA-256 verification,
    weights_only=True enforcement, and explicit DICOM contract checks.
    """
    import torch
    import torch.nn as nn
    import torchvision.models as models

    class SliceEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            base = models.resnet18(weights=None)
            old = base.conv1
            base.conv1 = nn.Conv2d(
                1, old.out_channels, kernel_size=old.kernel_size,
                stride=old.stride, padding=old.padding, bias=False,
            )
            self.backbone = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4, base.avgpool,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.flatten(self.backbone(x), 1)

    class MeanMaxPool(nn.Module):
        def __init__(self, in_features: int):
            super().__init__()
            self.proj = nn.Linear(in_features * 2, in_features)

        def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            if mask is not None:
                m = mask.unsqueeze(-1)
                mean_p = torch.sum(x * m, dim=1) / torch.sum(m, dim=1).clamp(min=1.0)
                max_p = torch.max(x.masked_fill(m == 0, -1e9), dim=1)[0]
                max_p = torch.where(torch.sum(m, dim=1) > 0, max_p, torch.zeros_like(max_p))
            else:
                mean_p = torch.mean(x, dim=1)
                max_p = torch.max(x, dim=1)[0]
            return self.proj(torch.cat([mean_p, max_p], dim=-1))

    class SeriesMetadataEmbedder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(10, 64), nn.LayerNorm(64), nn.GELU(),
                nn.Linear(64, 64), nn.Dropout(0.0),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class HierarchicalKneeMRIModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.slice_encoder = SliceEncoder()
            self.slice_aggregator = MeanMaxPool(512)
            self.metadata_embedder = SeriesMetadataEmbedder()
            self.series_fusion = nn.Sequential(
                nn.Linear(512 + 64, 512), nn.LayerNorm(512), nn.GELU(),
            )
            self.series_aggregator = MeanMaxPool(512)
            self.classifier = nn.Sequential(
                nn.LayerNorm(512), nn.Dropout(0.0),
                nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.0),
                nn.Linear(256, len(RSNA_CLASSES)),
            )

        def forward(
            self, images: torch.Tensor, metadata: torch.Tensor, series_mask: torch.Tensor
        ) -> torch.Tensor:
            b, s, n, c, h, w = images.shape
            sf = self.slice_encoder(images.view(b * s * n, c, h, w)).view(b * s, n, 512)
            ser = self.slice_aggregator(sf).view(b, s, 512)
            fused = torch.cat([ser, self.metadata_embedder(metadata)], dim=-1)
            ser = self.series_fusion(fused)
            study = self.series_aggregator(ser, mask=series_mask)
            return self.classifier(study)

    return HierarchicalKneeMRIModel()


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
        import torch
        import torchvision  # noqa: F401
    except ImportError:
        return _error_result(run_id, actual_sha, "error", ["missing_dependency:torch_or_torchvision"], t0)

    try:
        checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True)
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
        model = _build_resnet18_mil_model()
        model.load_state_dict(state_dict, strict=True)
        model.eval()
    except Exception:
        return _error_result(run_id, actual_sha, "error", ["unsafe_or_incompatible_checkpoint"], t0)

    try:
        prep = load_and_preprocess_study(Path(study_dir))
    except ContractError as exc:
        return _error_result(run_id, actual_sha, "error", [str(exc)], t0)

    warnings = list(prep["warnings"])
    with torch.no_grad():
        logits = model(
            torch.from_numpy(prep["images"]),
            torch.from_numpy(prep["metadata"]),
            torch.from_numpy(prep["series_mask"]),
        )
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
