"""Technical model validation and Explainable AI (T06b) for MRT-Lab AI.

Exports input contact sheets, runs sensitivity tests (black images, noise,
sequence omission, altered slice order), GPU-accelerated occlusion sensitivity
(DirectML ONNX) for selectable RSNA classes, optional PyTorch Grad-CAM, and
geometrically aligned heatmap overlays on original slices.

Forschungssoftware: Heatmaps are model explanations only — never lesion masks,
segmentations, or clinical diagnoses. Never outputs PHI or private paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .adapters.raptor_coatnet import (
    CROP_MM,
    EXPECTED_SHA256 as RAPTOR_CKPT_SHA256,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE as RAPTOR_IMG_SIZE,
    K_EVAL as RAPTOR_K_EVAL,
    MAXS as RAPTOR_MAXS,
    MODEL_RES as RAPTOR_MODEL_RES,
    P_MAX as RAPTOR_P_MAX,
    P_MIN as RAPTOR_P_MIN,
    RSNA_CLASSES,
    SLOTS as RAPTOR_SLOTS,
    _center_crop_mm,
    _compute_normal_projection as raptor_normal_proj,
    _extract_pixel_slice as raptor_extract_slice,
    _select_slot_indices as raptor_select_indices,
    _series_plane_and_fluid as raptor_plane_fluid,
    build_eval_windows,
    load_and_preprocess_study as load_raptor_study,
    load_verified_raptor_model,
    resize_2d_bilinear as raptor_resize,
)
from .adapters.raptor_coatnet_onnx import (
    create_onnx_session as create_raptor_session,
    run_onnx_session as run_raptor_onnx,
)
from .adapters.rsna_resnet18 import (
    EXPECTED_SHA256 as RESNET_CKPT_SHA256,
    IMAGE_SIZE as RESNET_IMG_SIZE,
    MAX_SERIES as RESNET_MAX_SERIES,
    NUM_SLICES as RESNET_NUM_SLICES,
    P_MAX as RESNET_P_MAX,
    P_MIN as RESNET_P_MIN,
    _build_resnet18_mil_model,
    _extract_pixel_slice as resnet_extract_slice,
    _sample_indices as resnet_sample_indices,
    compute_normal_projection as resnet_normal_proj,
    load_and_preprocess_study as load_resnet_study,
    normalize_percentile as resnet_normalize_percentile,
    sha256_file,
    verify_checkpoint as verify_resnet_checkpoint,
)
from .adapters.rsna_resnet18_onnx import (
    create_onnx_session as create_resnet_session,
    run_onnx_session as run_resnet_onnx,
)
from .benchmark import (
    DEFAULT_RAPTOR_ONNX,
    DEFAULT_RESNET_ONNX,
    _stage_filtered_mr_study,
)
from .inspect import classify, number

DEFAULT_RESNET_CKPT = Path("models/best_model.pth")
DEFAULT_RAPTOR_CKPT = Path("models/raptor_ft_coatnet_v4_full.pt")

HEATMAP_DISCLAIMER = (
    "MODELL-ERKLAERUNG (keine Laesionsmaske, keine Diagnose, keine Entwarnung)"
)


def _read_mr_series_from_staged(staged_dir: Path) -> List[Tuple[str, List[Any]]]:
    import pydicom

    series_map: Dict[Tuple[str, str], List[Any]] = defaultdict(list)
    seen_sops = set()
    for path in sorted(staged_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        ds = pydicom.dcmread(path, force=False)
        if ds.get("Modality") != "MR":
            continue
        study_uid = str(ds.get("StudyInstanceUID"))
        series_uid = str(ds.get("SeriesInstanceUID"))
        sop_uid = str(ds.get("SOPInstanceUID"))
        if sop_uid in seen_sops:
            continue
        seen_sops.add(sop_uid)
        if classify(ds)["variant"] == "localizer":
            continue
        series_map[(study_uid, series_uid)].append(ds)

    valid = [(suid, insts) for (_, suid), insts in series_map.items()]
    valid.sort(
        key=lambda item: (
            number(item[1][0].get("SeriesNumber")) is None,
            number(item[1][0].get("SeriesNumber")) or 0.0,
            hashlib.sha256(item[0].encode("utf-8")).hexdigest(),
        )
    )
    return valid


def extract_study_provenance(staged_dir: Path) -> Dict[str, Any]:
    """Extracts original-slice provenance and crop geometry for both models."""
    valid_series = _read_mr_series_from_staged(staged_dir)

    # --- ResNet18 provenance ---
    resnet_slots: List[Dict[str, Any]] = []
    for s_idx, (_, instances) in enumerate(valid_series[:RESNET_MAX_SERIES]):
        ordered = sorted(
            instances,
            key=lambda ds: (
                resnet_normal_proj(ds),
                number(ds.get("InstanceNumber")) is None,
                number(ds.get("InstanceNumber")) or 0.0,
            ),
        )
        picks = resnet_sample_indices(len(ordered), RESNET_NUM_SLICES)
        plane, fluid = raptor_plane_fluid(ordered[0])
        iop_plane = plane or ("Oblique" if classify(ordered[0])["plane"] == "oblique" else "Unbekannt")
        suid = str(ordered[0].get("SeriesInstanceUID", ""))
        series_key = hashlib.sha256(suid.encode("utf-8")).hexdigest()[:8]
        slices_info = []
        for pos, p in enumerate(picks):
            ds_pick = ordered[p]
            raw = resnet_extract_slice(ds_pick)
            normed = resnet_normalize_percentile(raw, RESNET_P_MIN, RESNET_P_MAX)
            sop_hash = hashlib.sha256(str(ds_pick.get("SOPInstanceUID", "")).encode("utf-8")).hexdigest()[:12]
            slices_info.append(
                {
                    "slot_idx": s_idx,
                    "slice_idx": pos,
                    "orig_pick": p,
                    "plane": iop_plane,
                    "series_key": series_key,
                    "sop_hash": sop_hash,
                    "orig_shape": raw.shape,
                    "orig_norm": normed,
                }
            )
        resnet_slots.append(
            {
                "slot_idx": s_idx,
                "present": True,
                "label": f"S{s_idx}:{plane or 'UNK'}(f={fluid})",
                "slices": slices_info,
            }
        )
    for s_idx in range(len(resnet_slots), RESNET_MAX_SERIES):
        resnet_slots.append(
            {
                "slot_idx": s_idx,
                "present": False,
                "label": f"S{s_idx}:leer",
                "slices": [],
            }
        )

    # --- Raptor CoAtNet provenance ---
    raptor_candidates = []
    for suid, instances in valid_series:
        plane, fluid = raptor_plane_fluid(instances[0])
        raptor_candidates.append(
            {
                "series_uid": suid,
                "series_number": number(instances[0].get("SeriesNumber")),
                "plane": plane,
                "fluid": fluid,
                "instances": instances,
            }
        )
    raptor_candidates.sort(
        key=lambda item: (
            item["series_number"] is None,
            item["series_number"] or 0.0,
            hashlib.sha256(item["series_uid"].encode("utf-8")).hexdigest(),
        )
    )

    used_uids = set()
    vol_provenance: List[Optional[Dict[str, Any]]] = [None] * RAPTOR_MAXS
    slot_ranges: List[Dict[str, Any]] = []
    idx = 0
    for plane_req, fluid_req, k in RAPTOR_SLOTS:
        picked = None
        for item in raptor_candidates:
            if item["series_uid"] in used_uids:
                continue
            if item["plane"] == plane_req and (fluid_req == -1 or item["fluid"] == fluid_req):
                picked = item
                break
        if picked is None:
            for item in raptor_candidates:
                if item["series_uid"] in used_uids:
                    continue
                if item["plane"] == plane_req:
                    picked = item
                    break

        slot_name = f"{plane_req}_{fluid_req}"
        if picked is None:
            slot_ranges.append(
                {
                    "slot_name": slot_name,
                    "start": idx,
                    "end": idx + k,
                    "present": False,
                }
            )
            idx += k
            continue

        used_uids.add(picked["series_uid"])
        ordered = sorted(
            picked["instances"],
            key=lambda ds: (
                raptor_normal_proj(ds),
                number(ds.get("InstanceNumber")) is None,
                number(ds.get("InstanceNumber")) or 0.0,
            ),
        )
        picks = raptor_select_indices(len(ordered), k)
        raw_slices = [raptor_extract_slice(ordered[p]) for p in picks]
        all_px = np.concatenate([s.reshape(-1) for s in raw_slices])
        loq, hiq = np.percentile(all_px, [RAPTOR_P_MIN, RAPTOR_P_MAX])

        ps_raw = getattr(ordered[0], "PixelSpacing", None)
        ps_mm = float(ps_raw[0]) if ps_raw is not None and len(ps_raw) >= 1 and number(ps_raw[0]) is not None else 0.5
        rap_plane = picked["plane"] or ("Oblique" if classify(ordered[0])["plane"] == "oblique" else "Unbekannt")
        rap_series_key = hashlib.sha256(str(picked["series_uid"]).encode("utf-8")).hexdigest()[:8]

        for offset, (p, raw) in enumerate(zip(picks, raw_slices)):
            h, w = raw.shape
            cpx = min(int(round(CROP_MM / max(ps_mm, 1e-3))), min(h, w))
            cpx = max(cpx, 1)
            y0 = (h - cpx) // 2
            x0 = (w - cpx) // 2
            normed = np.clip((raw - float(loq)) / (float(hiq) - float(loq) + 1e-6), 0.0, 1.0)
            sop_hash = hashlib.sha256(str(ordered[p].get("SOPInstanceUID", "")).encode("utf-8")).hexdigest()[:12]
            vol_provenance[idx + offset] = {
                "vol_idx": idx + offset,
                "slot_name": slot_name,
                "plane": rap_plane,
                "series_key": rap_series_key,
                "sop_hash": sop_hash,
                "orig_pick": p,
                "orig_shape": (h, w),
                "orig_norm": normed.astype(np.float32),
                "crop_box": (y0, x0, cpx),
                "pixel_spacing_mm": ps_mm,
            }
        slot_ranges.append(
            {
                "slot_name": slot_name,
                "start": idx,
                "end": idx + k,
                "present": True,
            }
        )
        idx += k

    return {
        "resnet_slots": resnet_slots,
        "raptor_vol_provenance": vol_provenance,
        "raptor_slot_ranges": slot_ranges,
    }


def _to_u8_gray(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-8:
        return np.zeros(a.shape, dtype=np.uint8)
    return np.clip((a - lo) / (hi - lo) * 255.0, 0.0, 255.0).round().astype(np.uint8)


def _apply_hot_colormap(norm_2d: np.ndarray) -> np.ndarray:
    """Maps [0, 1] float array to RGB uint8 using a clean hot/inferno-like ramp."""
    v = np.clip(norm_2d, 0.0, 1.0)
    r = np.clip(v * 2.5, 0.0, 1.0)
    g = np.clip((v - 0.35) * 2.2, 0.0, 1.0)
    b = np.clip((v - 0.72) * 3.5, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)


def map_heatmap_to_original_resnet(heatmap_2d: np.ndarray, orig_shape: Tuple[int, int]) -> np.ndarray:
    """Geometrically maps a 224x224 ResNet18 heatmap back to (H_orig, W_orig)."""
    h_orig, w_orig = int(orig_shape[0]), int(orig_shape[1])
    return raptor_resize(heatmap_2d.astype(np.float32), h_orig, w_orig)


def map_heatmap_to_original_raptor(
    heatmap_2d: np.ndarray,
    orig_shape: Tuple[int, int],
    crop_box: Tuple[int, int, int],
) -> np.ndarray:
    """Geometrically maps a 384x384 Raptor heatmap into the original (H_orig, W_orig) canvas."""
    h_orig, w_orig = int(orig_shape[0]), int(orig_shape[1])
    y0, x0, cpx = crop_box
    canvas = np.zeros((h_orig, w_orig), dtype=np.float32)
    cropped_hm = raptor_resize(heatmap_2d.astype(np.float32), cpx, cpx)
    canvas[y0 : y0 + cpx, x0 : x0 + cpx] = cropped_hm
    return canvas


def _save_raw_heatmap_png(heatmap_orig: np.ndarray, out_path: Path) -> Path:
    """Saves pure (H_orig, W_orig) hot-colormap heatmap without banner for exact GUI overlay."""
    hm = np.maximum(heatmap_orig.astype(np.float32), 0.0)
    hm_max = float(hm.max())
    hm_norm = (hm / hm_max) if hm_max > 1e-8 else np.zeros_like(hm)
    hm_rgb = _apply_hot_colormap(hm_norm)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(hm_rgb, mode="RGB").save(out_path)
    return out_path


def _render_overlay_png(
    orig_norm: np.ndarray,
    heatmap_orig: np.ndarray,
    title: str,
    out_path: Path,
    crop_box: Optional[Tuple[int, int, int]] = None,
    alpha: float = 0.48,
) -> Path:
    bg_u8 = _to_u8_gray(orig_norm)
    bg_rgb = np.stack([bg_u8, bg_u8, bg_u8], axis=-1).astype(np.float32)

    hm = np.maximum(heatmap_orig.astype(np.float32), 0.0)
    hm_max = float(hm.max())
    if hm_max > 1e-8:
        hm = hm / hm_max
    else:
        hm = np.zeros_like(hm)

    hm_rgb = _apply_hot_colormap(hm).astype(np.float32)
    mask = (hm > 0.05)[..., None].astype(np.float32) * alpha
    blended = np.clip(bg_rgb * (1.0 - mask) + hm_rgb * mask, 0.0, 255.0).round().astype(np.uint8)

    h, w = blended.shape[:2]
    scale = max(1, 384 // max(h, w, 1))
    img = Image.fromarray(blended, mode="RGB")
    if scale > 1:
        img = img.resize((w * scale, h * scale), Image.Resampling.BILINEAR)

    banner_h = 34
    canvas = Image.new("RGB", (max(img.width, 540), img.height + banner_h), (18, 18, 22))
    canvas.paste(img, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), title, fill=(240, 240, 245))
    draw.text((8, 18), HEATMAP_DISCLAIMER, fill=(255, 195, 90))

    if crop_box is not None:
        y0, x0, cpx = crop_box
        draw.rectangle(
            [
                x0 * scale,
                banner_h + y0 * scale,
                (x0 + cpx) * scale - 1,
                banner_h + (y0 + cpx) * scale - 1,
            ],
            outline=(80, 220, 255),
            width=1,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def export_contact_sheets(
    resnet_images: np.ndarray,
    raptor_windows: np.ndarray,
    raptor_vol: np.ndarray,
    raptor_centers: Sequence[int],
    provenance: Dict[str, Any],
    out_dir: Path,
) -> Dict[str, str]:
    """Exports local PNG contact sheets of the exact input slices fed to both models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1. ResNet18 contact sheet: [6 slots x 16 slices]
    cell = 96
    pad = 4
    cols = RESNET_NUM_SLICES
    rows = RESNET_MAX_SERIES
    banner_h = 36
    w_px = cols * (cell + pad) + pad
    h_px = banner_h + rows * (cell + pad + 14) + pad
    sheet_r18 = Image.new("RGB", (w_px, h_px), (16, 16, 20))
    draw = ImageDraw.Draw(sheet_r18)
    draw.text((8, 4), "rsna_resnet18 — Tatsaechlich verwendete Eingabeschichten (6 Slots x 16 Slices, 224x224)", fill=(240, 240, 245))
    draw.text((8, 18), HEATMAP_DISCLAIMER, fill=(255, 195, 90))

    for s in range(rows):
        slot_info = provenance["resnet_slots"][s]
        y0 = banner_h + pad + s * (cell + pad + 14)
        draw.text((pad, y0), slot_info["label"], fill=(160, 220, 255) if slot_info["present"] else (120, 120, 130))
        for i in range(cols):
            x0 = pad + i * (cell + pad)
            tile = _to_u8_gray(resnet_images[0, s, i, 0])
            im = Image.fromarray(tile, mode="L").convert("RGB").resize((cell, cell), Image.Resampling.BILINEAR)
            sheet_r18.paste(im, (x0, y0 + 13))
            draw.text((x0 + 2, y0 + 14), f"z{i:02d}", fill=(255, 230, 120))

    p_r18 = out_dir / "contact_sheet_rsna_resnet18.png"
    sheet_r18.save(p_r18)
    paths["rsna_resnet18"] = str(p_r18)

    # 2. Raptor CoAtNet windows contact sheet: [42 windows in 6x7 grid]
    w_cols = 7
    w_rows = (RAPTOR_K_EVAL + w_cols - 1) // w_cols
    w_cell = 112
    w_w = w_cols * (w_cell + pad) + pad
    w_h = banner_h + w_rows * (w_cell + pad + 14) + pad
    sheet_rap = Image.new("RGB", (w_w, w_h), (16, 16, 20))
    draw_rap = ImageDraw.Draw(sheet_rap)
    draw_rap.text((8, 4), "raptor_coatnet — Tatsaechlich verwendete 42 Fenster (Center-Slice c aus (c-1,c,c+1), 384x384)", fill=(240, 240, 245))
    draw_rap.text((8, 18), HEATMAP_DISCLAIMER, fill=(255, 195, 90))

    vol_prov = provenance["raptor_vol_provenance"]
    for w_idx in range(RAPTOR_K_EVAL):
        r = w_idx // w_cols
        c_col = w_idx % w_cols
        x0 = pad + c_col * (w_cell + pad)
        y0 = banner_h + pad + r * (w_cell + pad + 14)
        c_idx = int(raptor_centers[w_idx])
        slot_lbl = vol_prov[c_idx]["slot_name"] if vol_prov[c_idx] else "leer"
        # De-normalize center channel (index 1)
        ch1 = raptor_windows[0, w_idx, 1] * float(IMAGENET_STD[1, 0, 0]) + float(IMAGENET_MEAN[1, 0, 0])
        tile = np.clip(ch1 * 255.0, 0.0, 255.0).round().astype(np.uint8)
        im = Image.fromarray(tile, mode="L").convert("RGB").resize((w_cell, w_cell), Image.Resampling.BILINEAR)
        draw_rap.text((x0, y0), f"w{w_idx:02d} c={c_idx:02d} {slot_lbl}", fill=(160, 220, 255) if vol_prov[c_idx] else (130, 130, 140))
        sheet_rap.paste(im, (x0, y0 + 13))

    p_rap_win = out_dir / "contact_sheet_raptor_coatnet_windows.png"
    sheet_rap.save(p_rap_win)
    paths["raptor_coatnet_windows"] = str(p_rap_win)

    # 3. Raptor CoAtNet 64-slice volume overview [4 slots]
    v_cols = max((sr["end"] - sr["start"]) for sr in provenance["raptor_slot_ranges"])
    v_rows = len(RAPTOR_SLOTS)
    v_cell = 84
    v_w = v_cols * (v_cell + pad) + pad
    v_h = banner_h + v_rows * (v_cell + pad + 14) + pad
    sheet_vol = Image.new("RGB", (v_w, v_h), (16, 16, 20))
    draw_vol = ImageDraw.Draw(sheet_vol)
    draw_vol.text((8, 4), "raptor_coatnet — 64-Slice Volumen (4 Slots x 16 Slices, 140mm Center-Crop 336x336)", fill=(240, 240, 245))
    draw_vol.text((8, 18), HEATMAP_DISCLAIMER, fill=(255, 195, 90))

    for s_idx, sr in enumerate(provenance["raptor_slot_ranges"]):
        y0 = banner_h + pad + s_idx * (v_cell + pad + 14)
        draw_vol.text((pad, y0), f"{sr['slot_name']} ({'aktiv' if sr['present'] else 'leer'})", fill=(160, 220, 255) if sr["present"] else (120, 120, 130))
        for offset in range(sr["end"] - sr["start"]):
            x0 = pad + offset * (v_cell + pad)
            v_slice = raptor_vol[sr["start"] + offset]
            im = Image.fromarray(v_slice, mode="L").convert("RGB").resize((v_cell, v_cell), Image.Resampling.BILINEAR)
            sheet_vol.paste(im, (x0, y0 + 13))

    p_rap_vol = out_dir / "contact_sheet_raptor_coatnet_volume.png"
    sheet_vol.save(p_rap_vol)
    paths["raptor_coatnet_volume"] = str(p_rap_vol)

    return paths


def _diff_metrics(base_logits: np.ndarray, test_logits: np.ndarray) -> Dict[str, Any]:
    base_sig = 1.0 / (1.0 + np.exp(-base_logits))
    test_sig = 1.0 / (1.0 + np.exp(-test_logits))
    d_log = np.abs(test_logits - base_logits)
    d_sig = np.abs(test_sig - base_sig)
    top_idx = int(np.argmax(d_log))
    return {
        "max_abs_logit_diff": round(float(d_log.max()), 6),
        "mean_abs_logit_diff": round(float(d_log.mean()), 6),
        "max_abs_sigmoid_diff": round(float(d_sig.max()), 6),
        "top_delta_class": RSNA_CLASSES[top_idx],
        "top_delta_logit": round(float(test_logits[top_idx] - base_logits[top_idx]), 6),
    }


def _run_resnet_logits(sess: Any, images: np.ndarray, metadata: np.ndarray, series_mask: np.ndarray) -> np.ndarray:
    res = run_resnet_onnx(sess, images, metadata, series_mask, backend_name="onnx_xai")
    return np.array([res["scores"]["raw_logits"][c] for c in RSNA_CLASSES], dtype=np.float32)


def _run_raptor_logits(sess: Any, windows: np.ndarray) -> np.ndarray:
    res = run_raptor_onnx(sess, windows, backend_name="onnx_xai")
    return np.array([res["scores"]["raw_logits"][c] for c in RSNA_CLASSES], dtype=np.float32)


def run_sensitivity_tests(
    resnet_sess: Any,
    raptor_sess: Any,
    resnet_prep: Dict[str, Any],
    raptor_vol: np.ndarray,
    raptor_windows: np.ndarray,
    provenance: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """Runs black-image, noise, sequence-omission, and slice-order sensitivity tests."""
    rng = np.random.default_rng(seed)

    r18_img = resnet_prep["images"]
    r18_meta = resnet_prep["metadata"]
    r18_mask = resnet_prep["series_mask"]

    r18_base = _run_resnet_logits(resnet_sess, r18_img, r18_meta, r18_mask)
    rap_base = _run_raptor_logits(raptor_sess, raptor_windows)

    results: Dict[str, Dict[str, Any]] = {"rsna_resnet18": {}, "raptor_coatnet": {}}

    # 1. Black images
    t0 = time.perf_counter()
    r18_black = _run_resnet_logits(resnet_sess, np.zeros_like(r18_img), r18_meta, r18_mask)
    results["rsna_resnet18"]["black_images"] = {
        **_diff_metrics(r18_base, r18_black),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }

    t0 = time.perf_counter()
    rap_black_win, _ = build_eval_windows(np.zeros_like(raptor_vol))
    rap_black = _run_raptor_logits(raptor_sess, rap_black_win)
    results["raptor_coatnet"]["black_images"] = {
        **_diff_metrics(rap_base, rap_black),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }

    # 2. Gaussian noise (on active slots)
    t0 = time.perf_counter()
    r18_noise_img = np.zeros_like(r18_img)
    for s in range(RESNET_MAX_SERIES):
        if r18_mask[0, s] > 0:
            r18_noise_img[0, s] = np.clip(rng.normal(0.5, 0.25, size=r18_img[0, s].shape), 0.0, 1.0).astype(np.float32)
    r18_noise = _run_resnet_logits(resnet_sess, r18_noise_img, r18_meta, r18_mask)
    results["rsna_resnet18"]["gaussian_noise"] = {
        **_diff_metrics(r18_base, r18_noise),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }

    t0 = time.perf_counter()
    rap_noise_vol = np.zeros_like(raptor_vol)
    for sr in provenance["raptor_slot_ranges"]:
        if sr["present"]:
            s_lo, s_hi = sr["start"], sr["end"]
            rap_noise_vol[s_lo:s_hi] = np.clip(
                rng.normal(128.0, 64.0, size=(s_hi - s_lo, RAPTOR_IMG_SIZE, RAPTOR_IMG_SIZE)), 0.0, 255.0
            ).round().astype(np.uint8)
    rap_noise_win, _ = build_eval_windows(rap_noise_vol)
    rap_noise = _run_raptor_logits(raptor_sess, rap_noise_win)
    results["raptor_coatnet"]["gaussian_noise"] = {
        **_diff_metrics(rap_base, rap_noise),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }

    # 3. Sequence omission (each active slot omitted individually)
    r18_omissions = {}
    for s in range(RESNET_MAX_SERIES):
        if r18_mask[0, s] > 0:
            t0 = time.perf_counter()
            img_om = r18_img.copy()
            mask_om = r18_mask.copy()
            img_om[0, s] = 0.0
            mask_om[0, s] = 0.0
            om_logits = _run_resnet_logits(resnet_sess, img_om, r18_meta, mask_om)
            lbl = provenance["resnet_slots"][s]["label"]
            r18_omissions[lbl] = {
                **_diff_metrics(r18_base, om_logits),
                "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
    results["rsna_resnet18"]["sequence_omission"] = r18_omissions

    rap_omissions = {}
    for sr in provenance["raptor_slot_ranges"]:
        if sr["present"]:
            t0 = time.perf_counter()
            vol_om = raptor_vol.copy()
            vol_om[sr["start"] : sr["end"]] = 0
            win_om, _ = build_eval_windows(vol_om)
            om_logits = _run_raptor_logits(raptor_sess, win_om)
            rap_omissions[sr["slot_name"]] = {
                **_diff_metrics(rap_base, om_logits),
                "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
    results["raptor_coatnet"]["sequence_omission"] = rap_omissions

    # 4. Altered slice order (reversed slices per active slot)
    t0 = time.perf_counter()
    r18_rev_img = r18_img.copy()
    for s in range(RESNET_MAX_SERIES):
        if r18_mask[0, s] > 0:
            r18_rev_img[0, s] = r18_rev_img[0, s, ::-1]
    r18_rev = _run_resnet_logits(resnet_sess, r18_rev_img, r18_meta, r18_mask)
    results["rsna_resnet18"]["slice_order_reversed"] = {
        **_diff_metrics(r18_base, r18_rev),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }

    t0 = time.perf_counter()
    rap_rev_vol = raptor_vol.copy()
    for sr in provenance["raptor_slot_ranges"]:
        if sr["present"]:
            rap_rev_vol[sr["start"] : sr["end"]] = rap_rev_vol[sr["start"] : sr["end"]][::-1]
    rap_rev_win, _ = build_eval_windows(rap_rev_vol)
    rap_rev = _run_raptor_logits(raptor_sess, rap_rev_win)
    results["raptor_coatnet"]["slice_order_reversed"] = {
        **_diff_metrics(rap_base, rap_rev),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }

    return results


def _safe_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_").lower()


def _resolve_target_classes(classes: Optional[Sequence[str]]) -> List[str]:
    if not classes:
        return ["ACL", "Medial Meniscus", "Lateral Meniscus"]
    if len(classes) == 1 and classes[0].lower() == "all":
        return list(RSNA_CLASSES)
    by_lower = {c.lower(): c for c in RSNA_CLASSES}
    resolved = []
    for c in classes:
        matched = by_lower.get(c.strip().lower())
        if matched is None:
            raise ValueError(f"unknown_rsna_class:{c}")
        if matched not in resolved:
            resolved.append(matched)
    return resolved


def run_occlusion_sensitivity(
    resnet_sess: Any,
    raptor_sess: Any,
    resnet_prep: Dict[str, Any],
    raptor_windows: np.ndarray,
    raptor_centers: Sequence[int],
    provenance: Dict[str, Any],
    out_dir: Path,
    target_classes: Sequence[str],
    top_k_slices: int = 2,
    resnet_patch: int = 32,
    raptor_patch: int = 64,
) -> Dict[str, Any]:
    """Runs GPU-accelerated ONNX occlusion sensitivity and exports geometric overlays."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cls_indices = [RSNA_CLASSES.index(c) for c in target_classes]

    r18_img = resnet_prep["images"]
    r18_meta = resnet_prep["metadata"]
    r18_mask = resnet_prep["series_mask"]

    # --- 1. ResNet18 ---
    t_r18 = time.perf_counter()
    r18_base = _run_resnet_logits(resnet_sess, r18_img, r18_meta, r18_mask)
    active_r18_slices: List[Tuple[int, int, float]] = []
    for s in range(RESNET_MAX_SERIES):
        if r18_mask[0, s] <= 0:
            continue
        for z in range(RESNET_NUM_SLICES):
            occ = r18_img.copy()
            occ[0, s, z] = 0.0
            logits = _run_resnet_logits(resnet_sess, occ, r18_meta, r18_mask)
            imp = float(np.max(np.abs(r18_base[cls_indices] - logits[cls_indices])))
            active_r18_slices.append((s, z, imp))

    active_r18_slices.sort(key=lambda x: x[2], reverse=True)
    selected_r18 = active_r18_slices[: max(1, min(top_k_slices, len(active_r18_slices)))]

    r18_overlays: List[Dict[str, Any]] = []
    for s, z, slice_imp in selected_r18:
        slot_info = provenance["resnet_slots"][s]
        slice_prov = slot_info["slices"][z]
        orig_norm = slice_prov["orig_norm"]
        orig_shape = slice_prov["orig_shape"]

        heatmaps = {c: np.zeros((RESNET_IMG_SIZE, RESNET_IMG_SIZE), dtype=np.float32) for c in target_classes}
        counts = np.zeros((RESNET_IMG_SIZE, RESNET_IMG_SIZE), dtype=np.float32)
        for y in range(0, RESNET_IMG_SIZE, resnet_patch):
            y1 = min(y + resnet_patch, RESNET_IMG_SIZE)
            for x in range(0, RESNET_IMG_SIZE, resnet_patch):
                x1 = min(x + resnet_patch, RESNET_IMG_SIZE)
                occ = r18_img.copy()
                occ[0, s, z, 0, y:y1, x:x1] = 0.0
                logits = _run_resnet_logits(resnet_sess, occ, r18_meta, r18_mask)
                counts[y:y1, x:x1] += 1.0
                for c, c_idx in zip(target_classes, cls_indices):
                    drop = max(0.0, float(r18_base[c_idx] - logits[c_idx]))
                    heatmaps[c][y:y1, x:x1] += drop

        counts = np.maximum(counts, 1.0)
        for c in target_classes:
            hm_224 = heatmaps[c] / counts
            hm_orig = map_heatmap_to_original_resnet(hm_224, orig_shape)
            png_path = out_dir / f"occlusion_rsna_resnet18_{_safe_slug(c)}_s{s}_z{z:02d}.png"
            raw_hm_path = out_dir / f"occlusion_raw_rsna_resnet18_{_safe_slug(c)}_s{s}_z{z:02d}.png"
            _save_raw_heatmap_png(hm_orig, raw_hm_path)
            _render_overlay_png(
                orig_norm,
                hm_orig,
                f"rsna_resnet18 | {c} | {slot_info['label']} z={z:02d} (orig#{slice_prov['orig_pick']})",
                png_path,
            )
            r18_overlays.append(
                {
                    "class": c,
                    "slot_idx": s,
                    "slice_idx": z,
                    "plane": slice_prov["plane"],
                    "series_key": slice_prov["series_key"],
                    "sop_hash": slice_prov["sop_hash"],
                    "orig_pick": slice_prov["orig_pick"],
                    "orig_shape": list(orig_shape),
                    "slice_ablation_importance": round(slice_imp, 6),
                    "max_occlusion_drop": round(float(hm_224.max()), 6),
                    "path": str(png_path),
                    "raw_heatmap_path": str(raw_hm_path),
                }
            )
    r18_ms = round((time.perf_counter() - t_r18) * 1000.0, 3)

    # --- 2. Raptor CoAtNet ---
    t_rap = time.perf_counter()
    rap_base = _run_raptor_logits(raptor_sess, raptor_windows)
    vol_prov = provenance["raptor_vol_provenance"]
    active_rap_windows: List[Tuple[int, int, float]] = []
    for w_idx in range(RAPTOR_K_EVAL):
        c_idx = int(raptor_centers[w_idx])
        if vol_prov[c_idx] is None:
            continue
        occ = raptor_windows.copy()
        occ[0, w_idx] = 0.0
        logits = _run_raptor_logits(raptor_sess, occ)
        imp = float(np.max(np.abs(rap_base[cls_indices] - logits[cls_indices])))
        active_rap_windows.append((w_idx, c_idx, imp))

    active_rap_windows.sort(key=lambda x: x[2], reverse=True)
    selected_rap = active_rap_windows[: max(1, min(top_k_slices, len(active_rap_windows)))]

    rap_overlays: List[Dict[str, Any]] = []
    for w_idx, c_idx, win_imp in selected_rap:
        s_prov = vol_prov[c_idx]
        orig_norm = s_prov["orig_norm"]
        orig_shape = s_prov["orig_shape"]
        crop_box = s_prov["crop_box"]

        heatmaps = {c: np.zeros((RAPTOR_MODEL_RES, RAPTOR_MODEL_RES), dtype=np.float32) for c in target_classes}
        counts = np.zeros((RAPTOR_MODEL_RES, RAPTOR_MODEL_RES), dtype=np.float32)
        for y in range(0, RAPTOR_MODEL_RES, raptor_patch):
            y1 = min(y + raptor_patch, RAPTOR_MODEL_RES)
            for x in range(0, RAPTOR_MODEL_RES, raptor_patch):
                x1 = min(x + raptor_patch, RAPTOR_MODEL_RES)
                occ = raptor_windows.copy()
                occ[0, w_idx, :, y:y1, x:x1] = 0.0
                logits = _run_raptor_logits(raptor_sess, occ)
                counts[y:y1, x:x1] += 1.0
                for c, ci in zip(target_classes, cls_indices):
                    drop = max(0.0, float(rap_base[ci] - logits[ci]))
                    heatmaps[c][y:y1, x:x1] += drop

        counts = np.maximum(counts, 1.0)
        for c in target_classes:
            hm_384 = heatmaps[c] / counts
            hm_orig = map_heatmap_to_original_raptor(hm_384, orig_shape, crop_box)
            png_path = out_dir / f"occlusion_raptor_coatnet_{_safe_slug(c)}_w{w_idx:02d}_c{c_idx:02d}.png"
            raw_hm_path = out_dir / f"occlusion_raw_raptor_coatnet_{_safe_slug(c)}_w{w_idx:02d}_c{c_idx:02d}.png"
            _save_raw_heatmap_png(hm_orig, raw_hm_path)
            _render_overlay_png(
                orig_norm,
                hm_orig,
                f"raptor_coatnet | {c} | w={w_idx:02d} c={c_idx:02d} {s_prov['slot_name']} (orig#{s_prov['orig_pick']})",
                png_path,
                crop_box=crop_box,
            )
            rap_overlays.append(
                {
                    "class": c,
                    "window_idx": w_idx,
                    "center_vol_idx": c_idx,
                    "slot_name": s_prov["slot_name"],
                    "plane": s_prov["plane"],
                    "series_key": s_prov["series_key"],
                    "sop_hash": s_prov["sop_hash"],
                    "orig_pick": s_prov["orig_pick"],
                    "orig_shape": list(orig_shape),
                    "crop_box": list(crop_box),
                    "window_ablation_importance": round(win_imp, 6),
                    "max_occlusion_drop": round(float(hm_384.max()), 6),
                    "path": str(png_path),
                    "raw_heatmap_path": str(raw_hm_path),
                }
            )
    rap_ms = round((time.perf_counter() - t_rap) * 1000.0, 3)

    r18_sig = 1.0 / (1.0 + np.exp(-r18_base))
    rap_sig = 1.0 / (1.0 + np.exp(-rap_base))
    baseline_table = [
        {
            "class": cls,
            "rsna_resnet18_raw_logit": float(r18_base[i]),
            "rsna_resnet18_sigmoid": float(r18_sig[i]),
            "raptor_coatnet_raw_logit": float(rap_base[i]),
            "raptor_coatnet_sigmoid": float(rap_sig[i]),
        }
        for i, cls in enumerate(RSNA_CLASSES)
    ]

    return {
        "baseline_table": baseline_table,
        "rsna_resnet18": {
            "runtime_ms": r18_ms,
            "patch_size": resnet_patch,
            "selected_slices": [(s, z) for s, z, _ in selected_r18],
            "overlays": r18_overlays,
        },
        "raptor_coatnet": {
            "runtime_ms": rap_ms,
            "patch_size": raptor_patch,
            "selected_windows": [(w, c) for w, c, _ in selected_rap],
            "overlays": rap_overlays,
        },
    }


def run_gradcam_reference(
    resnet_prep: Dict[str, Any],
    raptor_windows: np.ndarray,
    raptor_centers: Sequence[int],
    provenance: Dict[str, Any],
    occlusion_res: Dict[str, Any],
    out_dir: Path,
    target_classes: Sequence[str],
    resnet_ckpt: Path = DEFAULT_RESNET_CKPT,
    raptor_ckpt: Path = DEFAULT_RAPTOR_CKPT,
) -> Dict[str, Any]:
    """Optional PyTorch reference Grad-CAM on the selected slices/windows."""
    import torch
    import torch.nn.functional as F

    out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {}

    # 1. ResNet18 Grad-CAM
    ok_r18, _, reason_r18 = verify_resnet_checkpoint(resnet_ckpt, expected_sha256=RESNET_CKPT_SHA256)
    if not ok_r18:
        report["rsna_resnet18"] = {"status": "skipped", "reason": reason_r18}
    else:
        t0 = time.perf_counter()
        ckpt = torch.load(resnet_ckpt, map_location="cpu", weights_only=True)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model = _build_resnet18_mil_model()
        model.load_state_dict(sd, strict=True)
        model.eval()

        acts: List[torch.Tensor] = []
        grads: List[torch.Tensor] = []
        target_layer = model.slice_encoder.backbone[-2]  # layer4
        h_fwd = target_layer.register_forward_hook(lambda _m, _i, o: acts.append(o))
        h_bwd = target_layer.register_full_backward_hook(lambda _m, _gi, go: grads.append(go[0]))

        img_t = torch.from_numpy(resnet_prep["images"])
        meta_t = torch.from_numpy(resnet_prep["metadata"])
        mask_t = torch.from_numpy(resnet_prep["series_mask"])

        overlays = []
        try:
            for c in target_classes:
                acts.clear()
                grads.clear()
                model.zero_grad()
                logits = model(img_t, meta_t, mask_t)
                logits[0, RSNA_CLASSES.index(c)].backward()
                a = acts[0].detach()  # [B*S*N, C, H, W]
                g = grads[0].detach()
                weights = g.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((weights * a).sum(dim=1, keepdim=True))
                cam_up = F.interpolate(
                    cam, size=(RESNET_IMG_SIZE, RESNET_IMG_SIZE), mode="bilinear", align_corners=False
                ).view(RESNET_MAX_SERIES, RESNET_NUM_SLICES, RESNET_IMG_SIZE, RESNET_IMG_SIZE)

                for s, z in occlusion_res["rsna_resnet18"]["selected_slices"]:
                    slot_info = provenance["resnet_slots"][s]
                    slice_prov = slot_info["slices"][z]
                    hm_224 = cam_up[s, z].cpu().numpy()
                    hm_orig = map_heatmap_to_original_resnet(hm_224, slice_prov["orig_shape"])
                    p = out_dir / f"gradcam_rsna_resnet18_{_safe_slug(c)}_s{s}_z{z:02d}.png"
                    raw_p = out_dir / f"gradcam_raw_rsna_resnet18_{_safe_slug(c)}_s{s}_z{z:02d}.png"
                    _save_raw_heatmap_png(hm_orig, raw_p)
                    _render_overlay_png(
                        slice_prov["orig_norm"],
                        hm_orig,
                        f"Grad-CAM rsna_resnet18 | {c} | {slot_info['label']} z={z:02d}",
                        p,
                    )
                    overlays.append(
                        {
                            "class": c,
                            "slot_idx": s,
                            "slice_idx": z,
                            "plane": slice_prov["plane"],
                            "series_key": slice_prov["series_key"],
                            "sop_hash": slice_prov["sop_hash"],
                            "orig_pick": slice_prov["orig_pick"],
                            "orig_shape": list(slice_prov["orig_shape"]),
                            "path": str(p),
                            "raw_heatmap_path": str(raw_p),
                        }
                    )
        finally:
            h_fwd.remove()
            h_bwd.remove()
        report["rsna_resnet18"] = {
            "status": "success",
            "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "overlays": overlays,
        }

    # 2. Raptor CoAtNet Grad-CAM
    if not raptor_ckpt.is_file():
        report["raptor_coatnet"] = {"status": "skipped", "reason": "checkpoint_missing"}
    else:
        t0 = time.perf_counter()
        try:
            rap_model, _ = load_verified_raptor_model(raptor_ckpt, expected_sha256=RAPTOR_CKPT_SHA256)
            target_layer = rap_model.backbone.stages[-1]
            acts_r: List[torch.Tensor] = []
            grads_r: List[torch.Tensor] = []
            hf = target_layer.register_forward_hook(lambda _m, _i, o: acts_r.append(o))
            hb = target_layer.register_full_backward_hook(lambda _m, _gi, go: grads_r.append(go[0]))

            win_t = torch.from_numpy(raptor_windows)
            overlays_r = []
            vol_prov = provenance["raptor_vol_provenance"]
            try:
                for c in target_classes:
                    acts_r.clear()
                    grads_r.clear()
                    rap_model.zero_grad()
                    logits = rap_model(win_t)
                    logits[0, RSNA_CLASSES.index(c)].backward()
                    a = acts_r[0].detach()
                    g = grads_r[0].detach()
                    weights = g.mean(dim=(2, 3), keepdim=True)
                    cam = torch.relu((weights * a).sum(dim=1, keepdim=True))
                    cam_up = F.interpolate(
                        cam, size=(RAPTOR_MODEL_RES, RAPTOR_MODEL_RES), mode="bilinear", align_corners=False
                    ).view(RAPTOR_K_EVAL, RAPTOR_MODEL_RES, RAPTOR_MODEL_RES)

                    for w_idx, c_idx in occlusion_res["raptor_coatnet"]["selected_windows"]:
                        s_prov = vol_prov[c_idx]
                        hm_384 = cam_up[w_idx].cpu().numpy()
                        hm_orig = map_heatmap_to_original_raptor(hm_384, s_prov["orig_shape"], s_prov["crop_box"])
                        p = out_dir / f"gradcam_raptor_coatnet_{_safe_slug(c)}_w{w_idx:02d}_c{c_idx:02d}.png"
                        raw_p = out_dir / f"gradcam_raw_raptor_coatnet_{_safe_slug(c)}_w{w_idx:02d}_c{c_idx:02d}.png"
                        _save_raw_heatmap_png(hm_orig, raw_p)
                        _render_overlay_png(
                            s_prov["orig_norm"],
                            hm_orig,
                            f"Grad-CAM raptor_coatnet | {c} | w={w_idx:02d} c={c_idx:02d}",
                            p,
                            crop_box=s_prov["crop_box"],
                        )
                        overlays_r.append(
                            {
                                "class": c,
                                "window_idx": w_idx,
                                "center_vol_idx": c_idx,
                                "plane": s_prov["plane"],
                                "series_key": s_prov["series_key"],
                                "sop_hash": s_prov["sop_hash"],
                                "orig_pick": s_prov["orig_pick"],
                                "orig_shape": list(s_prov["orig_shape"]),
                                "crop_box": list(s_prov["crop_box"]),
                                "path": str(p),
                                "raw_heatmap_path": str(raw_p),
                            }
                        )
            finally:
                hf.remove()
                hb.remove()
            report["raptor_coatnet"] = {
                "status": "success",
                "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "overlays": overlays_r,
            }
        except Exception as exc:
            report["raptor_coatnet"] = {"status": "error", "reason": type(exc).__name__}

    return report


def compute_analysis_cache_key(
    dicom_dir: Path | str,
    mode: str,
    provider: str,
    model_selection: str,
    target_classes: Sequence[str],
    include_gradcam: bool,
    resnet_onnx: Path | str = DEFAULT_RESNET_ONNX,
    raptor_onnx: Path | str = DEFAULT_RAPTOR_ONNX,
) -> str:
    """Computes a deterministic PHI-free cache key from study, model, and parameter hashes."""
    import pydicom

    study_items: List[str] = []
    for path in sorted(Path(dicom_dir).rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=False)
        except Exception:
            continue
        if ds.get("Modality") != "MR":
            continue
        sop_h = hashlib.sha256(str(ds.get("SOPInstanceUID", "")).encode("utf-8")).hexdigest()[:12]
        study_items.append(f"{sop_h}:{ds.get('SeriesNumber')}:{ds.get('Rows')}x{ds.get('Columns')}")

    r18_h = sha256_file(Path(resnet_onnx)) if Path(resnet_onnx).is_file() else "missing"
    rap_h = sha256_file(Path(raptor_onnx)) if Path(raptor_onnx).is_file() else "missing"
    payload = {
        "study": sorted(study_items),
        "models": {"resnet18": r18_h, "raptor": rap_h},
        "params": {
            "mode": mode,
            "provider": provider,
            "model_selection": model_selection,
            "target_classes": list(target_classes),
            "include_gradcam": bool(include_gradcam),
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def load_cached_result(cache_dir: Path, cache_key: str) -> Optional[Dict[str, Any]]:
    """Loads cached JSON result if present and all referenced PNG artifacts still exist."""
    cache_file = cache_dir / f"{cache_key}.json"
    if not cache_file.is_file():
        return None
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    xai = data.get("xai")
    if isinstance(xai, dict):
        for p in (xai.get("contact_sheets") or {}).values():
            if p and not Path(p).is_file():
                return None
        for m_id in ("rsna_resnet18", "raptor_coatnet"):
            for ov in xai.get("occlusion", {}).get(m_id, {}).get("overlays", []):
                for k in ("path", "raw_heatmap_path"):
                    if ov.get(k) and not Path(ov[k]).is_file():
                        return None
    return data


def save_cached_result(cache_dir: Path, cache_key: str, payload: Dict[str, Any]) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{cache_key}.json"
    cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return cache_file


def run_xai_validation(
    dicom_dir: Path | str,
    out_dir: Path | str,
    resnet_onnx: Path | str = DEFAULT_RESNET_ONNX,
    raptor_onnx: Path | str = DEFAULT_RAPTOR_ONNX,
    provider: str = "DmlExecutionProvider",
    target_classes: Optional[Sequence[str]] = None,
    top_k_slices: int = 2,
    resnet_patch: int = 32,
    raptor_patch: int = 64,
    include_sensitivity: bool = True,
    include_gradcam: bool = False,
    resnet_ckpt: Path | str = DEFAULT_RESNET_CKPT,
    raptor_ckpt: Path | str = DEFAULT_RAPTOR_CKPT,
    seed: int = 42,
) -> Dict[str, Any]:
    """Runs T06b validation: contact sheets, optional sensitivity tests, occlusion, optional Grad-CAM."""
    run_id = str(uuid.uuid4())
    resolved_classes = _resolve_target_classes(target_classes)
    run_out_dir = Path(out_dir) / f"xai_{run_id}"
    run_out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp) / "study"
        stage_dir.mkdir(parents=True, exist_ok=True)
        filter_info = _stage_filtered_mr_study(Path(dicom_dir), stage_dir)

        resnet_prep = load_resnet_study(stage_dir)
        raptor_prep = load_raptor_study(stage_dir)
        provenance = extract_study_provenance(stage_dir)

    contact_sheets = export_contact_sheets(
        resnet_images=resnet_prep["images"],
        raptor_windows=raptor_prep["windows"],
        raptor_vol=raptor_prep["volume"],
        raptor_centers=raptor_prep["window_meta"]["centers"],
        provenance=provenance,
        out_dir=run_out_dir / "contact_sheets",
    )

    resnet_sess = create_resnet_session(Path(resnet_onnx), provider, allow_cpu_fallback=False)
    raptor_sess = create_raptor_session(Path(raptor_onnx), provider, allow_cpu_fallback=False)
    try:
        sensitivity = (
            run_sensitivity_tests(
                resnet_sess=resnet_sess,
                raptor_sess=raptor_sess,
                resnet_prep=resnet_prep,
                raptor_vol=raptor_prep["volume"],
                raptor_windows=raptor_prep["windows"],
                provenance=provenance,
                seed=seed,
            )
            if include_sensitivity
            else {"rsna_resnet18": {}, "raptor_coatnet": {}}
        )
        occlusion = run_occlusion_sensitivity(
            resnet_sess=resnet_sess,
            raptor_sess=raptor_sess,
            resnet_prep=resnet_prep,
            raptor_windows=raptor_prep["windows"],
            raptor_centers=raptor_prep["window_meta"]["centers"],
            provenance=provenance,
            out_dir=run_out_dir / "heatmaps_occlusion",
            target_classes=resolved_classes,
            top_k_slices=top_k_slices,
            resnet_patch=resnet_patch,
            raptor_patch=raptor_patch,
        )
    finally:
        del resnet_sess
        del raptor_sess

    gradcam: Optional[Dict[str, Any]] = None
    if include_gradcam:
        gradcam = run_gradcam_reference(
            resnet_prep=resnet_prep,
            raptor_windows=raptor_prep["windows"],
            raptor_centers=raptor_prep["window_meta"]["centers"],
            provenance=provenance,
            occlusion_res=occlusion,
            out_dir=run_out_dir / "heatmaps_gradcam",
            target_classes=resolved_classes,
            resnet_ckpt=Path(resnet_ckpt),
            raptor_ckpt=Path(raptor_ckpt),
        )

    report = {
        "run_id": run_id,
        "disclaimer": HEATMAP_DISCLAIMER,
        "provider": provider,
        "target_classes": resolved_classes,
        "onnx_hashes": {
            "rsna_resnet18": sha256_file(Path(resnet_onnx)),
            "raptor_coatnet": sha256_file(Path(raptor_onnx)),
        },
        "series_filter": filter_info,
        "table": occlusion.get("baseline_table", []),
        "contact_sheets": contact_sheets,
        "sensitivity": sensitivity,
        "occlusion": occlusion,
        "gradcam": gradcam,
        "output_dir": str(run_out_dir),
    }

    md = format_xai_markdown(report)
    (run_out_dir / f"xai_{run_id}.md").write_text(md, encoding="utf-8")
    (run_out_dir / f"xai_{run_id}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_xai_markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# T06b Technische Modellvalidierung & Explainable AI (`{report['run_id']}`)",
        "",
        f"> {report['disclaimer']}",
        "",
        f"- **Provider:** `{report['provider']}`",
        f"- **Zielklassen:** `{', '.join(report['target_classes'])}`",
        f"- **Serienfilter:** `{report['series_filter']['original_series_count']}` Original-Serien (`{report['series_filter']['staged_instances']}` Slices)",
        "",
        "## 1. Kontaktbögen",
    ]
    for k, v in report["contact_sheets"].items():
        lines.append(f"- **{k}:** `{v}`")

    lines.extend(["", "## 2. Sensitivitätstests (Logit- & Sigmoid-Delta vs. Baseline)"])
    for m_id in ("rsna_resnet18", "raptor_coatnet"):
        sens = report["sensitivity"].get(m_id, {})
        if not sens:
            lines.append(f"### {m_id}: im Detailmodus uebersprungen")
            continue
        lines.append(f"### {m_id}")
        lines.append("| Test | max |ΔLogit| | mean |ΔLogit| | max |ΔSigmoid| | Stärkste Klasse |")
        lines.append("| --- | ---: | ---: | ---: | --- |")
        for test_name in ("black_images", "gaussian_noise", "slice_order_reversed"):
            m = sens[test_name]
            lines.append(
                f"| {test_name} | {m['max_abs_logit_diff']:.4f} | {m['mean_abs_logit_diff']:.4f} | "
                f"{m['max_abs_sigmoid_diff']:.4f} | `{m['top_delta_class']}` ({m['top_delta_logit']:+.4f}) |"
            )
        for slot_lbl, m in sens.get("sequence_omission", {}).items():
            lines.append(
                f"| omit:{slot_lbl} | {m['max_abs_logit_diff']:.4f} | {m['mean_abs_logit_diff']:.4f} | "
                f"{m['max_abs_sigmoid_diff']:.4f} | `{m['top_delta_class']}` ({m['top_delta_logit']:+.4f}) |"
            )

    lines.extend(["", "## 3. Occlusion Sensitivity (GPU/ONNX)"])
    for m_id in ("rsna_resnet18", "raptor_coatnet"):
        occ = report["occlusion"][m_id]
        lines.append(f"- **{m_id}:** `{occ['runtime_ms']} ms`, `{len(occ['overlays'])}` Overlays erzeugt")

    if report.get("gradcam"):
        lines.extend(["", "## 4. Optionales PyTorch Referenz-Grad-CAM"])
        for m_id, gc in report["gradcam"].items():
            lines.append(f"- **{m_id}:** Status `{gc.get('status')}`, Laufzeit `{gc.get('runtime_ms', 'n/a')} ms`")

    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T06b Modellvalidierung & Explainable AI")
    parser.add_argument("--dicom-dir", type=Path, default=Path("data/dicom"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--provider", default="DmlExecutionProvider")
    parser.add_argument("--classes", nargs="+", default=["ACL", "Medial Meniscus", "Lateral Meniscus"])
    parser.add_argument("--top-k-slices", type=int, default=2)
    parser.add_argument("--resnet-patch", type=int, default=32)
    parser.add_argument("--raptor-patch", type=int, default=64)
    parser.add_argument("--grad-cam", action="store_true")
    parser.add_argument("--resnet-onnx", type=Path, default=DEFAULT_RESNET_ONNX)
    parser.add_argument("--raptor-onnx", type=Path, default=DEFAULT_RAPTOR_ONNX)
    args = parser.parse_args(argv)

    report = run_xai_validation(
        dicom_dir=args.dicom_dir,
        out_dir=args.out_dir,
        resnet_onnx=args.resnet_onnx,
        raptor_onnx=args.raptor_onnx,
        provider=args.provider,
        target_classes=args.classes,
        top_k_slices=args.top_k_slices,
        resnet_patch=args.resnet_patch,
        raptor_patch=args.raptor_patch,
        include_gradcam=args.grad_cam,
    )
    print(format_xai_markdown(report))
    print(f"\nErgebnisse gespeichert unter: {report['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
