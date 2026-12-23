"""Native PySide6 desktop workstation for MRT-Lab AI (T08 / T08c).

Graphite & Amber scientific workstation UI with default layperson-friendly
German overview mode and switchable expert mode. Reuses existing
mrtlab.benchmark, mrtlab.xai, and mrtlab.inspect modules without duplicating
inference or XAI logic. Strictly local, no PHI, no clinical diagnoses.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from PySide6.QtCore import QByteArray, QObject, QPoint, QSettings, Qt, QThread, Signal
from PySide6.QtGui import QImage, QPageLayout, QPageSize, QPainter, QPixmap, QTextDocument, QWheelEvent
from PySide6.QtPrintSupport import QPrinter
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .adapters.raptor_coatnet import (
    RSNA_CLASSES,
    _compute_normal_projection,
    _extract_pixel_slice,
    _series_plane_and_fluid,
)
from .benchmark import (
    DEFAULT_RAPTOR_ONNX,
    DEFAULT_RESNET_ONNX,
    DISCLAIMER,
    format_benchmark_markdown,
    run_dual_model_benchmark,
)
from .inspect import classify, number
from .llm_explain import (
    check_llm_availability,
    generate_local_llm_explanation,
)
from .xai import (
    HEATMAP_DISCLAIMER,
    _apply_hot_colormap,
    compute_analysis_cache_key,
    format_xai_markdown,
    load_cached_result,
    run_xai_validation,
    save_cached_result,
)

# Graphite & Amber Workstation Palette (no green/teal, no rounded cards, no gradients)
PALETTE = {
    "graphite": "#16181C",
    "anthracite": "#252930",
    "panel_alt": "#1D2026",
    "border": "#343942",
    "silver": "#D1D5DB",
    "muted": "#8B93A1",
    "amber": "#C99555",
    "steel": "#8299B4",
    "danger": "#B85C5C",
}

CLASS_PLAIN_INFO: Dict[str, Dict[str, str]] = {
    "ACL": {
        "de_name": "Vorderes Kreuzband (VKB)",
        "region": "Zentrales Kniegelenk",
        "plane": "Sagittal",
        "explanation": "Prueft Bildmuster entlang des vorderen Kreuzbands (Stabilisierung gegen Vorwaertsgleiten).",
    },
    "MCL": {
        "de_name": "Innenband (MCL)",
        "region": "Knie-Innenseite",
        "plane": "Coronal",
        "explanation": "Prueft Signalveraenderungen am medialen Seitenband auf der Innenseite des Knies.",
    },
    "Medial Meniscus": {
        "de_name": "Innenmeniskus",
        "region": "Innerer Gelenkspalt",
        "plane": "Sagittal / Coronal",
        "explanation": "Achtet auf Riss- oder Signalmuster im halbmondfoermigen Knorpelpuffer innen.",
    },
    "Lateral Meniscus": {
        "de_name": "Aussenmeniskus",
        "region": "Aeusserer Gelenkspalt",
        "plane": "Sagittal / Coronal",
        "explanation": "Achtet auf Signalmuster im Knorpelpuffer auf der Aussenseite des Kniegelenks.",
    },
    "Medial OA": {
        "de_name": "Gelenkverschleiss innen",
        "region": "Inneres Kniekompartiment",
        "plane": "Coronal / Sagittal",
        "explanation": "Erfasst Muster wie Gelenkspaltverschmaelerung oder Knorpelausduennung innen.",
    },
    "Lateral OA": {
        "de_name": "Gelenkverschleiss aussen",
        "region": "Aeusseres Kniekompartiment",
        "plane": "Coronal / Sagittal",
        "explanation": "Erfasst Muster fuer Knorpel- und Gelenkveraenderungen auf der Aussenseite.",
    },
    "PF OA": {
        "de_name": "Kniescheiben-Verschleiss",
        "region": "Kniescheibengelenk",
        "plane": "Axial / Sagittal",
        "explanation": "Prueft die Gleitflaeche zwischen Kniescheibe und Oberschenkelknochen.",
    },
    "Effusion": {
        "de_name": "Gelenkerguss (Fluessigkeit)",
        "region": "Gelenkkapsel",
        "plane": "Sagittal / Axial",
        "explanation": "Erkennt vermehrte Fluessigkeitsansammlung im Kniegelenk (hell in PD-FS).",
    },
    "Synovitis": {
        "de_name": "Schleimhaut-Reizung",
        "region": "Gelenkinnenhaut",
        "plane": "Axial / Sagittal",
        "explanation": "Prueft Verdickungen oder Reizmuster der Gelenkinnenhaut (Synovia).",
    },
    "Baker's": {
        "de_name": "Baker-Zyste",
        "region": "Kniekehle (hinten)",
        "plane": "Axial / Sagittal",
        "explanation": "Sucht nach fluessigkeitsgefuellten Ausstuelpungen in der Kniekehle.",
    },
    "Contusion": {
        "de_name": "Knochenprellung / Oedem",
        "region": "Knochenmark",
        "plane": "Coronal / Sagittal",
        "explanation": "Prueft helle Fluessigkeitseinlagerungen im Knochenmark nach Belastung/Trauma.",
    },
    "Fracture": {
        "de_name": "Knochenbruch / Fissur",
        "region": "Knochenstruktur",
        "plane": "Coronal / Sagittal",
        "explanation": "Achtet auf Unterbrechungen oder Linien in der Knochenrinde.",
    },
}

PLANE_ORIENTATION_GUIDE: Dict[str, str] = {
    "Sagittal": "Seitliche Ansicht (links/rechts im Knie) — Orientierung: Vorne (Anterior) / Hinten (Posterior) | Oben / Unten. Ideal fuer Kreuzbaender, Meniskushoerner, Erguss.",
    "Coronal": "Frontale Ansicht (von vorne) — Orientierung: Innen (Medial) / Aussen (Lateral) | Oben / Unten. Ideal fuer Seitenbaender (MCL), Meniskuskoerper, Knochenmarkoedem.",
    "Axial": "Querschnitt (von oben) — Orientierung: Vorne (Kniescheibe) / Hinten (Kniekehle) | Innen / Aussen. Ideal fuer Kniescheibengleitlager (PF) und Baker-Zyste.",
}

WORKSTATION_QSS = f"""
QMainWindow, QWidget {{
    background-color: {PALETTE['graphite']};
    color: {PALETTE['silver']};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
    border-radius: 0px;
}}
QToolBar {{
    background-color: {PALETTE['anthracite']};
    border-bottom: 1px solid {PALETTE['border']};
    spacing: 6px;
    padding: 4px 6px;
}}
QDockWidget {{
    border: 1px solid {PALETTE['border']};
}}
QDockWidget::title {{
    background-color: {PALETTE['anthracite']};
    color: {PALETTE['amber']};
    padding: 5px 8px;
    border-bottom: 1px solid {PALETTE['border']};
    font-weight: 600;
}}
QPushButton {{
    background-color: {PALETTE['anthracite']};
    color: {PALETTE['silver']};
    border: 1px solid {PALETTE['border']};
    padding: 4px 8px;
    min-height: 22px;
}}
QPushButton:hover {{
    border-color: {PALETTE['amber']};
    color: {PALETTE['amber']};
}}
QPushButton:checked {{
    border-color: {PALETTE['amber']};
    color: {PALETTE['amber']};
    background-color: {PALETTE['panel_alt']};
}}
QPushButton:pressed {{
    background-color: {PALETTE['panel_alt']};
}}
QPushButton:disabled {{
    color: {PALETTE['muted']};
    border-color: {PALETTE['panel_alt']};
}}
QPushButton#primaryBtn {{
    border-color: {PALETTE['amber']};
    color: {PALETTE['amber']};
    font-weight: 600;
}}
QComboBox, QPlainTextEdit, QTableWidget {{
    background-color: {PALETTE['panel_alt']};
    color: {PALETTE['silver']};
    border: 1px solid {PALETTE['border']};
    selection-background-color: {PALETTE['anthracite']};
    selection-color: {PALETTE['amber']};
}}
QHeaderView::section {{
    background-color: {PALETTE['anthracite']};
    color: {PALETTE['steel']};
    border: 1px solid {PALETTE['border']};
    padding: 4px 6px;
    font-weight: 600;
}}
QTabWidget::pane {{
    border: 1px solid {PALETTE['border']};
    background-color: {PALETTE['graphite']};
}}
QTabBar::tab {{
    background-color: {PALETTE['anthracite']};
    color: {PALETTE['muted']};
    border: 1px solid {PALETTE['border']};
    padding: 5px 12px;
}}
QTabBar::tab:selected {{
    color: {PALETTE['amber']};
    border-bottom: 2px solid {PALETTE['amber']};
}}
QSplitter::handle {{
    background-color: {PALETTE['border']};
    width: 2px;
    height: 2px;
}}
QProgressBar {{
    background-color: {PALETTE['panel_alt']};
    border: 1px solid {PALETTE['border']};
    text-align: center;
    color: {PALETTE['silver']};
    max-height: 16px;
}}
QProgressBar::chunk {{
    background-color: {PALETTE['amber']};
}}
QSlider::groove:horizontal {{
    border: 1px solid {PALETTE['border']};
    height: 4px;
    background: {PALETTE['panel_alt']};
}}
QSlider::handle:horizontal {{
    background: {PALETTE['amber']};
    border: 1px solid {PALETTE['silver']};
    width: 10px;
    margin: -4px 0;
}}
QStatusBar {{
    background-color: {PALETTE['anthracite']};
    border-top: 1px solid {PALETTE['border']};
    color: {PALETTE['muted']};
}}
"""


def load_dicom_series_for_viewer(
    dicom_dir: Path,
    include_excluded: bool = False,
) -> Dict[str, Any]:
    """Loads anonymized MR series grouped by DICOM orientation; excludes Localizer/SWIFT by default."""
    import pydicom

    if not dicom_dir.is_dir():
        raise FileNotFoundError("dicom_directory_missing")

    series_map: Dict[Tuple[str, str], List[Any]] = defaultdict(list)
    seen_sops = set()
    for path in sorted(dicom_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            ds = pydicom.dcmread(path, force=False)
        except Exception:
            continue
        if ds.get("Modality") != "MR":
            continue
        st = ds.get("StudyInstanceUID")
        se = ds.get("SeriesInstanceUID")
        so = ds.get("SOPInstanceUID")
        if not st or not se or not so or str(so) in seen_sops:
            continue
        seen_sops.add(str(so))
        series_map[(str(st), str(se))].append(ds)

    if not series_map:
        raise ValueError("no_mr_series_found")

    series_list: List[Dict[str, Any]] = []
    excluded_count = 0
    for (_, suid), instances in series_map.items():
        cls_info = classify(instances[0])
        variant = cls_info["variant"]
        if not include_excluded and variant in ("localizer", "swift-named"):
            excluded_count += 1
            continue

        plane, fluid = _series_plane_and_fluid(instances[0])
        iop_plane = plane or ("Oblique" if cls_info["plane"] == "oblique" else "Unbekannt")
        is_pd_fs = cls_info["contrast_hint"] == "PD" and cls_info["fat_suppression_hint"] == "present"

        ordered = sorted(
            instances,
            key=lambda d: (
                _compute_normal_projection(d),
                number(d.get("InstanceNumber")) is None,
                number(d.get("InstanceNumber")) or 0.0,
            ),
        )
        slices = [_extract_pixel_slice(d) for d in ordered]
        sop_hashes = [
            hashlib.sha256(str(d.get("SOPInstanceUID", "")).encode("utf-8")).hexdigest()[:12]
            for d in ordered
        ]
        s_num = number(instances[0].get("SeriesNumber"))
        series_hash = hashlib.sha256(suid.encode("utf-8")).hexdigest()[:8]
        seq_tag = f"{cls_info['contrast_hint']}{'-FS' if cls_info['fat_suppression_hint'] == 'present' else ''}"
        series_list.append(
            {
                "series_key": series_hash,
                "series_number": int(s_num) if s_num is not None else None,
                "plane": iop_plane,
                "fluid": fluid,
                "is_pd_fs": is_pd_fs,
                "variant": variant,
                "slice_count": len(slices),
                "slices": slices,
                "sop_hashes": sop_hashes,
                "label": (
                    f"S{int(s_num) if s_num is not None else '?'} | {iop_plane} | "
                    f"{seq_tag} | {variant} ({len(slices)})"
                ),
            }
        )

    series_list.sort(key=lambda x: (x["series_number"] is None, x["series_number"] or 0, x["series_key"]))
    return {"series": series_list, "excluded_count": excluded_count}


def select_preferred_series_index(all_series: List[Dict[str, Any]], preferred_plane: str) -> int:
    """Selects PD-FS original series in preferred_plane first, then fluid/other original."""
    if not all_series:
        return -1

    def _rank(item: Dict[str, Any]) -> Tuple[int, int, int]:
        plane_match = 0 if item["plane"] == preferred_plane else 1
        orig_match = 0 if item["variant"] not in ("localizer", "swift-named") else 1
        if item.get("is_pd_fs"):
            contrast_rank = 0
        elif item.get("fluid") == 1:
            contrast_rank = 1
        else:
            contrast_rank = 2
        return (plane_match, orig_match, contrast_rank)

    return min(range(len(all_series)), key=lambda i: _rank(all_series[i]))


def verify_overlay_geometry(
    overlay_entry: Dict[str, Any],
    displayed_meta: Dict[str, Any],
) -> Tuple[bool, str]:
    """Strictly verifies series, slice ID (sop_hash), plane, shape, and crop_box before displaying an overlay."""
    ov_path = overlay_entry.get("raw_heatmap_path") or overlay_entry.get("path")
    if not ov_path or not Path(ov_path).is_file():
        return False, "Overlay-Datei fehlt"

    orig_shape = overlay_entry.get("orig_shape")
    disp_shape = displayed_meta.get("shape")
    if not orig_shape or not disp_shape or tuple(int(v) for v in orig_shape) != tuple(int(v) for v in disp_shape):
        return False, f"Shape-Mismatch: Overlay {orig_shape} != Bild {disp_shape}"

    ov_plane = overlay_entry.get("plane")
    disp_plane = displayed_meta.get("plane")
    if not ov_plane or not disp_plane or ov_plane != disp_plane:
        return False, f"Ebenen-Mismatch: {ov_plane} != {disp_plane}"

    ov_series = overlay_entry.get("series_key")
    disp_series = displayed_meta.get("series_key")
    if not ov_series or not disp_series or ov_series != disp_series:
        return False, f"Serien-Mismatch: {ov_series} != {disp_series}"

    ov_sop = overlay_entry.get("sop_hash")
    disp_sop = displayed_meta.get("sop_hash")
    if not ov_sop or not disp_sop or ov_sop != disp_sop:
        return False, f"Schicht-ID-Mismatch: {ov_sop} != {disp_sop}"

    crop_box = overlay_entry.get("crop_box")
    if crop_box is not None:
        if len(crop_box) != 3:
            return False, "Ungueltige crop_box"
        y0, x0, cpx = (int(v) for v in crop_box)
        if y0 < 0 or x0 < 0 or cpx <= 0 or y0 + cpx > orig_shape[0] or x0 + cpx > orig_shape[1]:
            return False, "crop_box ausserhalb Originalbild"
    return True, "Serie, Schicht-ID, Ebene & Geometrie verifiziert"


def _slice_to_qpixmap(
    raw_slice: np.ndarray,
    window_center: float,
    window_width: float,
    display_mode: str = "Originalbild",
    overlay_path: Optional[Path] = None,
    overlay_alpha: float = 0.0,
) -> QPixmap:
    arr = raw_slice.astype(np.float32)
    w = max(float(window_width), 1e-3)
    lo = float(window_center) - w / 2.0
    hi = float(window_center) + w / 2.0
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    u8 = np.clip(norm * 255.0, 0.0, 255.0).round().astype(np.uint8)
    rgb = np.stack([u8, u8, u8], axis=-1).astype(np.float32)

    if overlay_path is not None and overlay_path.is_file() and display_mode in ("Heatmap", "Overlay"):
        with Image.open(overlay_path) as ov_im:
            ov_rgb = np.asarray(
                ov_im.convert("RGB").resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        if display_mode == "Heatmap":
            rgb = ov_rgb
        else:
            a = float(np.clip(overlay_alpha, 0.0, 1.0))
            rgb = np.clip(rgb * (1.0 - a) + ov_rgb * a, 0.0, 255.0)

    out_u8 = np.ascontiguousarray(rgb.round().astype(np.uint8))
    h, w_px, _ = out_u8.shape
    qimg = QImage(out_u8.data, w_px, h, 3 * w_px, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class ColorbarWidget(QWidget):
    """Scientific hot LUT colorbar for verified heatmaps (0.0 -> 1.0)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(28)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(6)
        self.lbl_lo = QLabel("0.0")
        self.lbl_bar = QLabel()
        self.lbl_bar.setFixedHeight(12)
        self.lbl_hi = QLabel("1.0")
        layout.addWidget(self.lbl_lo)
        layout.addWidget(self.lbl_bar, 1)
        layout.addWidget(self.lbl_hi)
        self._render_lut()

    def _render_lut(self) -> None:
        ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32)[None, :]
        rgb = np.repeat(_apply_hot_colormap(ramp), 12, axis=0)
        qimg = QImage(rgb.data, 256, 12, 3 * 256, QImage.Format.Format_RGB888)
        self.lbl_bar.setPixmap(QPixmap.fromImage(qimg.copy()).scaled(200, 12, Qt.AspectRatioMode.IgnoreAspectRatio))


class InteractiveSliceCanvas(QWidget):
    """Interactive MRI canvas supporting Fit-to-Window, wheel slices, Ctrl+wheel zoom, pan, double-click max."""

    wheel_slice = Signal(int)
    zoom_changed = Signal(float)
    double_clicked = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._pixmap: Optional[QPixmap] = None
        self._fit_mode = True
        self._zoom = 1.0
        self._pan = QPoint(0, 0)
        self._drag_start: Optional[QPoint] = None
        self.setMinimumSize(160, 160)

    def set_pixmap(self, pm: Optional[QPixmap]) -> None:
        self._pixmap = pm
        self.update()

    def set_fit_mode(self, enabled: bool) -> None:
        self._fit_mode = enabled
        if enabled:
            self._zoom = 1.0
            self._pan = QPoint(0, 0)
        self.update()

    def set_zoom(self, zoom: float) -> None:
        self._fit_mode = False
        self._zoom = float(np.clip(zoom, 0.25, 6.0))
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(Qt.GlobalColor.gray)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Kein Bild")
            return

        if self._fit_mode:
            scaled = self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)
        else:
            base_fit = min(
                self.width() / max(self._pixmap.width(), 1),
                self.height() / max(self._pixmap.height(), 1),
            )
            scale = base_fit * self._zoom
            tw = max(1, int(self._pixmap.width() * scale))
            th = max(1, int(self._pixmap.height() * scale))
            scaled = self._pixmap.scaled(tw, th, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            x = (self.width() - scaled.width()) // 2 + self._pan.x()
            y = (self.height() - scaled.height()) // 2 + self._pan.y()
            painter.drawPixmap(x, y, scaled)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            factor = 1.15 if delta > 0 else (1.0 / 1.15)
            new_z = float(np.clip(self._zoom * factor, 0.25, 6.0))
            self.set_zoom(new_z)
            self.zoom_changed.emit(new_z)
        else:
            self.wheel_slice.emit(-1 if delta > 0 else 1)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._fit_mode:
            self._drag_start = event.pos()

    def mouseMoveEvent(self, event: Any) -> None:
        if self._drag_start is not None:
            diff = event.pos() - self._drag_start
            self._pan += diff
            self._drag_start = event.pos()
            self.update()

    def mouseReleaseEvent(self, _event: Any) -> None:
        self._drag_start = None

    def mouseDoubleClickEvent(self, _event: Any) -> None:
        self.double_clicked.emit()


class PlaneViewportWidget(QWidget):
    """Compact MRI slice viewport with Fit-to-Window, wheel navigation, zoom, pan, contrast, and double-click maximize."""

    maximize_requested = Signal(object)
    slice_changed = Signal()

    def __init__(self, plane_title: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.plane_title = plane_title
        self._series: Optional[Dict[str, Any]] = None
        self._slice_idx = 0
        self._wc = 0.5
        self._ww = 1.0
        self._display_mode = "Originalbild"
        self._overlay_path: Optional[Path] = None
        self._overlay_alpha = 0.0
        self._all_series: List[Dict[str, Any]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        hdr = QHBoxLayout()
        self.title_lbl = QLabel(f"{plane_title}: keine Serie")
        self.title_lbl.setStyleSheet(f"color: {PALETTE['amber']}; font-weight: 600;")
        self.slice_lbl = QLabel("0/0")
        self.slice_lbl.setStyleSheet(f"color: {PALETTE['steel']};")
        self.btn_fit = QPushButton("Fit")
        self.btn_fit.setFixedWidth(36)
        self.btn_fit.clicked.connect(self.fit_to_window)
        hdr.addWidget(self.title_lbl, 1)
        hdr.addWidget(self.slice_lbl)
        hdr.addWidget(self.btn_fit)
        layout.addLayout(hdr)

        self.orient_lbl = QLabel(PLANE_ORIENTATION_GUIDE.get(plane_title, ""))
        self.orient_lbl.setWordWrap(True)
        self.orient_lbl.setStyleSheet(f"color: {PALETTE['muted']}; font-size: 10px;")
        layout.addWidget(self.orient_lbl)

        self.series_combo = QComboBox()
        self.series_combo.currentIndexChanged.connect(self._on_series_changed)
        layout.addWidget(self.series_combo)

        self.canvas = InteractiveSliceCanvas()
        self.canvas.wheel_slice.connect(self._step_slice)
        self.canvas.zoom_changed.connect(self._sync_zoom_slider)
        self.canvas.double_clicked.connect(lambda: self.maximize_requested.emit(self))
        layout.addWidget(self.canvas, 1)

        self.slice_slider = QSlider(Qt.Orientation.Horizontal)
        self.slice_slider.setMinimum(0)
        self.slice_slider.setMaximum(0)
        self.slice_slider.valueChanged.connect(self._on_slice_changed)
        layout.addWidget(self.slice_slider)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Zoom"))
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(25, 400)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self._on_zoom_changed)
        ctrl.addWidget(self.zoom_slider)

        ctrl.addWidget(QLabel("Kontrast"))
        self.contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_slider.setRange(10, 200)
        self.contrast_slider.setValue(100)
        self.contrast_slider.valueChanged.connect(self._on_contrast_changed)
        ctrl.addWidget(self.contrast_slider)
        layout.addLayout(ctrl)

    def fit_to_window(self) -> None:
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(100)
        self.zoom_slider.blockSignals(False)
        self.canvas.set_fit_mode(True)

    def _step_slice(self, step: int) -> None:
        if not self._series or not self._series["slices"]:
            return
        nxt = int(np.clip(self._slice_idx + step, 0, len(self._series["slices"]) - 1))
        if nxt != self._slice_idx:
            self.slice_slider.setValue(nxt)

    def _sync_zoom_slider(self, zoom: float) -> None:
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(int(round(zoom * 100)))
        self.zoom_slider.blockSignals(False)

    def set_series_choices(self, all_series: List[Dict[str, Any]], preferred_plane: str) -> None:
        self._all_series = all_series
        self.series_combo.blockSignals(True)
        self.series_combo.clear()
        for idx, item in enumerate(all_series):
            self.series_combo.addItem(item["label"], idx)
        best_idx = select_preferred_series_index(all_series, preferred_plane)
        self.series_combo.setCurrentIndex(best_idx)
        self.series_combo.blockSignals(False)
        self._on_series_changed(self.series_combo.currentIndex())

    def current_series(self) -> Optional[Dict[str, Any]]:
        return self._series

    def current_slice_meta(self) -> Optional[Dict[str, Any]]:
        if not self._series or not self._series["slices"]:
            return None
        return {
            "shape": tuple(self._series["slices"][self._slice_idx].shape),
            "plane": self._series["plane"],
            "series_key": self._series["series_key"],
            "sop_hash": self._series["sop_hashes"][self._slice_idx],
        }

    def jump_to_series_and_slice(self, series_key: str, sop_hash: str) -> bool:
        for idx, item in enumerate(self._all_series):
            if item["series_key"] == series_key and sop_hash in item["sop_hashes"]:
                self.series_combo.setCurrentIndex(idx)
                s_idx = item["sop_hashes"].index(sop_hash)
                self.slice_slider.setValue(s_idx)
                return True
        return False

    def _on_series_changed(self, combo_idx: int) -> None:
        if combo_idx < 0 or combo_idx >= len(self._all_series):
            self._series = None
            self.title_lbl.setText(f"{self.plane_title}: keine Serie")
            self.slice_lbl.setText("0/0")
            self.slice_slider.setRange(0, 0)
            self.canvas.set_pixmap(None)
            return
        self._series = self._all_series[combo_idx]
        n = len(self._series["slices"])
        self._slice_idx = n // 2 if n > 0 else 0
        self.slice_slider.blockSignals(True)
        self.slice_slider.setRange(0, max(0, n - 1))
        self.slice_slider.setValue(self._slice_idx)
        self.slice_slider.blockSignals(False)
        self._reset_window_from_slice()
        self.fit_to_window()
        self.render()
        self.slice_changed.emit()

    def _reset_window_from_slice(self) -> None:
        if not self._series or not self._series["slices"]:
            return
        sl = self._series["slices"][self._slice_idx]
        lo, hi = float(np.percentile(sl, 1.0)), float(np.percentile(sl, 99.5))
        self._ww = max(hi - lo, 1.0)
        self._wc = (hi + lo) / 2.0

    def _on_slice_changed(self, val: int) -> None:
        self._slice_idx = val
        self._reset_window_from_slice()
        self.render()
        self.slice_changed.emit()

    def _on_zoom_changed(self, val: int) -> None:
        self.canvas.set_zoom(val / 100.0)

    def _on_contrast_changed(self, val: int) -> None:
        if not self._series or not self._series["slices"]:
            return
        sl = self._series["slices"][self._slice_idx]
        lo, hi = float(np.percentile(sl, 1.0)), float(np.percentile(sl, 99.5))
        base_w = max(hi - lo, 1.0)
        self._ww = base_w * (100.0 / max(val, 10))
        self._wc = (hi + lo) / 2.0
        self.render()

    def set_overlay(self, display_mode: str, overlay_path: Optional[Path], alpha: float) -> None:
        self._display_mode = display_mode
        self._overlay_path = overlay_path
        self._overlay_alpha = alpha
        self.render()

    def current_shape(self) -> Optional[Tuple[int, int]]:
        if not self._series or not self._series["slices"]:
            return None
        return tuple(self._series["slices"][self._slice_idx].shape)

    def render(self) -> None:
        if not self._series or not self._series["slices"]:
            return
        sl = self._series["slices"][self._slice_idx]
        n = len(self._series["slices"])
        self.title_lbl.setText(f"{self.plane_title} ({self._series['plane']})")
        self.slice_lbl.setText(f"{self._slice_idx + 1}/{n}")
        pm = _slice_to_qpixmap(
            sl,
            self._wc,
            self._ww,
            display_mode=self._display_mode,
            overlay_path=self._overlay_path,
            overlay_alpha=self._overlay_alpha,
        )
        self.canvas.set_pixmap(pm)


class AnalysisWorker(QObject):
    """Background worker for Standardanalyse, Detailanalyse, and Forschungsmodus with local hash cache."""

    progress = Signal(int, str)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        mode: str,
        dicom_dir: Path,
        out_dir: Path,
        provider: str,
        model_selection: str,
        target_classes: List[str],
        include_gradcam: bool,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.dicom_dir = dicom_dir
        self.out_dir = out_dir
        self.provider = provider
        self.model_selection = model_selection
        self.target_classes = target_classes
        self.include_gradcam = include_gradcam
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            self.progress.emit(5, "Pruefe lokalen Hash-Cache (ohne PHI)...")
            eff_gradcam = True if self.mode == "Forschungsmodus" else self.include_gradcam
            cache_dir = self.out_dir / "cache"
            cache_key = compute_analysis_cache_key(
                dicom_dir=self.dicom_dir,
                mode=self.mode,
                provider=self.provider,
                model_selection=self.model_selection,
                target_classes=self.target_classes,
                include_gradcam=eff_gradcam,
            )
            cached = load_cached_result(cache_dir, cache_key)
            if cached is not None:
                self.progress.emit(100, f"Aus lokalem Cache geladen ({cache_key[:8]})")
                self.finished.emit({**cached, "cache_hit": True, "cache_key": cache_key})
                return

            if self._cancelled:
                self.failed.emit("Abgebrochen")
                return

            bench_report = None
            xai_report = None
            if self.mode == "Standardanalyse":
                self.progress.emit(30, "Standardanalyse: Dual-Model Inferenz (kein automatisches XAI)...")
                bench_report = run_dual_model_benchmark(
                    dicom_dir=self.dicom_dir,
                    resnet_onnx=DEFAULT_RESNET_ONNX,
                    raptor_onnx=DEFAULT_RAPTOR_ONNX,
                    provider=self.provider,
                )
                self.out_dir.mkdir(parents=True, exist_ok=True)
                rid = bench_report["run_id"]
                (self.out_dir / f"benchmark_{rid}.json").write_text(json.dumps(bench_report, indent=2), encoding="utf-8")
                (self.out_dir / f"benchmark_{rid}.md").write_text(format_benchmark_markdown(bench_report), encoding="utf-8")
            elif self.mode == "Detailanalyse":
                self.progress.emit(40, "Detailanalyse: Gezielte Heatmaps fuer gewaehlte Klasse...")
                xai_report = run_xai_validation(
                    dicom_dir=self.dicom_dir,
                    out_dir=self.out_dir,
                    resnet_onnx=DEFAULT_RESNET_ONNX,
                    raptor_onnx=DEFAULT_RAPTOR_ONNX,
                    provider=self.provider,
                    target_classes=self.target_classes,
                    top_k_slices=2,
                    include_sensitivity=False,
                    include_gradcam=False,
                )
            else:
                self.progress.emit(40, "Forschungsmodus: Sensitivitaetstests, Occlusion & Grad-CAM...")
                xai_report = run_xai_validation(
                    dicom_dir=self.dicom_dir,
                    out_dir=self.out_dir,
                    resnet_onnx=DEFAULT_RESNET_ONNX,
                    raptor_onnx=DEFAULT_RAPTOR_ONNX,
                    provider=self.provider,
                    target_classes=self.target_classes,
                    top_k_slices=2,
                    include_sensitivity=True,
                    include_gradcam=eff_gradcam,
                )

            if self._cancelled:
                self.failed.emit("Abgebrochen")
                return

            payload = {"benchmark": bench_report, "xai": xai_report}
            save_cached_result(cache_dir, cache_key, payload)
            self.progress.emit(100, "Abgeschlossen")
            self.finished.emit({**payload, "cache_hit": False, "cache_key": cache_key})
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}")


class LlmExplainWorker(QObject):
    """Background worker generating short German summary via local Qwen3.5-9B + deterministic fallback."""

    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self, report: Dict[str, Any], cache_dir: Path) -> None:
        super().__init__()
        self.report = report
        self.cache_dir = cache_dir

    def run(self) -> None:
        try:
            res = generate_local_llm_explanation(self.report, cache_dir=self.cache_dir)
            self.finished.emit(res)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MrtLabMainWindow(QMainWindow):
    """Main Graphite & Amber scientific workstation window with Overview & Expert modes."""

    def __init__(self, use_settings: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("MRT-Lab AI Workstation — Forschungssoftware (keine Diagnose)")
        self.resize(1540, 920)
        self.setDockNestingEnabled(True)
        self.setStyleSheet(WORKSTATION_QSS)

        self._use_settings = use_settings
        self._settings = QSettings("MRT-Lab-AI", "Workstation") if use_settings else None
        self._dicom_dir: Optional[Path] = None
        self._out_dir: Path = Path("results")
        self._benchmark_report: Optional[Dict[str, Any]] = None
        self._xai_report: Optional[Dict[str, Any]] = None
        self._last_llm_summary: Optional[Dict[str, Any]] = None
        self._maximized_vp: Optional[PlaneViewportWidget] = None
        self._thread: Optional[QThread] = None
        self._worker: Optional[AnalysisWorker] = None
        self._llm_thread: Optional[QThread] = None
        self._llm_worker: Optional[LlmExplainWorker] = None

        self._build_toolbar()
        self._build_central_viewports()
        self._build_docks()
        self._build_status_bar()
        self._restore_layout_settings()
        self._apply_ui_mode("Uebersichtsmodus")

    def _build_toolbar(self) -> None:
        tb = QToolBar("Hauptwerkzeuge")
        tb.setObjectName("mainToolbar")
        tb.setMovable(False)
        self.addToolBar(tb)

        self.btn_import = QPushButton("DICOM-Ordner laden")
        self.btn_import.setObjectName("primaryBtn")
        self.btn_import.clicked.connect(self._choose_dicom_dir)
        tb.addWidget(self.btn_import)

        self.chk_include_excluded = QCheckBox("Localizer/SWIFT")
        self.chk_include_excluded.setChecked(False)
        self.chk_include_excluded.toggled.connect(self._reload_current_dicom)
        tb.addWidget(self.chk_include_excluded)

        self.btn_load_res = QPushButton("Ergebnis JSON laden")
        self.btn_load_res.clicked.connect(self._load_existing_json)
        tb.addWidget(self.btn_load_res)

        tb.addSeparator()

        self.ui_mode_combo = QComboBox()
        self.ui_mode_combo.addItems(["Uebersichtsmodus", "Expertenmodus"])
        self.ui_mode_combo.currentTextChanged.connect(self._apply_ui_mode)
        tb.addWidget(QLabel("Ansichtsmodus:"))
        tb.addWidget(self.ui_mode_combo)

        self.model_combo = QComboBox()
        self.model_combo.addItems(["Dual (ResNet18 + Raptor)", "rsna_resnet18", "raptor_coatnet"])
        tb.addWidget(QLabel("Modell:"))
        tb.addWidget(self.model_combo)

        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["DmlExecutionProvider", "CPUExecutionProvider"])
        tb.addWidget(QLabel("Backend:"))
        tb.addWidget(self.provider_combo)

        self.analysis_mode_combo = QComboBox()
        self.analysis_mode_combo.addItems(["Standardanalyse", "Detailanalyse", "Forschungsmodus"])
        self.analysis_mode_combo.setCurrentText("Standardanalyse")
        tb.addWidget(QLabel("Analyse:"))
        tb.addWidget(self.analysis_mode_combo)

        self.btn_run_analysis = QPushButton("Analyse starten")
        self.btn_run_analysis.setObjectName("primaryBtn")
        self.btn_run_analysis.clicked.connect(lambda: self._start_worker(self.analysis_mode_combo.currentText()))
        tb.addWidget(self.btn_run_analysis)

        self.btn_cancel = QPushButton("Abbrechen")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_worker)
        tb.addWidget(self.btn_cancel)

        tb.addSeparator()
        self.btn_toggle_log = QPushButton("Protokoll")
        self.btn_toggle_log.setCheckable(True)
        self.btn_toggle_log.setChecked(False)
        tb.addWidget(self.btn_toggle_log)

        self.btn_reset_layout = QPushButton("Layout Reset")
        self.btn_reset_layout.clicked.connect(self.reset_layout)
        tb.addWidget(self.btn_reset_layout)

        self.btn_export = QPushButton("Lokal exportieren")
        self.btn_export.clicked.connect(self._export_results)
        tb.addWidget(self.btn_export)

    def _build_central_viewports(self) -> None:
        central = QWidget()
        v = QVBoxLayout(central)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(4)

        banner = QLabel(f"FORSCHUNGSSOFTWARE — {DISCLAIMER} | {HEATMAP_DISCLAIMER}")
        banner.setStyleSheet(
            f"background-color: {PALETTE['anthracite']}; color: {PALETTE['amber']}; "
            f"border: 1px solid {PALETTE['border']}; padding: 4px 8px; font-weight: 600;"
        )
        v.addWidget(banner)

        self.center_tabs = QTabWidget()

        # Tab 1: 3-Plane MRI Viewports in adjustable QSplitter
        self.mpr_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.vp_sag = PlaneViewportWidget("Sagittal")
        self.vp_cor = PlaneViewportWidget("Coronal")
        self.vp_ax = PlaneViewportWidget("Axial")
        for vp in (self.vp_sag, self.vp_cor, self.vp_ax):
            vp.maximize_requested.connect(self.toggle_viewport_maximize)
            vp.slice_changed.connect(self._update_overlay_selection)
            self.mpr_splitter.addWidget(vp)
        self.center_tabs.addTab(self.mpr_splitter, "MRT-Ansicht (Sag / Cor / Ax)")

        # Tab 2: Contact Sheets
        self.contact_tabs = QTabWidget()
        self.contact_labels: Dict[str, QLabel] = {}
        for key, title in (
            ("rsna_resnet18", "ResNet18 Eingaben"),
            ("raptor_coatnet_windows", "Raptor 42 Fenster"),
            ("raptor_coatnet_volume", "Raptor 64-Slice Volumen"),
        ):
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            lbl = QLabel("Noch kein Kontaktbogen geladen")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sc.setWidget(lbl)
            self.contact_labels[key] = lbl
            self.contact_tabs.addTab(sc, title)
        self.center_tabs.addTab(self.contact_tabs, "Kontaktboegen")

        # Tab 3: Ergebnisse verstehen (local Qwen3.5-9B + structured plain-German summary)
        understand_widget = QWidget()
        ul = QVBoxLayout(understand_widget)
        ul.setContentsMargins(6, 6, 6, 6)
        ul.setSpacing(6)
        uhdr = QHBoxLayout()
        avail = check_llm_availability()
        self.llm_info_lbl = QLabel(
            f"Lokales Sprachmodell: {avail['name']} ({avail['quantization']}) | {avail['backend']} | "
            f"Bereit: {'Ja' if avail['model_exists'] and avail['server_exists'] else 'Nein'} — Keine Bilduebertragung"
        )
        self.llm_info_lbl.setStyleSheet(f"color: {PALETTE['steel']};")
        self.btn_llm_explain = QPushButton("Lokale KI-Erlaeuterung (Qwen3.5-9B)")
        self.btn_llm_explain.setObjectName("primaryBtn")
        self.btn_llm_explain.clicked.connect(self._start_llm_explanation)
        uhdr.addWidget(self.llm_info_lbl, 1)
        uhdr.addWidget(self.btn_llm_explain)
        ul.addLayout(uhdr)

        self.understand_text = QPlainTextEdit()
        self.understand_text.setReadOnly(True)
        self.understand_text.setPlainText(
            "Noch keine Modellergebnisse geladen. Starten Sie eine Standardanalyse oder laden Sie ein Ergebnis-JSON.\n"
            "Hinweis: An das lokale LLM werden ausschliesslich strukturierte Zahlenwerte uebermittelt (keine MRT-Bilder, keine PHI)."
        )
        ul.addWidget(self.understand_text, 1)
        self.center_tabs.addTab(understand_widget, "Ergebnisse verstehen")

        v.addWidget(self.center_tabs, 1)
        self.setCentralWidget(central)

    def _build_docks(self) -> None:
        # Right Dock 0 (Default Overview Mode): Layperson-friendly German overview
        self.dock_overview = QDockWidget("Untersuchungsuebersicht (Deutsch, laienfreundlich)", self)
        self.dock_overview.setObjectName("dockOverview")
        self.dock_overview.setMinimumWidth(520)
        w_ov = QWidget()
        l_ov = QVBoxLayout(w_ov)
        l_ov.setContentsMargins(6, 6, 6, 6)
        l_ov.setSpacing(6)

        self.overview_summary_lbl = QLabel(
            "Hinweis: Modellwerte sind experimentelle Rohwerte (keine Wahrscheinlichkeiten, keine Diagnosegrenzen, kein Befund). "
            "Klicken Sie eine Zeile an, um die zugehoerige Heatmap auf der passenden MRT-Schicht anzuzeigen."
        )
        self.overview_summary_lbl.setWordWrap(True)
        self.overview_summary_lbl.setStyleSheet(f"color: {PALETTE['steel']};")
        l_ov.addWidget(self.overview_summary_lbl)

        self.overview_table = QTableWidget(len(RSNA_CLASSES), 6)
        self.overview_table.setWordWrap(False)
        self.overview_table.setHorizontalHeaderLabels(
            ["Struktur (Deutsch)", "Klasse", "ResNet18", "Raptor", "Modellabweichung", "Anatomie / Ebene"]
        )
        ohdr = self.overview_table.horizontalHeader()
        ohdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        ohdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        for col in range(2, 6):
            ohdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        self.overview_table.verticalHeader().setVisible(False)
        for row_idx, cls in enumerate(RSNA_CLASSES):
            info = CLASS_PLAIN_INFO[cls]
            self.overview_table.setItem(row_idx, 0, QTableWidgetItem(info["de_name"]))
            self.overview_table.setItem(row_idx, 1, QTableWidgetItem(cls))
            self.overview_table.setItem(row_idx, 2, QTableWidgetItem("n/a"))
            self.overview_table.setItem(row_idx, 3, QTableWidgetItem("n/a"))
            self.overview_table.setItem(row_idx, 4, QTableWidgetItem("n/a"))
            self.overview_table.setItem(row_idx, 5, QTableWidgetItem(f"{info['region']} ({info['plane']})"))
        self.overview_table.cellClicked.connect(self._on_overview_row_clicked)
        l_ov.addWidget(self.overview_table, 1)

        self.overview_detail_lbl = QLabel("Klassenbeschreibung: Struktur waehlen.")
        self.overview_detail_lbl.setWordWrap(True)
        self.overview_detail_lbl.setStyleSheet(
            f"background-color: {PALETTE['panel_alt']}; border: 1px solid {PALETTE['border']}; padding: 6px;"
        )
        l_ov.addWidget(self.overview_detail_lbl)

        self.anatomy_ref_lbl = QLabel(
            "Anatomische Orientierung:\n"
            "- Sagittal: seitlich (Vorne/Hinten) — Kreuzbaender, Meniskushoerner, Erguss\n"
            "- Coronal: frontal (Innen/Aussen) — Innenband (MCL), Knochenmarkoedem\n"
            "- Axial: Querschnitt (Kniescheibe/Kniekehle) — Kniescheibengelenk, Baker-Zyste"
        )
        self.anatomy_ref_lbl.setWordWrap(True)
        self.anatomy_ref_lbl.setStyleSheet(f"color: {PALETTE['muted']}; font-size: 11px;")
        l_ov.addWidget(self.anatomy_ref_lbl)

        self.btn_export_pdf = QPushButton("Als PDF exportieren")
        self.btn_export_pdf.setObjectName("primaryBtn")
        self.btn_export_pdf.clicked.connect(self._choose_and_export_overview_pdf)
        l_ov.addWidget(self.btn_export_pdf)

        self.dock_overview.setWidget(w_ov)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_overview)

        # Right Dock 1 (Expert Mode): 12-Class Raw Scores
        self.dock_scores = QDockWidget("12-Klassen Modellscores (Rohwerte)", self)
        self.dock_scores.setObjectName("dockScores")
        self.dock_scores.setMinimumWidth(470)
        self.dock_scores.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        w_scores = QWidget()
        l_scores = QVBoxLayout(w_scores)
        l_scores.setContentsMargins(4, 4, 4, 4)
        self.scores_table = QTableWidget(len(RSNA_CLASSES), 5)
        self.scores_table.setWordWrap(False)
        self.scores_table.setHorizontalHeaderLabels(
            ["Klasse", "ResNet18 Logit", "ResNet18 Sig", "Raptor Logit", "Raptor Sig"]
        )
        hdr = self.scores_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for col in range(1, 5):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        self.scores_table.verticalHeader().setVisible(False)
        for row_idx, cls in enumerate(RSNA_CLASSES):
            self.scores_table.setItem(row_idx, 0, QTableWidgetItem(cls))
            for col in range(1, 5):
                self.scores_table.setItem(row_idx, col, QTableWidgetItem("n/a"))
        self.scores_table.cellClicked.connect(self._on_scores_row_clicked)
        l_scores.addWidget(self.scores_table)
        self.dock_scores.setWidget(w_scores)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_scores)

        # Right Dock 2: XAI Overlay, Mode & Colorbar
        self.dock_xai = QDockWidget("Explainable AI (Occlusion / Grad-CAM)", self)
        self.dock_xai.setObjectName("dockXai")
        self.dock_xai.setMinimumWidth(470)
        w_xai = QWidget()
        l_xai = QFormLayout(w_xai)
        l_xai.setContentsMargins(6, 6, 6, 6)

        self.xai_class_combo = QComboBox()
        self.xai_class_combo.addItems(list(RSNA_CLASSES))
        self.xai_class_combo.currentTextChanged.connect(self._on_class_selected)
        l_xai.addRow("Zielklasse:", self.xai_class_combo)

        self.xai_method_combo = QComboBox()
        self.xai_method_combo.addItems(["Occlusion", "Grad-CAM"])
        self.xai_method_combo.currentTextChanged.connect(self._update_overlay_selection)
        l_xai.addRow("Methode:", self.xai_method_combo)

        self.xai_model_combo = QComboBox()
        self.xai_model_combo.addItems(["rsna_resnet18", "raptor_coatnet"])
        self.xai_model_combo.currentTextChanged.connect(self._update_overlay_selection)
        l_xai.addRow("XAI-Modell:", self.xai_model_combo)

        self.xai_display_mode = QComboBox()
        self.xai_display_mode.addItems(["Overlay", "Heatmap", "Originalbild"])
        self.xai_display_mode.currentTextChanged.connect(self._update_overlay_selection)
        l_xai.addRow("Darstellung:", self.xai_display_mode)

        self.gradcam_chk = QCheckBox("PyTorch Grad-CAM berechnen")
        l_xai.addRow("Referenz:", self.gradcam_chk)

        self.alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(45)
        self.alpha_slider.valueChanged.connect(self._update_overlay_selection)
        l_xai.addRow("Transparenz:", self.alpha_slider)

        self.colorbar = ColorbarWidget()
        l_xai.addRow("Farbskala:", self.colorbar)

        self.overlay_status_lbl = QLabel("Kein Overlay geladen")
        self.overlay_status_lbl.setWordWrap(True)
        self.overlay_status_lbl.setStyleSheet(f"color: {PALETTE['steel']};")
        l_xai.addRow("Geometrie:", self.overlay_status_lbl)

        self.dock_xai.setWidget(w_xai)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_xai)

        # Bottom Dock: Collapsed by default
        self.dock_log = QDockWidget("Validierungsprotokoll (ohne PHI)", self)
        self.dock_log.setObjectName("dockLog")
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.dock_log.setWidget(self.log_text)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_log)
        self.dock_log.setVisible(False)
        self.btn_toggle_log.toggled.connect(self.dock_log.setVisible)
        self.dock_log.visibilityChanged.connect(self._sync_log_button)

    def _apply_ui_mode(self, mode_name: str) -> None:
        is_expert = mode_name == "Expertenmodus"
        self.dock_overview.setVisible(not is_expert)
        self.dock_scores.setVisible(is_expert)
        self.contact_tabs.setEnabled(is_expert)

    def _on_overview_row_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(RSNA_CLASSES):
            cls = RSNA_CLASSES[row]
            self.xai_class_combo.setCurrentText(cls)

    def _on_scores_row_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(RSNA_CLASSES):
            self.xai_class_combo.setCurrentText(RSNA_CLASSES[row])

    def _on_class_selected(self, cls: str) -> None:
        if cls in CLASS_PLAIN_INFO:
            info = CLASS_PLAIN_INFO[cls]
            self.overview_detail_lbl.setText(
                f"{info['de_name']} ({cls}) — {info['region']} | Empfohlene Ebene: {info['plane']}\n{info['explanation']}"
            )
        self._jump_to_verified_heatmap_slice(cls)
        self._update_overlay_selection()

    def _jump_to_verified_heatmap_slice(self, cls: str) -> None:
        if not self._xai_report:
            return
        method = self.xai_method_combo.currentText()
        model_id = self.xai_model_combo.currentText()
        entries = (
            self._xai_report.get("occlusion", {}).get(model_id, {}).get("overlays", [])
            if method == "Occlusion"
            else (self._xai_report.get("gradcam") or {}).get(model_id, {}).get("overlays", [])
        )
        match = next((e for e in entries if e.get("class") == cls), None)
        if not match:
            return
        s_key = match.get("series_key")
        sop_h = match.get("sop_hash")
        plane = match.get("plane")
        if not s_key or not sop_h:
            return
        vp_map = {"Sagittal": self.vp_sag, "Coronal": self.vp_cor, "Axial": self.vp_ax}
        target_vp = vp_map.get(plane)
        if target_vp is not None:
            target_vp.jump_to_series_and_slice(s_key, sop_h)

    def _sync_log_button(self, visible: bool) -> None:
        self.btn_toggle_log.blockSignals(True)
        self.btn_toggle_log.setChecked(visible)
        self.btn_toggle_log.blockSignals(False)

    def _build_status_bar(self) -> None:
        sb = QStatusBar()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(220)
        self.status_lbl = QLabel("Bereit (lokal, keine Cloud)")
        sb.addWidget(self.status_lbl, 1)
        sb.addPermanentWidget(self.progress_bar)
        self.setStatusBar(sb)

    def toggle_viewport_maximize(self, target_vp: PlaneViewportWidget) -> None:
        vps = (self.vp_sag, self.vp_cor, self.vp_ax)
        if self._maximized_vp is target_vp:
            self._maximized_vp = None
            for vp in vps:
                vp.setVisible(True)
                vp.fit_to_window()
        else:
            self._maximized_vp = target_vp
            for vp in vps:
                vp.setVisible(vp is target_vp)
            target_vp.fit_to_window()

    def _save_layout_settings(self) -> None:
        if not self._settings:
            return
        self._settings.setValue("geometry", self.saveGeometry())
        self._settings.setValue("windowState", self.saveState())
        self._settings.setValue("mprSplitter", self.mpr_splitter.saveState())
        self._settings.setValue("displayMode", self.xai_display_mode.currentText())
        self._settings.setValue("alpha", self.alpha_slider.value())

    def _restore_layout_settings(self) -> None:
        if not self._settings:
            return
        geom = self._settings.value("geometry")
        if isinstance(geom, QByteArray):
            self.restoreGeometry(geom)
        state = self._settings.value("windowState")
        if isinstance(state, QByteArray):
            self.restoreState(state)
        spl = self._settings.value("mprSplitter")
        if isinstance(spl, QByteArray):
            self.mpr_splitter.restoreState(spl)
        dm = self._settings.value("displayMode")
        if isinstance(dm, str) and dm in ("Overlay", "Heatmap", "Originalbild"):
            self.xai_display_mode.setCurrentText(dm)
        alpha = self._settings.value("alpha")
        if alpha is not None:
            self.alpha_slider.setValue(int(alpha))
        self.dock_log.setVisible(False)

    def reset_layout(self) -> None:
        if self._settings:
            self._settings.clear()
        self._maximized_vp = None
        for vp in (self.vp_sag, self.vp_cor, self.vp_ax):
            vp.setVisible(True)
            vp.fit_to_window()
        self.mpr_splitter.setSizes([1, 1, 1])
        self._apply_ui_mode(self.ui_mode_combo.currentText())
        self.dock_xai.setVisible(True)
        self.dock_log.setVisible(False)

    def closeEvent(self, event: Any) -> None:
        self._save_layout_settings()
        super().closeEvent(event)

    def _append_log(self, msg: str) -> None:
        self.log_text.appendPlainText(msg)

    def _choose_dicom_dir(self) -> None:
        default_dicom = Path("data/dicom")
        start = str(default_dicom) if default_dicom.is_dir() else str(Path.cwd())
        chosen = QFileDialog.getExistingDirectory(self, "DICOM-Studienordner waehlen", start)
        if chosen:
            self.load_dicom_directory(Path(chosen))

    def _reload_current_dicom(self) -> None:
        if self._dicom_dir is not None and self._dicom_dir.is_dir():
            self.load_dicom_directory(self._dicom_dir)

    def load_dicom_directory(self, dicom_dir: Path) -> None:
        info = load_dicom_series_for_viewer(
            dicom_dir,
            include_excluded=self.chk_include_excluded.isChecked(),
        )
        self._dicom_dir = dicom_dir
        series = info["series"]
        self.vp_sag.set_series_choices(series, "Sagittal")
        self.vp_cor.set_series_choices(series, "Coronal")
        self.vp_ax.set_series_choices(series, "Axial")
        self._append_log(
            f"DICOM geladen: {len(series)} MR-Serien "
            f"({info['excluded_count']} Localizer/SWIFT ausgeblendet, ohne PHI)."
        )
        self.status_lbl.setText(
            f"DICOM bereit ({len(series)} Serien, {info['excluded_count']} ausgeblendet)"
        )
        self._update_overlay_selection()

    def _load_existing_json(self) -> None:
        start = str(self._out_dir) if self._out_dir.is_dir() else str(Path.cwd())
        path_str, _ = QFileDialog.getOpenFileName(self, "Benchmark- oder XAI-JSON laden", start, "JSON (*.json)")
        if path_str:
            self.load_results_json(Path(path_str))

    def load_results_json(self, json_path: Path) -> None:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if "table" in data and "occlusion" not in data:
            self.apply_benchmark_report(data)
        elif "occlusion" in data and "sensitivity" in data:
            self.apply_xai_report(data)
        else:
            raise ValueError("Unbekanntes Ergebnisformat")

    def apply_benchmark_report(self, report: Dict[str, Any]) -> None:
        self._benchmark_report = report
        for row_idx, row in enumerate(report.get("table", [])):
            cls = row.get("class", RSNA_CLASSES[row_idx])
            r18_s = row.get("rsna_resnet18_sigmoid")
            rap_s = row.get("raptor_coatnet_sigmoid")
            vals = [
                cls,
                self._fmt(row.get("rsna_resnet18_raw_logit")),
                self._fmt(r18_s),
                self._fmt(row.get("raptor_coatnet_raw_logit")),
                self._fmt(rap_s),
            ]
            for col, txt in enumerate(vals):
                self.scores_table.setItem(row_idx, col, QTableWidgetItem(txt))

            self.overview_table.setItem(row_idx, 2, QTableWidgetItem(self._fmt(r18_s)))
            self.overview_table.setItem(row_idx, 3, QTableWidgetItem(self._fmt(rap_s)))
            self.overview_table.setItem(row_idx, 4, QTableWidgetItem(self._describe_divergence(r18_s, rap_s)))
        self._refresh_understand_tab_from_report(report)
        self._append_log(f"Modellscores aktualisiert (run_id={report.get('run_id')}).")

    def _format_deterministic_classes_lines(self, report: Dict[str, Any]) -> List[str]:
        lines = ["Deterministische 12-Klassen-Rohscores (aus JSON-Daten):"]
        for row in report.get("table", []):
            cls = row.get("class", "")
            info = CLASS_PLAIN_INFO.get(cls, {})
            r18_s = self._fmt(row.get("rsna_resnet18_sigmoid"))
            rap_s = self._fmt(row.get("raptor_coatnet_sigmoid"))
            div = self._describe_divergence(row.get("rsna_resnet18_sigmoid"), row.get("raptor_coatnet_sigmoid"))
            lines.append(
                f"- {info.get('de_name', cls)} [{cls}]: ResNet18={r18_s}, Raptor={rap_s} ({div}) — {info.get('explanation', '')}"
            )
        return lines

    def _refresh_understand_tab_from_report(self, report: Dict[str, Any]) -> None:
        lines = [
            "=== Strukturierte Ergebnisuebersicht (deterministisch aus JSON) ===",
            "Hinweis: Experimentelle Sigmoid-Rohwerte zweier Forschungsmodelle — keine Wahrscheinlichkeiten, keine Diagnose.",
            "",
            *self._format_deterministic_classes_lines(report),
        ]
        self.understand_text.setPlainText("\n".join(lines))

    def _start_llm_explanation(self) -> None:
        active_report = self._xai_report if (self._xai_report and self._xai_report.get("table")) else self._benchmark_report
        if not active_report or not active_report.get("table"):
            QMessageBox.information(self, "Keine Scores", "Bitte zuerst eine Analyse ausfuehren oder ein Ergebnis laden.")
            return
        if self._llm_thread is not None:
            return
        self.btn_llm_explain.setEnabled(False)
        self.status_lbl.setText("Erstelle lokale Qwen3.5-9B Zusammenfassung (nur JSON-Zahlen)...")
        self._llm_thread = QThread(self)
        self._llm_worker = LlmExplainWorker(active_report, cache_dir=self._out_dir / "cache")
        self._llm_worker.moveToThread(self._llm_thread)
        self._llm_thread.started.connect(self._llm_worker.run)
        self._llm_worker.finished.connect(self._on_llm_finished)
        self._llm_worker.failed.connect(self._on_llm_failed)
        self._llm_worker.finished.connect(self._cleanup_llm_worker)
        self._llm_worker.failed.connect(self._cleanup_llm_worker)
        self._llm_thread.start()

    def _on_llm_finished(self, parsed: Dict[str, Any]) -> None:
        self._last_llm_summary = parsed
        active_report = self._xai_report if (self._xai_report and self._xai_report.get("table")) else self._benchmark_report or {}
        src_label = (
            "Deterministischer Ersatztext"
            if parsed.get("source") == "deterministic_fallback"
            else ("Qwen3.5-9B Q4_K_M (Cache)" if parsed.get("cache_hit") else "Qwen3.5-9B Q4_K_M")
        )
        lines = [
            f"=== Kurzzusammenfassung ({src_label}) ===",
            "",
            f"Zusammenfassung:\n{parsed.get('zusammenfassung', '')}",
            "",
            f"Modellabweichungen:\n{parsed.get('modellabweichungen', '')}",
            "",
            f"Technische Einschraenkungen:\n{parsed.get('einschraenkungen', '')}",
            "",
            *self._format_deterministic_classes_lines(active_report),
        ]
        self.understand_text.setPlainText("\n".join(lines))
        self.status_lbl.setText(f"Erlaeuterung bereit ({src_label})")

    def _on_llm_failed(self, err: str) -> None:
        self._append_log(f"LLM-Erlaeuterung fehlgeschlagen: {err}")
        self.status_lbl.setText(f"LLM-Fehler: {err}")

    def _cleanup_llm_worker(self) -> None:
        if self._llm_thread is not None:
            self._llm_thread.quit()
            self._llm_thread.wait(2000)
            self._llm_thread.deleteLater()
            self._llm_thread = None
        self._llm_worker = None
        self.btn_llm_explain.setEnabled(True)

    @staticmethod
    def _describe_divergence(r18_sig: Optional[float], rap_sig: Optional[float]) -> str:
        if r18_sig is None or rap_sig is None:
            return "nur 1 Modell"
        diff = abs(float(r18_sig) - float(rap_sig))
        if diff < 0.15:
            return f"aehnlich (Δ={diff:.2f})"
        if diff < 0.35:
            return f"leichte Abweichung (Δ={diff:.2f})"
        return f"deutliche Abweichung (Δ={diff:.2f})"

    def apply_xai_report(self, report: Dict[str, Any]) -> None:
        self._xai_report = report
        if report.get("table"):
            self.apply_benchmark_report(report)
        for key, lbl in self.contact_labels.items():
            p_str = report.get("contact_sheets", {}).get(key)
            if p_str and Path(p_str).is_file():
                lbl.setPixmap(QPixmap(p_str))
            else:
                lbl.setText(f"Nicht vorhanden: {key}")
        self._append_log(format_xai_markdown(report))
        self._jump_to_verified_heatmap_slice(self.xai_class_combo.currentText())
        self._update_overlay_selection()

    @staticmethod
    def _fmt(v: Optional[float]) -> str:
        return "n/a" if v is None else f"{v:+.4f}"

    def _update_overlay_selection(self) -> None:
        display_mode = self.xai_display_mode.currentText()
        if display_mode == "Originalbild":
            for vp in (self.vp_sag, self.vp_cor, self.vp_ax):
                vp.set_overlay("Originalbild", None, 0.0)
            self.overlay_status_lbl.setText("Originalbild-Modus aktiv")
            return

        if not self._xai_report:
            for vp in (self.vp_sag, self.vp_cor, self.vp_ax):
                vp.set_overlay("Originalbild", None, 0.0)
            self.overlay_status_lbl.setText("Kein XAI-Bericht geladen")
            return

        cls = self.xai_class_combo.currentText()
        method = self.xai_method_combo.currentText()
        model_id = self.xai_model_combo.currentText()
        alpha = self.alpha_slider.value() / 100.0

        entries = (
            self._xai_report.get("occlusion", {}).get(model_id, {}).get("overlays", [])
            if method == "Occlusion"
            else (self._xai_report.get("gradcam") or {}).get(model_id, {}).get("overlays", [])
        )
        cls_entries = [e for e in entries if e.get("class") == cls]
        if not cls_entries:
            for vp in (self.vp_sag, self.vp_cor, self.vp_ax):
                vp.set_overlay("Originalbild", None, 0.0)
            self.overlay_status_lbl.setText(f"Kein {method}-Overlay fuer {model_id}/{cls}")
            return

        applied = 0
        reasons = []
        for vp in (self.vp_sag, self.vp_cor, self.vp_ax):
            meta = vp.current_slice_meta()
            if meta is None:
                vp.set_overlay("Originalbild", None, 0.0)
                continue
            matched = None
            last_reason = ""
            for cand in cls_entries:
                ok, reason = verify_overlay_geometry(cand, meta)
                if ok:
                    matched = cand
                    break
                last_reason = reason
            if matched is not None:
                ov_file = Path(matched.get("raw_heatmap_path") or matched["path"])
                vp.set_overlay(display_mode, ov_file, alpha)
                applied += 1
            else:
                vp.set_overlay("Originalbild", None, 0.0)
                reasons.append(f"{vp.plane_title}: {last_reason}")

        if applied > 0:
            self.overlay_status_lbl.setText(
                f"{display_mode} verifiziert ({applied} Ansicht(en)) — {HEATMAP_DISCLAIMER}"
            )
        else:
            self.overlay_status_lbl.setText("Overlay gesperrt: " + "; ".join(reasons or ["kein Bild geladen"]))

    def _start_worker(self, mode: str) -> None:
        if self._dicom_dir is None:
            QMessageBox.warning(self, "DICOM fehlt", "Bitte zuerst einen lokalen DICOM-Ordner laden.")
            return
        if self._thread is not None:
            return
        self._thread = QThread(self)
        self._worker = AnalysisWorker(
            mode=mode,
            dicom_dir=self._dicom_dir,
            out_dir=self._out_dir,
            provider=self.provider_combo.currentText(),
            model_selection=self.model_combo.currentText(),
            target_classes=[self.xai_class_combo.currentText()],
            include_gradcam=self.gradcam_chk.isChecked(),
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.finished.connect(self._cleanup_worker)
        self._worker.failed.connect(self._cleanup_worker)

        self.btn_run_analysis.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self._thread.start()

    def _cancel_worker(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.status_lbl.setText("Abbruch angefordert...")

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.status_lbl.setText(msg)

    def _on_worker_finished(self, payload: Dict[str, Any]) -> None:
        if payload.get("benchmark"):
            self.apply_benchmark_report(payload["benchmark"])
        if payload.get("xai"):
            self.apply_xai_report(payload["xai"])
        hit_txt = " (Cache-Treffer)" if payload.get("cache_hit") else ""
        self.status_lbl.setText(f"Analyse abgeschlossen{hit_txt}")

    def _on_worker_failed(self, err: str) -> None:
        self._append_log(f"Fehler/Abbruch: {err}")
        self.status_lbl.setText("Fehlgeschlagen / Abgebrochen")

    def _cleanup_worker(self) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
            self._thread.deleteLater()
            self._thread = None
        self._worker = None
        self.btn_run_analysis.setEnabled(True)
        self.btn_cancel.setEnabled(False)

    def _choose_and_export_overview_pdf(self) -> None:
        start = str(self._out_dir / "untersuchungsuebersicht.pdf") if self._out_dir.is_dir() else "untersuchungsuebersicht.pdf"
        path_str, _ = QFileDialog.getSaveFileName(self, "Untersuchungsuebersicht als PDF exportieren", start, "PDF (*.pdf)")
        if not path_str:
            return
        out = self.export_overview_pdf(Path(path_str))
        self._append_log(f"PDF-Uebersicht exportiert: {out}")
        self.status_lbl.setText("PDF-Uebersicht exportiert")

    def build_overview_pdf_html(self) -> str:
        """Builds A4-landscape HTML for the layperson overview using existing formatted data."""
        active_report = self._xai_report if (self._xai_report and self._xai_report.get("table")) else self._benchmark_report
        rows_by_cls: Dict[str, Dict[str, Any]] = {}
        if active_report:
            for row in active_report.get("table", []):
                rows_by_cls[str(row.get("class", ""))] = row

        table_rows_html: List[str] = []
        for cls in RSNA_CLASSES:
            info = CLASS_PLAIN_INFO[cls]
            row = rows_by_cls.get(cls, {})
            r18_s = row.get("rsna_resnet18_sigmoid")
            rap_s = row.get("raptor_coatnet_sigmoid")
            div_txt = self._describe_divergence(r18_s, rap_s) if active_report else "n/a"
            table_rows_html.append(
                "<tr>"
                f"<td><b>{html.escape(info['de_name'])}</b></td>"
                f"<td>{html.escape(cls)}</td>"
                f"<td>{html.escape(self._fmt(r18_s))}</td>"
                f"<td>{html.escape(self._fmt(rap_s))}</td>"
                f"<td>{html.escape(div_txt)}</td>"
                f"<td>{html.escape(info['region'])} ({html.escape(info['plane'])})</td>"
                f"<td>{html.escape(info['explanation'])}</td>"
                "</tr>"
            )

        study_meta_html = ""
        if active_report and active_report.get("series_filter"):
            sf = active_report["series_filter"]
            study_meta_html = (
                f"<p><b>Untersuchungsdaten (ohne PHI):</b> "
                f"{html.escape(str(sf.get('original_series_count', 'n/a')))} Original-MR-Serien, "
                f"{html.escape(str(sf.get('staged_instances', 'n/a')))} Schichten, "
                f"run_id={html.escape(str(active_report.get('run_id', 'n/a')))}</p>"
            )

        llm_html = ""
        if self._last_llm_summary:
            llm_html = (
                "<div class='box'>"
                "<h3>Verstaendliche Zusammenfassung</h3>"
                f"<p><b>Zusammenfassung:</b> {html.escape(str(self._last_llm_summary.get('zusammenfassung', '')))}</p>"
                f"<p><b>Modellabweichungen:</b> {html.escape(str(self._last_llm_summary.get('modellabweichungen', '')))}</p>"
                f"<p><b>Einschraenkungen:</b> {html.escape(str(self._last_llm_summary.get('einschraenkungen', '')))}</p>"
                "</div>"
            )

        thumbs_html = ""
        thumb_cells: List[str] = []
        for vp in (self.vp_sag, self.vp_cor, self.vp_ax):
            pm = vp.canvas._pixmap
            if pm is not None and not pm.isNull():
                from PySide6.QtCore import QBuffer, QIODevice

                qbuf = QBuffer()
                qbuf.open(QIODevice.OpenModeFlag.WriteOnly)
                pm.scaled(180, 180, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation).save(qbuf, "PNG")
                b64 = base64.b64encode(bytes(qbuf.data())).decode("ascii")
                thumb_cells.append(
                    f"<td style='text-align:center; border:1px solid #999; padding:4px;'>"
                    f"<div><b>{html.escape(vp.title_lbl.text())} ({html.escape(vp.slice_lbl.text())})</b></div>"
                    f"<img src='data:image/png;base64,{b64}' width='160'/>"
                    f"</td>"
                )
        if thumb_cells:
            thumbs_html = (
                "<h3>Ausgewaehlte MRT-Ansichten (Ergaenzung)</h3>"
                f"<table style='width:100%; border-collapse:collapse;'><tr>{''.join(thumb_cells)}</tr></table>"
            )

        orient_items = "".join(
            f"<li><b>{html.escape(pl)}:</b> {html.escape(txt)}</li>"
            for pl, txt in PLANE_ORIENTATION_GUIDE.items()
        )

        return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
body {{ font-family: "Segoe UI", sans-serif; font-size: 9pt; color: #111; }}
h2 {{ margin: 0 0 4px 0; color: #252930; }}
h3 {{ margin: 10px 0 4px 0; color: #252930; }}
.warn {{ border: 1px solid #C99555; background: #FFF8EE; padding: 6px; margin: 6px 0; font-size: 8.5pt; }}
.box {{ border: 1px solid #888; padding: 6px; margin: 6px 0; }}
table.scores {{ width: 100%; border-collapse: collapse; margin-top: 6px; table-layout: fixed; }}
table.scores th, table.scores td {{ border: 1px solid #666; padding: 4px; vertical-align: top; word-wrap: break-word; white-space: normal; font-size: 8pt; }}
table.scores thead th {{ background: #252930; color: #F3F4F6; text-align: left; }}
</style></head><body>
<h2>MRT-Lab AI — Laienfreundliche Untersuchungsuebersicht</h2>
<div class="warn"><b>Einschraenkungen:</b> {html.escape(DISCLAIMER)} | {html.escape(HEATMAP_DISCLAIMER)}</div>
{study_meta_html}
{llm_html}
<table class="scores">
<thead>
<tr>
  <th style="width:14%;">Struktur (Deutsch)</th>
  <th style="width:10%;">Modellklasse</th>
  <th style="width:8%;">ResNet18</th>
  <th style="width:8%;">Raptor</th>
  <th style="width:14%;">Modellabweichung</th>
  <th style="width:16%;">Anatomie / Ebene</th>
  <th style="width:30%;">Klassenbeschreibung</th>
</tr>
</thead>
<tbody>
{''.join(table_rows_html)}
</tbody>
</table>
<h3>Anatomische Orientierungshinweise</h3>
<ul>{orient_items}</ul>
{thumbs_html}
</body></html>"""

    def export_overview_pdf(self, pdf_path: Path) -> Path:
        """Exports the layperson overview as an A4-landscape PDF using Qt QPrinter & QTextDocument."""
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        printer = QPrinter(QPrinter.PrinterMode.HighResolution)
        printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
        printer.setOutputFileName(str(pdf_path))
        printer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        printer.setPageOrientation(QPageLayout.Orientation.Landscape)

        doc = QTextDocument()
        doc.setHtml(self.build_overview_pdf_html())
        doc.setPageSize(printer.pageRect(QPrinter.Unit.Point).size())
        doc.print_(printer)
        return pdf_path

    def _export_results(self) -> None:
        if not self._benchmark_report and not self._xai_report:
            QMessageBox.information(self, "Kein Ergebnis", "Keine geladenen Ergebnisse zum Export vorhanden.")
            return
        dest = QFileDialog.getExistingDirectory(self, "Export-Zielordner waehlen", str(self._out_dir))
        if not dest:
            return
        exported = self.export_loaded_results(Path(dest))
        self._append_log(f"Lokal exportiert: {exported}")

    def export_loaded_results(self, dest_dir: Path) -> List[str]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        written: List[str] = []
        if self._benchmark_report:
            rid = self._benchmark_report["run_id"]
            p_json = dest_dir / f"benchmark_{rid}.json"
            p_md = dest_dir / f"benchmark_{rid}.md"
            p_json.write_text(json.dumps(self._benchmark_report, indent=2), encoding="utf-8")
            p_md.write_text(format_benchmark_markdown(self._benchmark_report), encoding="utf-8")
            written.extend([str(p_json), str(p_md)])
        if self._xai_report:
            rid = self._xai_report["run_id"]
            p_json = dest_dir / f"xai_{rid}.json"
            p_md = dest_dir / f"xai_{rid}.md"
            p_json.write_text(json.dumps(self._xai_report, indent=2), encoding="utf-8")
            p_md.write_text(format_xai_markdown(self._xai_report), encoding="utf-8")
            written.extend([str(p_json), str(p_md)])
        return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    app = QApplication(list(argv) if argv is not None else sys.argv)
    win = MrtLabMainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
