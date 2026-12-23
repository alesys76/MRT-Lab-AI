import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication, QHeaderView

from mrtlab.adapters.raptor_coatnet import RSNA_CLASSES
from mrtlab.gui import (
    CLASS_PLAIN_INFO,
    PALETTE,
    WORKSTATION_QSS,
    MrtLabMainWindow,
    verify_overlay_geometry,
)
from tests.test_benchmark import _create_synthetic_study_with_swift_and_localizer


class GuiWorkstationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_graphite_amber_theme_and_12_plain_classes(self):
        self.assertEqual(PALETTE["graphite"], "#16181C")
        self.assertEqual(PALETTE["anthracite"], "#252930")
        self.assertEqual(PALETTE["silver"], "#D1D5DB")
        self.assertEqual(PALETTE["amber"], "#C99555")
        self.assertEqual(PALETTE["steel"], "#8299B4")
        self.assertIn("border-radius: 0px", WORKSTATION_QSS)
        self.assertNotIn("linear-gradient", WORKSTATION_QSS.lower())
        for cls in RSNA_CLASSES:
            self.assertIn(cls, CLASS_PLAIN_INFO)
            self.assertTrue(CLASS_PLAIN_INFO[cls]["de_name"])
            self.assertTrue(CLASS_PLAIN_INFO[cls]["explanation"])

    def test_t08c_overview_mode_strict_slice_overlay_and_scores_population(self):
        win = MrtLabMainWindow(use_settings=False)
        try:
            # Default: Standardanalyse & Uebersichtsmodus open, Expertenmodus hidden, Protokoll collapsed
            self.assertEqual(win.analysis_mode_combo.currentText(), "Standardanalyse")
            self.assertEqual(win.analysis_mode_combo.count(), 3)
            self.assertEqual(win.ui_mode_combo.currentText(), "Uebersichtsmodus")
            self.assertTrue(win.dock_overview.isVisibleTo(win))
            self.assertFalse(win.dock_scores.isVisibleTo(win))
            self.assertFalse(win.dock_log.isVisibleTo(win))
            self.assertIn("Ergebnisse verstehen", [win.center_tabs.tabText(i) for i in range(win.center_tabs.count())])

            # Switch to Expertenmodus and back
            win.ui_mode_combo.setCurrentText("Expertenmodus")
            self.assertTrue(win.dock_scores.isVisibleTo(win))
            self.assertFalse(win.dock_overview.isVisibleTo(win))
            self.assertEqual(
                win.scores_table.horizontalHeader().sectionResizeMode(0),
                QHeaderView.ResizeMode.ResizeToContents,
            )
            win.ui_mode_combo.setCurrentText("Uebersichtsmodus")

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dicom_dir = root / "dicom"
                dicom_dir.mkdir()
                _create_synthetic_study_with_swift_and_localizer(dicom_dir)

                win.load_dicom_directory(dicom_dir)
                self.assertEqual(win.vp_sag.series_combo.count(), 4)
                self.assertTrue(win.vp_sag.current_series()["is_pd_fs"])
                self.assertEqual(win.vp_cor.current_series()["plane"], "Coronal")
                self.assertEqual(win.vp_ax.current_series()["plane"], "Axial")

                # Exact slice metadata for Sagittal slice 0 (all 3 planes are 64x64!)
                sag_series = win.vp_sag.current_series()
                target_series_key = sag_series["series_key"]
                target_sop_hash = sag_series["sop_hashes"][0]

                ov_png = root / "ov_raw.png"
                Image.new("RGB", (64, 64), (200, 100, 0)).save(ov_png)

                table_rows = [
                    {
                        "class": cls,
                        "rsna_resnet18_raw_logit": -0.5,
                        "rsna_resnet18_sigmoid": 0.3775,
                        "raptor_coatnet_raw_logit": 0.25,
                        "raptor_coatnet_sigmoid": 0.5622,
                    }
                    for cls in RSNA_CLASSES
                ]

                win.apply_xai_report(
                    {
                        "run_id": "xai-test-001",
                        "disclaimer": "MODELL-ERKLAERUNG",
                        "provider": "DmlExecutionProvider",
                        "target_classes": ["ACL"],
                        "series_filter": {"original_series_count": 4, "staged_instances": 16},
                        "table": table_rows,
                        "contact_sheets": {},
                        "sensitivity": {
                            "rsna_resnet18": {
                                "black_images": {"max_abs_logit_diff": 0.1, "mean_abs_logit_diff": 0.1, "max_abs_sigmoid_diff": 0.01, "top_delta_class": "ACL", "top_delta_logit": 0.1},
                                "gaussian_noise": {"max_abs_logit_diff": 0.1, "mean_abs_logit_diff": 0.1, "max_abs_sigmoid_diff": 0.01, "top_delta_class": "ACL", "top_delta_logit": 0.1},
                                "slice_order_reversed": {"max_abs_logit_diff": 0.1, "mean_abs_logit_diff": 0.1, "max_abs_sigmoid_diff": 0.01, "top_delta_class": "ACL", "top_delta_logit": 0.1},
                                "sequence_omission": {},
                            },
                            "raptor_coatnet": {
                                "black_images": {"max_abs_logit_diff": 0.1, "mean_abs_logit_diff": 0.1, "max_abs_sigmoid_diff": 0.01, "top_delta_class": "ACL", "top_delta_logit": 0.1},
                                "gaussian_noise": {"max_abs_logit_diff": 0.1, "mean_abs_logit_diff": 0.1, "max_abs_sigmoid_diff": 0.01, "top_delta_class": "ACL", "top_delta_logit": 0.1},
                                "slice_order_reversed": {"max_abs_logit_diff": 0.1, "mean_abs_logit_diff": 0.1, "max_abs_sigmoid_diff": 0.01, "top_delta_class": "ACL", "top_delta_logit": 0.1},
                                "sequence_omission": {},
                            },
                        },
                        "occlusion": {
                            "rsna_resnet18": {
                                "runtime_ms": 10.0,
                                "overlays": [
                                    {
                                        "class": "ACL",
                                        "plane": "Sagittal",
                                        "series_key": target_series_key,
                                        "sop_hash": target_sop_hash,
                                        "orig_shape": [64, 64],
                                        "path": str(ov_png),
                                        "raw_heatmap_path": str(ov_png),
                                    }
                                ],
                            },
                            "raptor_coatnet": {"runtime_ms": 10.0, "overlays": []},
                        },
                    }
                )

                # Scores must NOT be n/a after XAI report!
                self.assertEqual(win.scores_table.item(0, 1).text(), "-0.5000")
                self.assertEqual(win.overview_table.item(0, 2).text(), "+0.3775")
                self.assertIn("leichte Abweichung", win.overview_table.item(0, 4).text())

                # Selecting ACL jumped Sagittal to slice 0 and applied overlay ONLY to Sagittal!
                win.xai_display_mode.setCurrentText("Heatmap")
                self.assertEqual(win.vp_sag.slice_slider.value(), 0)
                self.assertEqual(win.vp_sag._overlay_path, ov_png)
                self.assertIsNone(win.vp_cor._overlay_path)
                self.assertIsNone(win.vp_ax._overlay_path)

                # Scrolling Sagittal to slice 1 must clear the slice-specific overlay
                win.vp_sag._step_slice(1)
                self.assertIsNone(win.vp_sag._overlay_path)

                # Same shape alone must NOT pass verify_overlay_geometry
                ok_bad, _ = verify_overlay_geometry(
                    {
                        "path": str(ov_png),
                        "plane": "Sagittal",
                        "series_key": target_series_key,
                        "sop_hash": target_sop_hash,
                        "orig_shape": [64, 64],
                    },
                    win.vp_cor.current_slice_meta(),
                )
                self.assertFalse(ok_bad)

                # PDF export from layperson overview panel (no re-inference, no re-LLM)
                self.assertEqual(win.btn_export_pdf.text(), "Als PDF exportieren")
                win._on_llm_finished(
                    {
                        "source": "llm",
                        "zusammenfassung": "Kurze Test-Zusammenfassung.",
                        "modellabweichungen": "Geringe Abweichung.",
                        "einschraenkungen": "Nur Forschungsscores.",
                    }
                )
                pdf_html = win.build_overview_pdf_html()
                self.assertIn("<thead>", pdf_html)
                self.assertIn("word-wrap: break-word", pdf_html)
                self.assertIn("Kurze Test-Zusammenfassung.", pdf_html)
                import html

                for cls in RSNA_CLASSES:
                    self.assertIn(html.escape(CLASS_PLAIN_INFO[cls]["de_name"]), pdf_html)
                    self.assertIn(html.escape(cls), pdf_html)
                pdf_out = root / "uebersicht.pdf"
                win.export_overview_pdf(pdf_out)
                self.assertTrue(pdf_out.is_file())
                pdf_bytes = pdf_out.read_bytes()
                self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
                self.assertGreater(len(pdf_bytes), 5000)
        finally:
            win.close()
