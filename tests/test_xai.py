import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from mrtlab.adapters.raptor_coatnet import RSNA_CLASSES
from mrtlab.xai import (
    HEATMAP_DISCLAIMER,
    format_xai_markdown,
    map_heatmap_to_original_raptor,
    map_heatmap_to_original_resnet,
    run_xai_validation,
)
from tests.test_benchmark import _create_synthetic_study_with_swift_and_localizer

RESNET_ONNX = Path(__file__).resolve().parents[1] / "models" / "rsna_resnet18_fp32_opset17.onnx"
RAPTOR_ONNX = Path(__file__).resolve().parents[1] / "models" / "raptor_coatnet_fp32_opset17.onnx"


class XaiGeometryTests(unittest.TestCase):
    def test_map_heatmap_to_original_resnet_preserves_shape_and_peak(self):
        hm = np.zeros((224, 224), dtype=np.float32)
        hm[10:40, 150:190] = 1.0
        mapped = map_heatmap_to_original_resnet(hm, (128, 128))
        self.assertEqual(mapped.shape, (128, 128))
        self.assertGreater(float(mapped[5:25, 85:110].max()), 0.5)
        self.assertAlmostEqual(float(mapped[100:, :50].max()), 0.0, places=5)

    def test_map_heatmap_to_original_raptor_maps_only_inside_crop_box(self):
        hm = np.ones((384, 384), dtype=np.float32)
        mapped = map_heatmap_to_original_raptor(hm, (100, 120), (20, 30, 60))
        self.assertEqual(mapped.shape, (100, 120))
        self.assertAlmostEqual(float(mapped[:20, :].max()), 0.0, places=5)
        self.assertAlmostEqual(float(mapped[80:, :].max()), 0.0, places=5)
        self.assertAlmostEqual(float(mapped[:, :30].max()), 0.0, places=5)
        self.assertAlmostEqual(float(mapped[:, 90:].max()), 0.0, places=5)
        self.assertGreater(float(mapped[20:80, 30:90].min()), 0.99)


class XaiPipelineTests(unittest.TestCase):
    def test_xai_validation_contact_sheets_sensitivity_and_occlusion_directml(self):
        if not RESNET_ONNX.is_file() or not RAPTOR_ONNX.is_file():
            self.skipTest("ONNX models not present")

        import onnxruntime as ort

        provider = (
            "DmlExecutionProvider"
            if "DmlExecutionProvider" in ort.get_available_providers()
            else "CPUExecutionProvider"
        )

        with tempfile.TemporaryDirectory() as tmp:
            study_dir = Path(tmp) / "study"
            out_dir = Path(tmp) / "out"
            study_dir.mkdir(parents=True, exist_ok=True)
            _create_synthetic_study_with_swift_and_localizer(study_dir)

            report = run_xai_validation(
                dicom_dir=study_dir,
                out_dir=out_dir,
                resnet_onnx=RESNET_ONNX,
                raptor_onnx=RAPTOR_ONNX,
                provider=provider,
                target_classes=["ACL", "Medial Meniscus"],
                top_k_slices=1,
                include_gradcam=False,
            )

            self.assertEqual(report["disclaimer"], HEATMAP_DISCLAIMER)
            self.assertEqual(report["target_classes"], ["ACL", "Medial Meniscus"])

            for key in ("rsna_resnet18", "raptor_coatnet_windows", "raptor_coatnet_volume"):
                p = Path(report["contact_sheets"][key])
                self.assertTrue(p.is_file(), f"Missing contact sheet: {key}")
                with Image.open(p) as im:
                    self.assertGreater(im.width, 100)
                    self.assertGreater(im.height, 100)

            for m_id in ("rsna_resnet18", "raptor_coatnet"):
                sens = report["sensitivity"][m_id]
                self.assertIn("black_images", sens)
                self.assertIn("gaussian_noise", sens)
                self.assertIn("slice_order_reversed", sens)
                self.assertGreater(len(sens["sequence_omission"]), 0)
                self.assertGreater(sens["black_images"]["max_abs_logit_diff"], 0.0)
                self.assertGreater(sens["gaussian_noise"]["max_abs_logit_diff"], 0.0)

                occ = report["occlusion"][m_id]
                self.assertEqual(len(occ["overlays"]), 2)
                for ov in occ["overlays"]:
                    ov_path = Path(ov["path"])
                    self.assertTrue(ov_path.is_file())
                    self.assertTrue(Path(ov["raw_heatmap_path"]).is_file())
                    self.assertIn(ov["plane"], ("Sagittal", "Coronal", "Axial"))
                    self.assertTrue(ov["series_key"])
                    self.assertTrue(ov["sop_hash"])
                    self.assertEqual(ov["orig_shape"], [64, 64])
            self.assertEqual(len(report["table"]), len(RSNA_CLASSES))

            md = format_xai_markdown(report)
            self.assertIn("keine Laesionsmaske", md)
            self.assertNotIn("NAME_TEST", md)
            self.assertNotIn(str(study_dir), md)
