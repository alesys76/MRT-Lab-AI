import tempfile
import unittest
from pathlib import Path

from mrtlab.adapters.raptor_coatnet import RSNA_CLASSES
from mrtlab.benchmark import format_benchmark_markdown, run_dual_model_benchmark
from tests.test_rsna_resnet18_adapter import _write_synthetic_mr_dicom

RESNET_ONNX = Path(__file__).resolve().parents[1] / "models" / "rsna_resnet18_fp32_opset17.onnx"
RAPTOR_ONNX = Path(__file__).resolve().parents[1] / "models" / "raptor_coatnet_fp32_opset17.onnx"


def _create_synthetic_study_with_swift_and_localizer(root: Path) -> None:
    from pydicom.uid import generate_uid

    study_uid = generate_uid()
    series_specs = [
        (1, "LOCALIZER 3-PLANE", [0, 1, 0, 0, 0, -1], 2),
        (2, "SAG PD FS", [0, 1, 0, 0, 0, -1], 4),
        (3, "SAG T1", [0, 1, 0, 0, 0, -1], 4),
        (4, "COR PD FS", [1, 0, 0, 0, 0, -1], 4),
        (5, "AX PD FS", [1, 0, 0, 0, 1, 0], 4),
        (6, "SWIFT 3D ISO", [0, 1, 0, 0, 0, -1], 4),
    ]
    for s_num, desc, iop, n_slices in series_specs:
        s_uid = generate_uid()
        for idx in range(n_slices):
            _write_synthetic_mr_dicom(
                root / f"s{s_num}_{idx}.dcm",
                study_uid,
                s_uid,
                generate_uid(),
                series_number=s_num,
                series_desc=desc,
                iop=iop,
                ipp=[float(idx * 3), float(idx * 3), float(idx * 3)],
                instance_number=idx + 1,
                rows=64,
                cols=64,
                pixel_val=60 + s_num * 15 + idx * 5,
            )


class DualModelBenchmarkTests(unittest.TestCase):
    def test_dual_model_benchmark_filters_swift_localizer_and_runs_directml(self):
        if not RESNET_ONNX.is_file() or not RAPTOR_ONNX.is_file():
            self.skipTest("ONNX models not present")

        import onnxruntime as ort

        provider = (
            "DmlExecutionProvider"
            if "DmlExecutionProvider" in ort.get_available_providers()
            else "CPUExecutionProvider"
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_study_with_swift_and_localizer(root)
            report = run_dual_model_benchmark(
                root,
                resnet_onnx=RESNET_ONNX,
                raptor_onnx=RAPTOR_ONNX,
                provider=provider,
            )
            md = format_benchmark_markdown(report)

            self.assertEqual(report["series_filter"]["original_series_count"], 4)
            self.assertEqual(report["series_filter"]["swift_series_skipped"], 1)
            self.assertEqual(report["series_filter"]["localizer_series_skipped"], 1)

            for m_id in ("rsna_resnet18", "raptor_coatnet"):
                self.assertEqual(report["models"][m_id]["execution_status"], "success")
                self.assertGreater(report["models"][m_id]["total_ms"], 0.0)

            self.assertIn("missing_series_slots:2", report["models"]["rsna_resnet18"]["warnings"])
            self.assertIn("missing_slot:Coronal_0", report["models"]["raptor_coatnet"]["warnings"])
            self.assertIn(
                "missing_interior_slot_zero_sampled:Coronal_0",
                report["models"]["raptor_coatnet"]["warnings"],
            )

            self.assertEqual(len(report["table"]), len(RSNA_CLASSES))
            for row in report["table"]:
                self.assertIsNotNone(row["rsna_resnet18_raw_logit"])
                self.assertIsNotNone(row["raptor_coatnet_raw_logit"])

            self.assertNotIn("NAME_TEST", md)
            self.assertNotIn(str(root), md)
