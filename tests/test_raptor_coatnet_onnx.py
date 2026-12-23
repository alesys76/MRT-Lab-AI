import tempfile
import unittest
from pathlib import Path

import numpy as np

from mrtlab.adapters.raptor_coatnet import (
    EXPECTED_SHA256,
    IMG_SIZE,
    K_EVAL,
    MAXS,
    MODEL_RES,
    RSNA_CLASSES,
    build_eval_windows,
    load_verified_raptor_model,
)
from mrtlab.adapters.raptor_coatnet_onnx import (
    create_onnx_session,
    export_raptor_coatnet_onnx,
    run_onnx_session,
)

CKPT_PATH = Path(__file__).resolve().parents[1] / "models" / "raptor_ft_coatnet_v4_full.pt"
ONNX_PATH = Path(__file__).resolve().parents[1] / "models" / "raptor_coatnet_fp32_opset17.onnx"


class RaptorCoatnetOnnxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not CKPT_PATH.is_file():
            raise unittest.SkipTest("models/raptor_ft_coatnet_v4_full.pt not present")
        cls.export_info = export_raptor_coatnet_onnx(CKPT_PATH, ONNX_PATH, opset_version=17)

    def test_onnx_export_metadata_and_static_shapes(self):
        self.assertEqual(self.export_info["checkpoint_sha256"], EXPECTED_SHA256)
        self.assertEqual(self.export_info["opset_version"], 17)
        self.assertEqual(self.export_info["dtype"], "float32")
        self.assertEqual(
            self.export_info["static_shapes"]["windows"],
            [1, K_EVAL, 3, MODEL_RES, MODEL_RES],
        )
        self.assertTrue(ONNX_PATH.is_file())

    def test_parity_pytorch_cpu_onnx_cpu_and_directml(self):
        import onnxruntime as ort
        import torch

        pt_model, _ = load_verified_raptor_model(CKPT_PATH)
        cpu_sess = create_onnx_session(ONNX_PATH, "CPUExecutionProvider")
        has_dml = "DmlExecutionProvider" in ort.get_available_providers()

        rng = np.random.default_rng(7)
        vol_full = rng.integers(10, 240, size=(MAXS, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        vol_no_cor2 = vol_full.copy()
        vol_no_cor2[44:52] = 0

        configs = [
            ("missing_coronal_2", build_eval_windows(vol_no_cor2)[0]),
            ("full_5_slots", build_eval_windows(vol_full)[0]),
        ]

        with tempfile.TemporaryDirectory() as prof_tmp:
            dml_sess = (
                create_onnx_session(
                    ONNX_PATH,
                    "DmlExecutionProvider",
                    profile_dir=Path(prof_tmp),
                    allow_cpu_fallback=True,
                )
                if has_dml
                else None
            )
            for idx, (name, windows) in enumerate(configs):
                with torch.no_grad():
                    pt_logits = pt_model(torch.from_numpy(windows)).squeeze(0).numpy()

                cpu_res = run_onnx_session(
                    cpu_sess, windows, "onnx_cpu", self.export_info["onnx_sha256"]
                )
                cpu_logits = np.array(
                    [cpu_res["scores"]["raw_logits"][c] for c in RSNA_CLASSES],
                    dtype=np.float32,
                )
                abs_pt_cpu = float(np.max(np.abs(pt_logits - cpu_logits)))
                self.assertLess(abs_pt_cpu, 1e-4, f"{name} PyTorch vs ONNX CPU abs={abs_pt_cpu}")

                if dml_sess is not None:
                    collect = idx == len(configs) - 1
                    dml_res = run_onnx_session(
                        dml_sess,
                        windows,
                        "onnx_directml",
                        self.export_info["onnx_sha256"],
                        collect_profile=collect,
                    )
                    dml_logits = np.array(
                        [dml_res["scores"]["raw_logits"][c] for c in RSNA_CLASSES],
                        dtype=np.float32,
                    )
                    abs_pt_dml = float(np.max(np.abs(pt_logits - dml_logits)))
                    abs_cpu_dml = float(np.max(np.abs(cpu_logits - dml_logits)))
                    self.assertLess(abs_pt_dml, 5e-3, f"{name} PyTorch vs DML abs={abs_pt_dml}")
                    self.assertLess(abs_cpu_dml, 5e-3, f"{name} ONNX CPU vs DML abs={abs_cpu_dml}")
                    if collect:
                        self.assertTrue(dml_res["profile"]["gpu_node_observed"])
            del dml_sess
