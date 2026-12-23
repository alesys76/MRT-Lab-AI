import tempfile
import unittest
from pathlib import Path

import numpy as np

from mrtlab.adapters.rsna_resnet18 import (
    EXPECTED_SHA256,
    RSNA_CLASSES,
    _build_resnet18_mil_model,
)
from mrtlab.adapters.rsna_resnet18_onnx import (
    create_onnx_session,
    export_rsna_resnet18_onnx,
    run_onnx_session,
)

CKPT_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.pth"
ONNX_PATH = Path(__file__).resolve().parents[1] / "models" / "rsna_resnet18_fp32_opset17.onnx"


class RsnaResnet18OnnxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not CKPT_PATH.is_file():
            raise unittest.SkipTest("models/best_model.pth not present")
        cls.export_info = export_rsna_resnet18_onnx(CKPT_PATH, ONNX_PATH, opset_version=17)

    def test_onnx_export_metadata_and_static_shapes(self):
        self.assertEqual(self.export_info["checkpoint_sha256"], EXPECTED_SHA256)
        self.assertEqual(self.export_info["opset_version"], 17)
        self.assertEqual(self.export_info["dtype"], "float32")
        self.assertEqual(self.export_info["static_shapes"]["images"], [1, 6, 16, 1, 224, 224])
        self.assertTrue(ONNX_PATH.is_file())

    def test_parity_pytorch_cpu_onnx_cpu_and_directml_across_masks(self):
        import onnxruntime as ort
        import torch

        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        pt_model = _build_resnet18_mil_model()
        pt_model.load_state_dict(state, strict=True)
        pt_model.eval()

        cpu_sess = create_onnx_session(ONNX_PATH, "CPUExecutionProvider")
        has_dml = "DmlExecutionProvider" in ort.get_available_providers()

        rng = np.random.default_rng(42)
        slot_configs = [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 1 active series, 5 missing
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],  # 3 active series, 3 missing
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # 6 active series, 0 missing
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
            for idx, mask_vals in enumerate(slot_configs):
                images = rng.uniform(0.0, 1.0, size=(1, 6, 16, 1, 224, 224)).astype(np.float32)
                for s_i, m in enumerate(mask_vals):
                    if m == 0.0:
                        images[0, s_i] = 0.0
                meta = np.zeros((1, 6, 10), dtype=np.float32)
                meta[0, :, 2] = 1.0
                meta[0, :, 5] = 1.0
                meta[0, :, 9] = 1.0
                mask = np.array([mask_vals], dtype=np.float32)

                with torch.no_grad():
                    pt_logits = pt_model(
                        torch.from_numpy(images),
                        torch.from_numpy(meta),
                        torch.from_numpy(mask),
                    ).squeeze(0).numpy()

                onnx_cpu_res = run_onnx_session(
                    cpu_sess, images, meta, mask, "onnx_cpu", self.export_info["onnx_sha256"]
                )
                cpu_logits = np.array([onnx_cpu_res["scores"]["raw_logits"][c] for c in RSNA_CLASSES], dtype=np.float32)
                self.assertLess(float(np.max(np.abs(pt_logits - cpu_logits))), 1e-4)

                if dml_sess is not None:
                    collect = idx == len(slot_configs) - 1
                    dml_res = run_onnx_session(
                        dml_sess,
                        images,
                        meta,
                        mask,
                        "onnx_directml",
                        self.export_info["onnx_sha256"],
                        collect_profile=collect,
                    )
                    dml_logits = np.array([dml_res["scores"]["raw_logits"][c] for c in RSNA_CLASSES], dtype=np.float32)
                    self.assertLess(float(np.max(np.abs(pt_logits - dml_logits))), 1e-3)
                    self.assertLess(float(np.max(np.abs(cpu_logits - dml_logits))), 1e-3)
                    if collect:
                        self.assertTrue(dml_res["profile"]["gpu_node_observed"])
            del dml_sess
