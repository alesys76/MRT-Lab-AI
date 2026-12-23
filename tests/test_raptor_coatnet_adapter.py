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
    load_and_preprocess_study,
    run_cpu_inference,
)
from tests.test_rsna_resnet18_adapter import _write_synthetic_mr_dicom

CKPT_PATH = Path(__file__).resolve().parents[1] / "models" / "raptor_ft_coatnet_v4_full.pt"


def _create_synthetic_study_missing_coronal2(root: Path) -> None:
    from pydicom.uid import generate_uid

    study_uid = generate_uid()
    series_specs = [
        (1, "SAG PD FS", [0, 1, 0, 0, 0, -1], 6),
        (2, "SAG T1", [0, 1, 0, 0, 0, -1], 6),
        (3, "COR PD FS", [1, 0, 0, 0, 0, -1], 6),
        (4, "AX PD FS", [1, 0, 0, 0, 1, 0], 6),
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
                pixel_val=60 + s_num * 20 + idx * 5,
            )


class RaptorCoatnetAdapterTests(unittest.TestCase):
    def test_blocked_when_checkpoint_missing_returns_no_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = run_cpu_inference(tmp, Path(tmp) / "missing.pt")
            self.assertEqual(res["execution_status"], "blocked")
            self.assertIsNone(res["scores"])
            self.assertIn("checkpoint_missing", res["warnings"])
            self.assertEqual(res["backend"], "pytorch_cpu")

    def test_error_on_sha256_mismatch_returns_no_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "bad.pt"
            ckpt.write_bytes(b"not-valid-weights")
            res = run_cpu_inference(tmp, ckpt)
            self.assertEqual(res["execution_status"], "error")
            self.assertIsNone(res["scores"])
            self.assertIn("checkpoint_sha256_mismatch", res["warnings"])
            self.assertNotIn(str(tmp), str(res))

    def test_preprocess_missing_second_coronal_slot_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_study_missing_coronal2(root)
            prep = load_and_preprocess_study(root)

            self.assertEqual(prep["volume"].shape, (MAXS, IMG_SIZE, IMG_SIZE))
            self.assertEqual(prep["volume"].dtype, np.uint8)
            self.assertEqual(prep["windows"].shape, (1, K_EVAL, 3, MODEL_RES, MODEL_RES))
            self.assertEqual(prep["windows"].dtype, np.float32)
            self.assertTrue(np.isfinite(prep["windows"]).all())

            # Coronal_0 slot occupies indices [44:52] and must remain zeroed
            self.assertEqual(int(prep["volume"][44:52].sum()), 0)
            self.assertGreater(int(prep["volume"][0:44].sum()), 0)
            self.assertGreater(int(prep["volume"][52:64].sum()), 0)

            self.assertIn("missing_slot:Coronal_0", prep["warnings"])
            self.assertIn("missing_interior_slot_zero_sampled:Coronal_0", prep["warnings"])

    def test_cpu_inference_deterministic_with_verified_checkpoint(self):
        if not CKPT_PATH.is_file():
            self.skipTest("models/raptor_ft_coatnet_v4_full.pt not present")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_study_missing_coronal2(root)
            res1 = run_cpu_inference(root, CKPT_PATH)
            res2 = run_cpu_inference(root, CKPT_PATH)

            self.assertEqual(res1["execution_status"], "success")
            self.assertEqual(res1["backend"], "pytorch_cpu")
            self.assertEqual(res1["sha256"], EXPECTED_SHA256)
            self.assertEqual(tuple(res1["scores"]["raw_logits"].keys()), RSNA_CLASSES)
            self.assertNotIn(str(root), str(res1))

            v1 = np.array(list(res1["scores"]["raw_logits"].values()), dtype=np.float32)
            v2 = np.array(list(res2["scores"]["raw_logits"].values()), dtype=np.float32)
            self.assertTrue(np.allclose(v1, v2, atol=1e-6))
