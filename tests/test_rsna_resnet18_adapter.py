import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mrtlab.adapters import (
    RSNA_CLASSES,
    ContractError,
    load_and_preprocess_study,
    run_cpu_inference,
)


def _write_synthetic_mr_dicom(
    path: Path,
    study_uid: str,
    series_uid: str,
    sop_uid: str,
    *,
    series_number: int = 1,
    series_desc: str = "SAG PD FS FSE",
    iop=None,
    ipp=None,
    instance_number: int = 1,
    rows: int = 32,
    cols: int = 32,
    pixel_val: int = 100,
    photometric: str = "MONOCHROME2",
    num_frames: int = 1,
    rescale_slope: float | None = None,
    rescale_intercept: float | None = None,
):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = sop_uid

    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "MR"
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.SOPInstanceUID = sop_uid
    ds.SOPClassUID = MRImageStorage
    ds.SeriesNumber = series_number
    ds.SeriesDescription = series_desc
    ds.PatientName = "NAME_TEST"
    ds.InstanceNumber = instance_number
    if iop is not None:
        ds.ImageOrientationPatient = iop
    if ipp is not None:
        ds.ImagePositionPatient = ipp
    ds.PixelSpacing = [0.5, 0.5]
    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    if num_frames > 1:
        ds.NumberOfFrames = num_frames
    if rescale_slope is not None:
        ds.RescaleSlope = rescale_slope
    if rescale_intercept is not None:
        ds.RescaleIntercept = rescale_intercept

    arr = np.full((rows, cols), pixel_val, dtype=np.uint16)
    arr[0, 0] = 0
    arr[-1, -1] = 200
    ds.PixelData = arr.tobytes()
    ds.save_as(path, enforce_file_format=True)


class RsnaResnet18AdapterTests(unittest.TestCase):
    def test_blocked_when_checkpoint_missing_returns_no_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = run_cpu_inference(tmp, Path(tmp) / "missing.pth")
            self.assertEqual(res["execution_status"], "blocked")
            self.assertIsNone(res["scores"])
            self.assertIn("checkpoint_missing", res["warnings"])
            self.assertEqual(res["backend"], "pytorch_cpu")

    def test_error_on_sha256_mismatch_returns_no_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "bad.pth"
            ckpt.write_bytes(b"not-valid-weights")
            res = run_cpu_inference(tmp, ckpt)
            self.assertEqual(res["execution_status"], "error")
            self.assertIsNone(res["scores"])
            self.assertIn("checkpoint_sha256_mismatch", res["warnings"])
            self.assertNotIn(str(tmp), str(res))

    def test_preprocess_contract_missing_slots_and_privacy(self):
        from pydicom.uid import generate_uid

        study_uid = generate_uid()
        s1_uid = generate_uid()
        s2_uid = generate_uid()
        loc_uid = generate_uid()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Series 1: 4 slices in reverse IPP order + 1 duplicate SOP
            sop_dup = generate_uid()
            for idx, x_pos in enumerate([12.0, 4.0, 8.0, 0.0], start=1):
                sop = sop_dup if idx == 1 else generate_uid()
                _write_synthetic_mr_dicom(
                    root / f"s1_{idx}.dcm",
                    study_uid,
                    s1_uid,
                    sop,
                    series_number=2,
                    series_desc="SAG PD FS FSE",
                    iop=[0, 1, 0, 0, 0, -1],
                    ipp=[x_pos, 0.0, 0.0],
                    instance_number=idx,
                    pixel_val=50 + idx * 10,
                )
            _write_synthetic_mr_dicom(
                root / "s1_dup.dcm",
                study_uid,
                s1_uid,
                sop_dup,
                series_number=2,
                series_desc="SAG PD FS FSE",
                iop=[0, 1, 0, 0, 0, -1],
                ipp=[12.0, 0.0, 0.0],
                instance_number=1,
            )
            # Series 2: MONOCHROME1 axial series
            _write_synthetic_mr_dicom(
                root / "s2_1.dcm",
                study_uid,
                s2_uid,
                generate_uid(),
                series_number=5,
                series_desc="AX T1 FSE",
                iop=[1, 0, 0, 0, 1, 0],
                ipp=[0.0, 0.0, 10.0],
                photometric="MONOCHROME1",
            )
            # Series 3: Localizer (must be filtered out)
            _write_synthetic_mr_dicom(
                root / "loc_1.dcm",
                study_uid,
                loc_uid,
                generate_uid(),
                series_number=1,
                series_desc="3-Plane Localizer",
                iop=[1, 0, 0, 0, 1, 0],
                ipp=[0.0, 0.0, 0.0],
            )

            out = load_and_preprocess_study(root)
            self.assertEqual(out["images"].shape, (1, 6, 16, 1, 224, 224))
            self.assertEqual(out["metadata"].shape, (1, 6, 10))
            self.assertEqual(out["series_mask"].tolist(), [[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
            self.assertIn("duplicate_sop_skipped:1", out["warnings"])
            self.assertIn("localizer_series_skipped:1", out["warnings"])
            self.assertIn("missing_series_slots:4", out["warnings"])
            # Metadata: series 1 is SAG PD FS -> fluid=1 (idx 1), fat=1 (idx 4), sag (idx 8)
            self.assertEqual(out["metadata"][0, 0, 1], 1.0)
            self.assertEqual(out["metadata"][0, 0, 4], 1.0)
            self.assertEqual(out["metadata"][0, 0, 8], 1.0)
            # Privacy: no UIDs or patient name in warnings
            joined = str(out["warnings"])
            for secret in (study_uid, s1_uid, s2_uid, "NAME_TEST"):
                self.assertNotIn(secret, joined)

    def test_rejects_multiframe_and_missing_iop(self):
        from pydicom.uid import generate_uid

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_mr_dicom(
                root / "mf.dcm",
                generate_uid(),
                generate_uid(),
                generate_uid(),
                iop=[1, 0, 0, 0, 1, 0],
                ipp=[0.0, 0.0, 0.0],
                num_frames=2,
            )
            with self.assertRaisesRegex(ContractError, "unsupported_multiframe"):
                load_and_preprocess_study(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_mr_dicom(
                root / "no_iop.dcm",
                generate_uid(),
                generate_uid(),
                generate_uid(),
                iop=None,
                ipp=None,
            )
            with self.assertRaisesRegex(ContractError, "missing_iop_or_ipp"):
                load_and_preprocess_study(root)

    def test_cpu_inference_raw_scores_with_verified_weights(self):
        try:
            import torch
            import torchvision  # noqa: F401
        except ImportError:
            self.skipTest("torch/torchvision not installed in current environment")

        from pydicom.uid import generate_uid
        from mrtlab.adapters.rsna_resnet18 import _build_resnet18_mil_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study_dir = root / "study"
            study_dir.mkdir()
            _write_synthetic_mr_dicom(
                study_dir / "s1.dcm",
                generate_uid(),
                generate_uid(),
                generate_uid(),
                iop=[0, 1, 0, 0, 0, -1],
                ipp=[0.0, 0.0, 0.0],
            )
            model = _build_resnet18_mil_model()
            ckpt = root / "synthetic_weights.pth"
            torch.save({"model_state_dict": model.state_dict()}, ckpt)
            digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()

            res1 = run_cpu_inference(study_dir, ckpt, expected_sha256=digest)
            res2 = run_cpu_inference(study_dir, ckpt, expected_sha256=digest)
            self.assertEqual(res1["execution_status"], "success")
            self.assertEqual(tuple(res1["scores"]["raw_logits"].keys()), RSNA_CLASSES)
            self.assertEqual(tuple(res1["scores"]["sigmoid_scores"].keys()), RSNA_CLASSES)
            self.assertEqual(res1["scores"]["raw_logits"], res2["scores"]["raw_logits"])
