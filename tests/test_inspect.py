import unittest
from mrtlab.inspect import plane, classify, number

class InspectorTests(unittest.TestCase):
    def test_planes(self):
        self.assertEqual(plane([0,1,0,0,0,-1]), "SAG")
        self.assertEqual(plane([1,0,0,0,0,-1]), "COR")
        self.assertEqual(plane([1,0,0,0,1,0]), "AX")
        self.assertEqual(plane([1,0,0,1,0,0]), "unknown")
        self.assertEqual(plane(None), "unknown")

    def test_privacy_and_sequence(self):
        out = classify({"SeriesDescription":"SWIFT Sag PD FS FSE NAME_TEST",
                        "ImageOrientationPatient":[0,1,0,0,0,-1],
                        "PatientName":"NAME_TEST", "SeriesNumber":3,
                        "RepetitionTime":2058, "EchoTime":44.304})
        self.assertEqual(out["plane"], "SAG")
        self.assertEqual(out["contrast_hint"], "PD")
        self.assertEqual(out["fat_suppression_hint"], "present")
        self.assertEqual(out["variant"], "swift-named")
        self.assertNotIn("NAME_TEST", str(out))

    def test_missing_data(self):
        self.assertEqual(classify({})["plane"], "unknown")
        self.assertIsNone(number("nan"))
        self.assertIsNone(number("inf"))

    def test_synthetic_dicom_roundtrip(self):
        try:
            from pydicom.dataset import FileDataset, FileMetaDataset
            from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
        except ImportError:
            self.skipTest("pydicom not installed in test environment")
        import tempfile
        from pathlib import Path
        from mrtlab.inspect import inspect_directory
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "SYNTHETIC"
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = MRImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0"*128)
            ds.Modality = "MR"
            ds.StudyInstanceUID = generate_uid()
            ds.SeriesInstanceUID = generate_uid()
            ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            ds.SOPClassUID = MRImageStorage
            ds.SeriesDescription = "Sag PD FS FSE NAME_TEST"
            ds.PatientName = "NAME_TEST"
            ds.ImageOrientationPatient = [0,1,0,0,0,-1]
            ds.save_as(path, enforce_file_format=True)
            out = inspect_directory(temp)
            self.assertEqual(out["series_count"], 1)
            self.assertEqual(out["series"][0]["plane"], "SAG")
            self.assertNotIn("NAME_TEST", str(out))
            self.assertNotIn(str(ds.SeriesInstanceUID), str(out))
