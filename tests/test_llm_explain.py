import json
import tempfile
import unittest
from pathlib import Path

from mrtlab.adapters.raptor_coatnet import RSNA_CLASSES
from mrtlab.llm_explain import (
    build_deterministic_fallback_explanation,
    check_llm_availability,
    compute_llm_cache_key,
    generate_local_llm_explanation,
    validate_llm_explanation_json,
)
from mrtlab.xai import (
    compute_analysis_cache_key,
    load_cached_result,
    save_cached_result,
)
from tests.test_benchmark import _create_synthetic_study_with_swift_and_localizer


class LlmExplainAndCacheTests(unittest.TestCase):
    def test_existing_qwen_and_llama_server_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mock_gguf = root / "qwen.gguf"
            mock_srv = root / "llama-server.exe"
            mock_gguf.write_bytes(b"gguf")
            mock_srv.write_bytes(b"exe")
            avail = check_llm_availability(model_path=mock_gguf, server_bin=mock_srv)
            self.assertEqual(avail["name"], "Qwen3.5-9B")
            self.assertEqual(avail["quantization"], "Q4_K_M")
            self.assertTrue(avail["model_exists"])
            self.assertTrue(avail["server_exists"])

        missing = check_llm_availability(
            model_path=Path("nonexistent_qwen.gguf"),
            server_bin=Path("nonexistent_llama_server.exe"),
        )
        self.assertFalse(missing["model_exists"])
        self.assertFalse(missing["server_exists"])

    def test_validate_compact_llm_json_and_strip_think(self):
        raw = (
            "<think>Kurze Pruefung</think>\n"
            + json.dumps(
                {
                    "zusammenfassung": "Kurze deutsche Zusammenfassung.",
                    "modellabweichungen": "ResNet18 und Raptor weichen bei ACL ab.",
                    "einschraenkungen": "Nur Forschungsscores, keine Diagnose.",
                }
            )
        )
        parsed = validate_llm_explanation_json(raw)
        self.assertEqual(parsed["source"], "llm")
        self.assertEqual(parsed["zusammenfassung"], "Kurze deutsche Zusammenfassung.")

        with self.assertRaises(ValueError):
            validate_llm_explanation_json(json.dumps({"zusammenfassung": "Nur eins"}))

    def test_deterministic_fallback_for_failed_inference_and_missing_llm(self):
        failed_report = {
            "series_filter": {"warnings": ["inference_failed:no_series"]},
            "table": [
                {"class": cls, "rsna_resnet18_sigmoid": None, "raptor_coatnet_sigmoid": None}
                for cls in RSNA_CLASSES
            ],
        }
        fb_fail = generate_local_llm_explanation(failed_report)
        self.assertEqual(fb_fail["source"], "deterministic_fallback")
        self.assertIn("keine gueltigen Modellwerte", fb_fail["zusammenfassung"])

        valid_report = {
            "series_filter": {"warnings": ["missing_slot:Coronal_0"]},
            "table": [
                {
                    "class": cls,
                    "rsna_resnet18_sigmoid": 0.80 if cls == "ACL" else 0.20,
                    "raptor_coatnet_sigmoid": 0.15 if cls == "ACL" else 0.22,
                }
                for cls in RSNA_CLASSES
            ],
        }
        fb_missing = generate_local_llm_explanation(valid_report, model_path=Path("missing_qwen.gguf"))
        self.assertEqual(fb_missing["source"], "deterministic_fallback")
        self.assertIn("ACL", fb_missing["modellabweichungen"])
        self.assertIn("missing_slot:Coronal_0", fb_missing["einschraenkungen"])

    def test_llm_cache_hit_and_analysis_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            report = {
                "series_filter": {"original_series_count": 4},
                "table": [
                    {"class": cls, "rsna_resnet18_sigmoid": 0.3, "raptor_coatnet_sigmoid": 0.4}
                    for cls in RSNA_CLASSES
                ],
            }
            key = compute_llm_cache_key(report)
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / f"llm_{key}.json").write_text(
                json.dumps(
                    {
                        "zusammenfassung": "Aus Cache.",
                        "modellabweichungen": "Gering.",
                        "einschraenkungen": "Forschungsscores.",
                    }
                ),
                encoding="utf-8",
            )
            res = generate_local_llm_explanation(report, cache_dir=cache_dir)
            self.assertTrue(res["cache_hit"])
            self.assertEqual(res["zusammenfassung"], "Aus Cache.")

            dicom_dir = root / "dicom"
            dicom_dir.mkdir()
            _create_synthetic_study_with_swift_and_localizer(dicom_dir)
            k1 = compute_analysis_cache_key(dicom_dir, "Standardanalyse", "DmlExecutionProvider", "Dual", ["ACL"], False)
            save_cached_result(cache_dir, k1, {"benchmark": {"run_id": "r1"}, "xai": None})
            self.assertEqual(load_cached_result(cache_dir, k1)["benchmark"]["run_id"], "r1")
