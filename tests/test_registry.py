import json
from pathlib import Path
import unittest

class RegistryTests(unittest.TestCase):
    def test_registry(self):
        path = Path(__file__).resolve().parents[1] / "models" / "registry.json"
        registry = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(registry["classes_rsna"]), 12)
        self.assertIn("Fracture", registry["classes_rsna"])
        ids = [m["id"] for m in registry["models"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(m.get("status") for m in registry["models"]))
