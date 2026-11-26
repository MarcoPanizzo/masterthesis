import json
import unittest
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[2]
MODELS = REPOSITORY / "clusterOperations" / "bestModels"


class ModelArtifactTests(unittest.TestCase):
    def test_selected_binary_checkpoint_contract(self):
        checkpoint = MODELS / "codebert_java_vul_all" / "best_model"
        metadata = json.loads((checkpoint / "inference_config.json").read_text())
        self.assertEqual(metadata["task"], "single_vul")
        self.assertEqual(metadata["vulnerability_threshold"], 0.47)
        self.assertTrue((checkpoint / "model.safetensors").is_file())
        self.assertTrue((checkpoint / "single_head.pt").is_file())

    def test_selected_severity_checkpoint_contract(self):
        checkpoint = MODELS / "codebert_java_severity_vulnerable" / "best_model"
        metadata = json.loads((checkpoint / "inference_config.json").read_text())
        self.assertEqual(metadata["task"], "single_severity_vuln")
        self.assertTrue(metadata["vulnerable_only"])
        self.assertTrue((checkpoint / "model.safetensors").is_file())
        self.assertTrue((checkpoint / "single_head.pt").is_file())


if __name__ == "__main__":
    unittest.main()
