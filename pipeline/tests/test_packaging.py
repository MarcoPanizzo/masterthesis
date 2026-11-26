import unittest
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[2]


class DockerPackagingTests(unittest.TestCase):
    def test_dockerfile_installs_pytorch_from_cpu_index_first(self):
        dockerfile = (REPOSITORY / "pipeline" / "Dockerfile").read_text(
            encoding="utf-8"
        )

        cpu_index = "https://download.pytorch.org/whl/cpu"
        cpu_install = dockerfile.index(cpu_index)
        project_install = dockerfile.index("pip install --no-cache-dir .")

        self.assertLess(cpu_install, project_install)
        self.assertIn('"torch==${TORCH_VERSION}"', dockerfile)
        self.assertNotIn("cu118", dockerfile)
        self.assertNotIn("cu121", dockerfile)
        self.assertNotIn("cu124", dockerfile)
        self.assertNotIn("cu130", dockerfile)

    def test_dockerfile_packages_training_model_definition_with_adapter(self):
        dockerfile = (REPOSITORY / "pipeline" / "Dockerfile").read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "clusterOperations/dual_head_training/dual_head_common.py "
            "./vulnscan/_training_models.py",
            dockerfile,
        )

    def test_non_root_scanner_owns_private_checkpoint_files(self):
        dockerfile = (REPOSITORY / "pipeline" / "Dockerfile").read_text(
            encoding="utf-8"
        )

        user_creation = dockerfile.index("useradd --create-home --uid 10001 scanner")
        binary_copy = dockerfile.index(
            "COPY --chown=scanner:scanner "
            "clusterOperations/bestModels/codebert_java_vul_all/best_model"
        )
        severity_copy = dockerfile.index(
            "COPY --chown=scanner:scanner "
            "clusterOperations/bestModels/codebert_java_severity_vulnerable/best_model"
        )

        self.assertLess(user_creation, binary_copy)
        self.assertLess(user_creation, severity_copy)

    def test_gitlab_job_clears_scanner_image_entrypoint(self):
        template = (
            REPOSITORY / "pipeline" / "templates" / "vulnscan.yml"
        ).read_text(encoding="utf-8")

        self.assertIn("name: $[[ inputs.image ]]", template)
        self.assertIn('entrypoint: [""]', template)

    def test_gitlab_job_trusts_only_the_runner_checkout(self):
        template = (
            REPOSITORY / "pipeline" / "templates" / "vulnscan.yml"
        ).read_text(encoding="utf-8")

        self.assertIn('GIT_CONFIG_COUNT: "1"', template)
        self.assertIn('GIT_CONFIG_KEY_0: "safe.directory"', template)
        self.assertIn('GIT_CONFIG_VALUE_0: "$CI_PROJECT_DIR"', template)
        self.assertNotIn('GIT_CONFIG_VALUE_0: "*"', template)


if __name__ == "__main__":
    unittest.main()
