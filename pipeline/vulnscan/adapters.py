"""Pluggable model adapters for thesis single-head checkpoints."""
from abc import ABC, abstractmethod
from pathlib import Path
import importlib.util
import math
import time

from .contracts import BinaryPrediction, ExtractedMethod, SeverityPrediction


class ModelAdapter(ABC):
    @abstractmethod
    def predict_batch(self, methods: list[ExtractedMethod]): ...


def encode_head_tail(tokenizer, code: str) -> tuple[list[int], int, bool]:
    """Apply the production 384-head/128-tail rule used during training."""
    full_ids = tokenizer(
        code, truncation=False, add_special_tokens=True, verbose=False
    )["input_ids"]
    token_count = len(full_ids)
    if token_count > 512:
        input_ids = (
            [tokenizer.cls_token_id]
            + full_ids[1:384]
            + full_ids[-128:-1]
            + [tokenizer.sep_token_id]
        )
    else:
        input_ids = full_ids
    return input_ids, token_count, token_count > 512


def prepare_batch(tokenizer, source_codes: list[str]):
    """Tokenize and dynamically pad source methods for model inference."""
    encoded = [encode_head_tail(tokenizer, code) for code in source_codes]
    batch = tokenizer.pad(
        [{"input_ids": item[0]} for item in encoded],
        padding=True,
        return_tensors="pt",
    )
    return batch, [item[1] for item in encoded], [item[2] for item in encoded]


def _load_training_module():
    installed_copy = Path(__file__).with_name("_training_models.py")
    repository_copy = (
        Path(__file__).resolve().parents[2]
        / "clusterOperations"
        / "dual_head_training"
        / "dual_head_common.py"
    )
    path = next(
        (candidate for candidate in (installed_copy, repository_copy) if candidate.is_file()),
        None,
    )
    if path is None:
        searched = ", ".join(map(str, (installed_copy, repository_copy)))
        raise RuntimeError(f"training model definition not found; searched: {searched}")
    spec = importlib.util.spec_from_file_location("vulnscan_training_models", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


class CodeBertCustomHeadAdapter(ModelAdapter):
    def __init__(self, checkpoint: str, task: str, threshold: float = 0.47, batch_size: int = 8):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("model inference requires torch and transformers") from exc
        if task not in {"binary", "severity"}:
            raise ValueError("task must be binary or severity")
        self.torch = torch
        self.task = task
        self.threshold = threshold
        self.batch_size = batch_size
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_dir():
            raise FileNotFoundError(f"checkpoint directory not found: {self.checkpoint}")
        common = _load_training_module()
        training_task = "single_vul" if task == "binary" else "single_severity_vuln"
        self.tokenizer = common.load_tokenizer(self.checkpoint)
        self.model = common.SingleHeadModel.load_checkpoint(self.checkpoint, training_task, torch.device("cpu"))
        self.model.eval()
        self.model_id = f"{self.checkpoint.name}:{training_task}"

    def predict_batch(self, methods: list[ExtractedMethod]):
        output = []
        for offset in range(0, len(methods), self.batch_size):
            group = methods[offset:offset + self.batch_size]
            batch, counts, truncated = prepare_batch(
                self.tokenizer, [method.source_code for method in group]
            )
            started = time.perf_counter()
            with self.torch.inference_mode():
                logits = self.model(batch["input_ids"], batch["attention_mask"])
            elapsed = (time.perf_counter() - started) * 1000 / len(group)
            if self.task == "binary":
                for method, logit, count, was_truncated in zip(
                    group, logits.tolist(), counts, truncated
                ):
                    probability = 1 / (1 + math.exp(-float(logit)))
                    output.append(BinaryPrediction(method.method_id, self.model_id, float(logit), probability,
                        self.threshold, probability >= self.threshold, was_truncated, count, elapsed))
            else:
                probabilities = self.torch.softmax(logits, dim=-1).tolist()
                for method, probs in zip(group, probabilities):
                    output.append(SeverityPrediction(method.method_id, self.model_id,
                        dict(zip(("low", "medium", "high", "critical"), map(float, probs))), elapsed))
        return output


class ModelRegistry:
    adapters = {"codebert_custom_head": CodeBertCustomHeadAdapter}

    def create(self, name: str, **kwargs) -> ModelAdapter:
        try:
            adapter = self.adapters[name]
        except KeyError as exc:
            raise ValueError(f"unknown model adapter: {name}") from exc
        return adapter(**kwargs)
