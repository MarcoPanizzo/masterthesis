#!/usr/bin/env python3
"""Shared data, tokenization, and model helpers for all training modes."""
import json, math, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer

TASKS = ("multitask", "single_vul", "single_score", "single_severity", "single_severity_vuln")
COLS = ("code", "commit_id", "is_vul", "score", "score_mask")
SEVERITY_NAMES = ("None", "Low", "Medium", "High", "Critical")

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def derive_severity(frame):
    # Round away float32 artifacts at exact CVSS boundaries (e.g. 0.7 * 10).
    score = np.round(frame["score"].to_numpy(dtype=np.float32) * 10.0, decimals=6)
    vulnerable = frame["is_vul"].to_numpy() == 1.0
    labels = np.zeros(len(frame), dtype=np.int64)
    labels[vulnerable & (score > 0.0) & (score < 4.0)] = 1
    labels[vulnerable & (score >= 4.0) & (score < 7.0)] = 2
    labels[vulnerable & (score >= 7.0) & (score < 9.0)] = 3
    labels[vulnerable & (score >= 9.0) & (score <= 10.0)] = 4
    return labels

def derive_vulnerable_severity(frame):
    score = np.round(frame["score"].to_numpy(dtype=np.float32) * 10.0, decimals=6)
    return np.select((score < 4.0, score < 7.0, score < 9.0), (0, 1, 2), default=3).astype(np.int64)

def load_frame(path: Path, limit=None, task="multitask", vulnerable_only=False):
    if task not in TASKS: raise ValueError(f"Unknown task: {task}")
    if not path.is_file(): raise FileNotFoundError(f"Missing split: {path}")
    frame = pd.read_csv(path, usecols=list(COLS), dtype={"code": str, "commit_id": str,
        "is_vul": np.float32, "score": np.float32, "score_mask": np.float32})
    if frame.empty or frame.code.isna().any(): raise ValueError(f"Empty split or null code: {path}")
    for column in ("is_vul", "score_mask"):
        if frame[column].isna().any() or not set(frame[column].unique()) <= {0.0, 1.0}:
            raise ValueError(f"{path}: {column} must contain only 0/1")
    valid_score = frame.score_mask == 1.0
    scores = frame.loc[valid_score, "score"]
    if scores.isna().any() or not np.isfinite(scores).all() or not scores.between(0.0, 1.0).all():
        raise ValueError(f"{path}: rows with score_mask=1 need finite scores in [0,1]")
    frame["score"] = frame.score.fillna(0.0)
    if task == "single_score":
        selected = valid_score & (frame.is_vul == 1.0) if vulnerable_only else valid_score
        frame = frame.loc[selected].copy()
        if frame.empty: raise ValueError(f"{path}: no rows remain for score regression")
    elif task == "single_severity":
        frame = frame.loc[valid_score].copy()
        if frame.empty: raise ValueError(f"{path}: no rows remain after score_mask filtering")
    elif task == "single_severity_vuln" or (task == "single_severity" and vulnerable_only):
        frame = frame.loc[valid_score & (frame.is_vul == 1.0)].copy()
        if frame.empty: raise ValueError(f"{path}: no vulnerable rows with valid scores remain")
    if task == "single_severity" and not vulnerable_only: frame["severity"] = derive_severity(frame)
    if task == "single_severity_vuln" or (task == "single_severity" and vulnerable_only):
        frame["severity"] = derive_vulnerable_severity(frame)
    if limit is not None and len(frame) > limit:
        class_count = 5 if task == "single_severity" and not vulnerable_only else 4
        if task in ("single_severity", "single_severity_vuln") and limit >= class_count:
            required = frame.groupby("severity", group_keys=False).head(1)
            remainder = frame.drop(required.index).head(limit-len(required))
            frame = pd.concat([required, remainder]).sort_index()
        elif task in ("single_vul", "single_score") and not vulnerable_only and limit >= 2:
            required = frame.groupby("is_vul", group_keys=False).head(1)
            remainder = frame.drop(required.index).head(limit-len(required))
            frame = pd.concat([required, remainder]).sort_index()
        else:
            frame = frame.iloc[:limit].copy()
    return frame.reset_index(drop=True)

class CodeDataset(Dataset):
    def __init__(self, frame): self.frame = frame
    def __len__(self): return len(self.frame)
    def __getitem__(self, index):
        row = self.frame.iloc[index]
        item = {"code": row.code, "is_vul": float(row.is_vul), "score": float(row.score),
                "score_mask": float(row.score_mask)}
        if "severity" in self.frame.columns: item["severity"] = int(row.severity)
        return item

class HeadTailCollator:
    def __init__(self, tokenizer): self.tokenizer = tokenizer
    def encode(self, code):
        ids = self.tokenizer(code, truncation=False, add_special_tokens=True, verbose=False)["input_ids"]
        if len(ids) > 512:
            ids = [self.tokenizer.cls_token_id] + ids[1:384] + ids[-128:-1] + [self.tokenizer.sep_token_id]
        return ids
    def __call__(self, examples):
        batch = self.tokenizer.pad([{"input_ids": self.encode(x["code"])} for x in examples], padding=True, return_tensors="pt")
        for key in ("is_vul", "score", "score_mask"):
            batch[key] = torch.tensor([x[key] for x in examples], dtype=torch.float32)
        if "severity" in examples[0]:
            batch["severity"] = torch.tensor([x["severity"] for x in examples], dtype=torch.int64)
        return batch

def load_encoder(path): return AutoModel.from_pretrained(str(path), add_pooling_layer=False)

class DualHeadModel(nn.Module):
    """Original multitask model and checkpoint format."""
    def __init__(self, encoder):
        super().__init__(); self.encoder = encoder; hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(.1); self.vuln_head = nn.Linear(hidden, 1); self.score_head = nn.Linear(hidden, 1)
    @classmethod
    def from_pretrained(cls, path): return cls(load_encoder(path))
    def forward(self, input_ids, attention_mask):
        state = self.dropout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0])
        return self.vuln_head(state).squeeze(-1), torch.sigmoid(self.score_head(state).squeeze(-1))
    def save_checkpoint(self, directory, tokenizer, metadata):
        directory.mkdir(parents=True, exist_ok=True); self.encoder.save_pretrained(directory); tokenizer.save_pretrained(directory)
        torch.save({"vuln_head": self.vuln_head.state_dict(), "score_head": self.score_head.state_dict()}, directory/"dual_heads.pt")
        write_metadata(directory, metadata)
    @classmethod
    def load_checkpoint(cls, directory, device):
        model = cls.from_pretrained(directory); heads = torch.load(directory/"dual_heads.pt", map_location="cpu", weights_only=True)
        model.vuln_head.load_state_dict(heads["vuln_head"]); model.score_head.load_state_dict(heads["score_head"])
        return model.to(device)

class SingleHeadModel(nn.Module):
    def __init__(self, encoder, task):
        super().__init__()
        if task not in TASKS[1:]: raise ValueError(f"Unsupported single task: {task}")
        self.task = task; self.encoder = encoder; self.dropout = nn.Dropout(.1)
        output_size = 5 if task == "single_severity" else 4 if task == "single_severity_vuln" else 1
        self.head = nn.Linear(encoder.config.hidden_size, output_size)
    @classmethod
    def from_pretrained(cls, path, task): return cls(load_encoder(path), task)
    def forward(self, input_ids, attention_mask):
        state = self.dropout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0])
        output = self.head(state)
        if self.task == "single_score": return torch.sigmoid(output.squeeze(-1))
        if self.task == "single_vul": return output.squeeze(-1)
        return output
    def save_checkpoint(self, directory, tokenizer, metadata):
        directory.mkdir(parents=True, exist_ok=True); self.encoder.save_pretrained(directory); tokenizer.save_pretrained(directory)
        torch.save({"task": self.task, "head": self.head.state_dict()}, directory/"single_head.pt")
        write_metadata(directory, metadata)
    @classmethod
    def load_checkpoint(cls, directory, task, device):
        saved = torch.load(directory/"single_head.pt", map_location="cpu", weights_only=True)
        if saved["task"] != task: raise ValueError(f"Checkpoint task {saved['task']} != {task}")
        model = cls.from_pretrained(directory, task); model.head.load_state_dict(saved["head"])
        return model.to(device)

def write_metadata(directory, metadata):
    (directory/"training_config.json").write_text(json.dumps(metadata, indent=2)+"\n")
    (directory/"inference_config.json").write_text(json.dumps({"task": metadata.get("task", "multitask")}, indent=2)+"\n")

def load_checkpoint_task(directory, requested_task=None):
    saved_task = None
    for name in ("inference_config.json", "training_config.json"):
        path = directory/name
        if path.is_file():
            saved_task = json.loads(path.read_text()).get("task", "multitask"); break
    if requested_task and saved_task and requested_task != saved_task:
        raise ValueError(f"Requested task {requested_task} != checkpoint task {saved_task}")
    return requested_task or saved_task or "multitask"

def load_tokenizer(path):
    tok = AutoTokenizer.from_pretrained(str(path), use_fast=True)
    if tok.cls_token_id is None or tok.sep_token_id is None: raise ValueError("Tokenizer needs CLS and SEP tokens")
    tok.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
    return tok

def json_float(value):
    if value is None: return None
    value = float(value); return value if math.isfinite(value) else None
