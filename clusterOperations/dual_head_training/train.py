#!/usr/bin/env python3
"""Train the original multitask model or a Stage 2 single-target ablation."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, precision_score, recall_score
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup
from dual_head_common import (TASKS, CodeDataset, DualHeadModel, HeadTailCollator,
    SingleHeadModel, json_float, load_frame, load_tokenizer, seed_all)

BALANCE_STRATEGIES = ("unweighted", "weighted", "focal")

def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, default="multitask")
    p.add_argument("--balance_strategy", choices=BALANCE_STRATEGIES, default="weighted")
    p.add_argument("--vulnerable_only", action="store_true",
                   help="Filter score/severity to vulnerable rows with valid CVSS")
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--focal_epsilon", type=float, default=1e-3)
    p.add_argument("--data_dir", type=Path,
                   help="Directory containing train.csv and val.csv (legacy/default layout)")
    p.add_argument("--train_file", type=Path); p.add_argument("--val_file", type=Path)
    p.add_argument("--model_name", required=True)
    p.add_argument("--output_dir", required=True, type=Path); p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32); p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=.01); p.add_argument("--score_loss_weight", type=float, default=1.)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_grad_norm", type=float, default=1.); p.add_argument("--max_train_samples", type=int)
    p.add_argument("--max_val_samples", type=int); a = p.parse_args()
    if min(a.epochs, a.batch_size) < 1 or a.lr <= 0 or a.score_loss_weight < 0: p.error("invalid numeric argument")
    if a.focal_gamma < 0 or a.focal_epsilon <= 0: p.error("invalid focal-loss argument")
    if a.vulnerable_only and a.task not in ("single_score", "single_severity", "single_severity_vuln"):
        p.error("--vulnerable_only is supported only for score and severity")
    if a.task == "multitask" and a.balance_strategy != "weighted":
        p.error("balance strategies in this suite apply only to single-task models")
    if a.task == "single_severity_vuln": a.vulnerable_only = True
    if a.task == "single_severity" and a.vulnerable_only: a.task = "single_severity_vuln"
    if (a.train_file is None) != (a.val_file is None): p.error("--train_file and --val_file must be provided together")
    if a.train_file is None and a.data_dir is None: p.error("provide --data_dir or both explicit split files")
    return a

def training_paths(args):
    if args.train_file is not None: return args.train_file, args.val_file
    return args.data_dir/"train.csv", args.data_dir/"val.csv"

def make_loader(frame, tokenizer, args, shuffle):
    return DataLoader(CodeDataset(frame), batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0,
        collate_fn=HeadTailCollator(tokenizer))

def binary_metrics(y, probability):
    prediction = probability >= .5
    return {"f1_at_0.5": json_float(f1_score(y, prediction, zero_division=0)),
        "precision_at_0.5": json_float(precision_score(y, prediction, zero_division=0)),
        "recall_at_0.5": json_float(recall_score(y, prediction, zero_division=0)),
        "pr_auc": json_float(average_precision_score(y, probability))}

@torch.inference_mode()
def validate(model, data_loader, device, task):
    model.eval(); targets, predictions = [], []
    for batch in tqdm(data_loader, desc="validation", leave=False):
        output = model(batch["input_ids"].to(device, non_blocking=True), batch["attention_mask"].to(device, non_blocking=True))
        if task == "multitask": output = output[0]
        if task in ("multitask", "single_vul"):
            targets.append(batch["is_vul"].numpy()); predictions.append(torch.sigmoid(output).cpu().numpy())
        elif task == "single_score":
            targets.append(batch["score"].numpy()); predictions.append(output.cpu().numpy())
        else:
            targets.append(batch["severity"].numpy()); predictions.append(output.argmax(-1).cpu().numpy())
    y, pred = np.concatenate(targets), np.concatenate(predictions)
    if task in ("multitask", "single_vul"): return binary_metrics(y.astype(int), pred)
    if task == "single_score": return {"mae": json_float(mean_absolute_error(y, pred))}
    classes = 4 if task == "single_severity_vuln" else 5
    return {"macro_f1": json_float(f1_score(y, pred, labels=range(classes), average="macro", zero_division=0)),
            "macro_precision": json_float(precision_score(y, pred, labels=range(classes), average="macro", zero_division=0)),
            "macro_recall": json_float(recall_score(y, pred, labels=range(classes), average="macro", zero_division=0))}

def class_weights(frame, class_count=5):
    counts = np.bincount(frame.severity.to_numpy(), minlength=class_count).astype(np.float64)
    if np.any(counts == 0): raise ValueError(f"All severity classes are required in train.csv; counts={counts.tolist()}")
    weights = np.sqrt(counts.max() / counts); weights /= weights.mean()
    return counts.astype(int), weights.astype(np.float32)

def binary_focal_loss(logits, target, alpha, gamma):
    base = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    probability = torch.sigmoid(logits); pt = torch.where(target == 1, probability, 1-probability)
    sample_alpha = torch.where(target == 1, alpha[1], alpha[0])
    return (sample_alpha * (1-pt).pow(gamma) * base).mean()

def multiclass_focal_loss(logits, target, alpha, gamma):
    base = nn.functional.cross_entropy(logits, target, reduction="none")
    pt = torch.softmax(logits, dim=-1).gather(1, target.unsqueeze(1)).squeeze(1)
    return (alpha[target] * (1-pt).pow(gamma) * base).mean()

def regression_focal_loss(prediction, target, is_vul, alpha, gamma, epsilon):
    base = nn.functional.smooth_l1_loss(prediction, target, reduction="none")
    modulation = (torch.abs(prediction-target)+epsilon).pow(gamma)
    sample_alpha = torch.ones_like(base) if alpha is None else torch.where(is_vul == 1, alpha[1], alpha[0])
    return (sample_alpha * modulation * base).mean()

def main():
    args = arguments()
    if not torch.cuda.is_available(): raise SystemExit("CUDA GPU is required")
    seed_all(args.seed); device = torch.device("cuda"); args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path, val_path = training_paths(args)
    train = load_frame(train_path, args.max_train_samples, args.task, args.vulnerable_only)
    val = load_frame(val_path, args.max_val_samples, args.task, args.vulnerable_only)
    tokenizer = load_tokenizer(args.model_name)
    train_loader = make_loader(train, tokenizer, args, True); val_loader = make_loader(val, tokenizer, args, False)

    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metadata.update(train_file=str(train_path), val_file=str(val_path),
                    train_examples=len(train), val_examples=len(val), gpu=torch.cuda.get_device_name(0))
    pos_weight = None; severity_weight = None; focal_alpha = None
    if args.task in ("multitask", "single_vul"):
        positives = int(train.is_vul.sum()); negatives = len(train)-positives
        if not positives or not negatives: raise ValueError("train.csv must contain both vulnerability classes")
        dampened=np.sqrt(np.array([len(train)/negatives,len(train)/positives],dtype=np.float64)); dampened/=np.average(dampened,weights=[negatives,positives])
        if args.balance_strategy == "weighted": pos_weight = float(np.sqrt(negatives/positives))
        if args.balance_strategy == "focal": focal_alpha=torch.tensor(dampened,dtype=torch.float32,device=device)
        metadata.update(pos_weight=pos_weight,class_counts=[negatives,positives],focal_alpha=dampened.tolist() if args.balance_strategy=="focal" else None)
    if args.task in ("single_severity", "single_severity_vuln"):
        class_count=4 if args.task=="single_severity_vuln" else 5
        counts, dampened = class_weights(train,class_count)
        if args.balance_strategy == "weighted": severity_weight=dampened
        if args.balance_strategy == "focal": focal_alpha=torch.tensor(dampened,dtype=torch.float32,device=device)
        metadata.update(severity_class_counts=counts.tolist(),severity_class_weights=dampened.tolist() if args.balance_strategy=="weighted" else None,
                        focal_alpha=dampened.tolist() if args.balance_strategy=="focal" else None)
    if args.task == "single_score" and args.balance_strategy == "focal" and not args.vulnerable_only:
        positives=int(train.is_vul.sum()); negatives=len(train)-positives
        dampened=np.sqrt(np.array([len(train)/negatives,len(train)/positives],dtype=np.float64)); dampened/=np.average(dampened,weights=[negatives,positives])
        focal_alpha=torch.tensor(dampened,dtype=torch.float32,device=device); metadata["focal_alpha"]=dampened.tolist()
    metadata["imbalance_handling"] = args.balance_strategy

    model = (DualHeadModel.from_pretrained(args.model_name) if args.task == "multitask"
             else SingleHeadModel.from_pretrained(args.model_name, args.task)).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = len(train_loader)*args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.1*steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    vuln_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device) if pos_weight else None)
    score_loss = nn.SmoothL1Loss(reduction="none" if args.task == "multitask" else "mean")
    severity_loss = nn.CrossEntropyLoss(weight=torch.tensor(severity_weight, device=device) if severity_weight is not None else None)
    selection_key = {"multitask":"f1_at_0.5", "single_vul":"f1_at_0.5", "single_score":"mae",
                     "single_severity":"macro_f1", "single_severity_vuln":"macro_f1"}[args.task]
    minimize = args.task == "single_score"; best = float("inf") if minimize else -float("inf")
    history = []; print(json.dumps(metadata, indent=2), flush=True)

    for epoch in range(1, args.epochs+1):
        model.train(); total_sum = vuln_sum = score_sum = 0.; count = 0
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}"):
            ids = batch["input_ids"].to(device, non_blocking=True); mask = batch["attention_mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                output = model(ids, mask)
                if args.task == "multitask":
                    y = batch["is_vul"].to(device, non_blocking=True); target = batch["score"].to(device, non_blocking=True)
                    score_mask = batch["score_mask"].to(device, non_blocking=True); logit, score_pred = output
                    lv = vuln_loss(logit, y); valid = ((y == 1.) & (score_mask == 1.)).float()
                    ls = (score_loss(score_pred, target)*valid).sum()/valid.sum().clamp(min=1.)
                    loss = lv + args.score_loss_weight*ls
                elif args.task == "single_vul":
                    target=batch["is_vul"].to(device, non_blocking=True)
                    lv = (binary_focal_loss(output,target,focal_alpha,args.focal_gamma)
                          if args.balance_strategy=="focal" else vuln_loss(output,target))
                    ls = torch.zeros((), device=device); loss = lv
                elif args.task == "single_score":
                    target=batch["score"].to(device, non_blocking=True); is_vul=batch["is_vul"].to(device,non_blocking=True)
                    ls = (regression_focal_loss(output,target,is_vul,focal_alpha,args.focal_gamma,args.focal_epsilon)
                          if args.balance_strategy=="focal" else score_loss(output,target))
                    lv = torch.zeros((), device=device); loss = ls
                else:
                    target=batch["severity"].to(device, non_blocking=True)
                    loss = (multiclass_focal_loss(output,target,focal_alpha,args.focal_gamma)
                            if args.balance_strategy=="focal" else severity_loss(output,target))
                    lv = loss; ls = torch.zeros((), device=device)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            old_scale = scaler.get_scale(); scaler.step(optimizer); scaler.update()
            if scaler.get_scale() >= old_scale: scheduler.step()
            total_sum += loss.item(); vuln_sum += lv.item(); score_sum += ls.item(); count += 1
        metrics = validate(model, val_loader, device, args.task)
        record = {"epoch":epoch, "train_loss":total_sum/count, **metrics}
        if args.task == "multitask": record.update(train_vuln_loss=vuln_sum/count, train_score_loss=score_sum/count)
        history.append(record); (args.output_dir/"training_history.json").write_text(json.dumps(history, indent=2)+"\n")
        print(json.dumps(record, indent=2), flush=True)
        value = metrics[selection_key]; improved = value < best if minimize else value > best
        if improved:
            best = value; model.save_checkpoint(args.output_dir/"best_model", tokenizer,
                {**metadata, "best_epoch":epoch, "selection_metric":selection_key, "best_validation":metrics})
    (args.output_dir/"best_model"/"training_history.json").write_text(json.dumps(history, indent=2)+"\n")
    print(f"Training complete; best validation {selection_key}={best:.6f}")

if __name__ == "__main__": main()
