#!/usr/bin/env python3
"""Evaluate a multitask checkpoint or Stage 2 single-target ablation."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
    cohen_kappa_score, f1_score, log_loss, matthews_corrcoef, mean_absolute_error, mean_squared_error, r2_score,
    precision_recall_fscore_support, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from dual_head_common import (TASKS, SEVERITY_NAMES, CodeDataset, DualHeadModel,
    HeadTailCollator, SingleHeadModel, json_float, load_checkpoint_task, load_frame,
    load_tokenizer, seed_all)

def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, default=None,
                   help="Defaults to the task saved in the checkpoint, or multitask for legacy checkpoints")
    p.add_argument("--balance_strategy", choices=("unweighted","weighted","focal"), default=None,
                   help="Optional consistency check against checkpoint metadata")
    p.add_argument("--vulnerable_only", action=argparse.BooleanOptionalAction, default=None,
                   help="Override only for legacy checkpoints without saved configuration")
    p.add_argument("--data_dir", type=Path,
                   help="Directory containing val.csv and test.csv (legacy/default layout)")
    p.add_argument("--train_file", type=Path); p.add_argument("--val_file", type=Path); p.add_argument("--test_file", type=Path)
    p.add_argument("--model_dir", required=True, type=Path)
    p.add_argument("--batch_size", type=int, default=32); p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--max_val_samples", type=int)
    p.add_argument("--max_test_samples", type=int)
    p.add_argument("--bootstrap_iterations", type=int, default=1000,
                   help="Commit-level bootstrap resamples for single-score confidence intervals")
    a=p.parse_args()
    explicit=(a.train_file,a.val_file,a.test_file)
    if any(path is not None for path in explicit) and not all(path is not None for path in explicit):
        p.error("--train_file, --val_file and --test_file must be provided together")
    if a.test_file is None and a.data_dir is None: p.error("provide --data_dir or both explicit split files")
    if a.bootstrap_iterations < 0: p.error("--bootstrap_iterations must be non-negative")
    return a

def evaluation_paths(args):
    if args.test_file is not None: return args.train_file, args.val_file, args.test_file
    return args.data_dir/"train.csv", args.data_dir/"val.csv", args.data_dir/"test.csv"

def loader(frame, tokenizer, args):
    return DataLoader(CodeDataset(frame), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0,
        collate_fn=HeadTailCollator(tokenizer))

@torch.inference_mode()
def predict(model, data_loader, device, task):
    model.eval(); values = {key:[] for key in ("is_vul","score","score_mask","output","severity")}
    for batch in tqdm(data_loader, desc="inference"):
        output = model(batch["input_ids"].to(device, non_blocking=True), batch["attention_mask"].to(device, non_blocking=True))
        if task == "multitask":
            logit, predicted_score = output
            values["output"].append(torch.sigmoid(logit).cpu().numpy())
            values["severity"].append(predicted_score.cpu().numpy())
        elif task == "single_vul": values["output"].append(torch.sigmoid(output).cpu().numpy())
        else: values["output"].append(output.cpu().numpy())
        for key in ("is_vul","score","score_mask"):
            values[key].append(batch[key].numpy())
        if task in ("single_severity", "single_severity_vuln"): values["severity"].append(batch["severity"].numpy())
    return {key:np.concatenate(parts) for key,parts in values.items() if parts}

def classification(y, probability, threshold):
    pred = probability >= threshold; tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    roc = roc_auc_score(y,probability) if np.unique(y).size == 2 else None
    specificity=tn/(tn+fp) if tn+fp else 0.; npv=tn/(tn+fn) if tn+fn else 0.
    return {"threshold":threshold, "accuracy":json_float(accuracy_score(y,pred)),
        "balanced_accuracy":json_float((recall_score(y,pred,zero_division=0)+specificity)/2),
        "f1":json_float(f1_score(y,pred,zero_division=0)),
        "precision":json_float(precision_score(y,pred,zero_division=0)),
        "recall":json_float(recall_score(y,pred,zero_division=0)),
        "specificity":json_float(specificity), "negative_predictive_value":json_float(npv),
        "mcc":json_float(matthews_corrcoef(y,pred)),
        "brier_score":json_float(np.mean((probability-y)**2)),
        "positive_rate":json_float(np.mean(y)), "predicted_positive_rate":json_float(np.mean(pred)),
        "pr_auc":json_float(average_precision_score(y,probability)), "roc_auc":json_float(roc),
        "confusion_matrix":{"TP":int(tp),"FP":int(fp),"TN":int(tn),"FN":int(fn)}}

def regression_metrics(target, prediction):
    if len(target) == 0:
        return {"n":0,"mae_normalized":None,"rmse_normalized":None,"mae_cvss_0_10":None,"rmse_cvss_0_10":None}
    mae = mean_absolute_error(target,prediction); rmse = np.sqrt(mean_squared_error(target,prediction))
    return {"n":int(len(target)),"mae_normalized":json_float(mae),"rmse_normalized":json_float(rmse),
            "mae_cvss_0_10":json_float(mae*10),"rmse_cvss_0_10":json_float(rmse*10)}

def regression_baselines(train_or_val_target, test_target):
    """Constant baselines fitted without consulting test labels."""
    mean_prediction=np.full_like(test_target,float(np.mean(train_or_val_target)),dtype=np.float32)
    median_prediction=np.full_like(test_target,float(np.median(train_or_val_target)),dtype=np.float32)
    return {"reference":"training score distribution",
            "mean":{"constant":json_float(np.mean(train_or_val_target)),
                    **regression_metrics(test_target,mean_prediction)},
            "median":{"constant":json_float(np.median(train_or_val_target)),
                      **regression_metrics(test_target,median_prediction)}}

SCORE_SEVERITY_NAMES=("Low","Medium","High","Critical")

def score_severity(score):
    """Map normalized CVSS scores to the four vulnerable-only severity bands."""
    # Values originate as float32 (e.g. 0.70 may become 6.9999999 after
    # scaling), so round before applying exact CVSS boundaries.
    cvss=np.round(np.asarray(score,dtype=np.float64)*10.0,decimals=6)
    return np.select((cvss<4.0,cvss<7.0,cvss<9.0), (0,1,2), default=3).astype(np.int64)

def safe_correlation(function,target,prediction):
    if len(target)<2 or np.std(target)==0 or np.std(prediction)==0: return {"coefficient":None,"p_value":None}
    result=function(target,prediction)
    return {"coefficient":json_float(result.statistic),"p_value":json_float(result.pvalue)}

def vulnerable_score_diagnostics(frame,target,prediction,bootstrap_iterations,seed):
    target=np.asarray(target,dtype=np.float64); prediction=np.asarray(prediction,dtype=np.float64)
    true_class=score_severity(target); predicted_class=score_severity(prediction); labels=range(4)
    precision,recall,f1,support=precision_recall_fscore_support(
        true_class,predicted_class,labels=labels,zero_division=0)
    per_class={name:{"precision":json_float(precision[i]),"recall":json_float(recall[i]),
        "f1":json_float(f1[i]),"support":int(support[i])} for i,name in enumerate(SCORE_SEVERITY_NAMES)}
    error_by_severity={}
    for index,name in enumerate(SCORE_SEVERITY_NAMES):
        selected=true_class==index; residual=prediction[selected]-target[selected]
        error_by_severity[name]={**regression_metrics(target[selected],prediction[selected]),
            "mean_signed_error_normalized":json_float(np.mean(residual)) if selected.any() else None,
            "mean_signed_error_cvss_0_10":json_float(np.mean(residual)*10) if selected.any() else None}
    true_gate=np.round(target*10.0,decimals=6)>=7.0
    predicted_gate=np.round(prediction*10.0,decimals=6)>=7.0
    gate=classification(true_gate.astype(int),prediction,.7)
    gate["ground_truth_high_critical"]=int(true_gate.sum()); gate["predicted_high_critical"]=int(predicted_gate.sum())
    diagnostics={
        "correlation":{"pearson":safe_correlation(pearsonr,target,prediction),
                       "spearman":safe_correlation(spearmanr,target,prediction)},
        "r2":json_float(r2_score(target,prediction)),
        "error_by_true_severity":error_by_severity,
        "derived_severity":{"class_order":list(SCORE_SEVERITY_NAMES),
            "accuracy":json_float(accuracy_score(true_class,predicted_class)),
            "macro_f1":json_float(f1_score(true_class,predicted_class,labels=labels,average="macro",zero_division=0)),
            "weighted_f1":json_float(f1_score(true_class,predicted_class,labels=labels,average="weighted",zero_division=0)),
            "mcc":json_float(matthews_corrcoef(true_class,predicted_class)),
            "quadratic_weighted_kappa":json_float(cohen_kappa_score(true_class,predicted_class,weights="quadratic")),
            "within_one_band":json_float(np.mean(np.abs(true_class-predicted_class)<=1)),
            "mean_absolute_band_distance":json_float(np.mean(np.abs(true_class-predicted_class))),
            "per_class":per_class,
            "confusion_matrix":confusion_matrix(true_class,predicted_class,labels=labels).astype(int).tolist()},
        "high_critical_gate":gate}
    if bootstrap_iterations:
        rng=np.random.default_rng(seed); commits=frame["commit_id"].astype(str).to_numpy(); unique=np.unique(commits)
        groups={commit:np.flatnonzero(commits==commit) for commit in unique}
        samples={name:[] for name in ("mae_cvss_0_10","rmse_cvss_0_10","pearson","spearman","high_critical_f1")}
        for _ in range(bootstrap_iterations):
            chosen=rng.choice(unique,size=len(unique),replace=True); indices=np.concatenate([groups[c] for c in chosen])
            y=target[indices]; p=prediction[indices]
            samples["mae_cvss_0_10"].append(mean_absolute_error(y,p)*10)
            samples["rmse_cvss_0_10"].append(np.sqrt(mean_squared_error(y,p))*10)
            samples["pearson"].append(pearsonr(y,p).statistic if np.std(y)>0 and np.std(p)>0 else np.nan)
            samples["spearman"].append(spearmanr(y,p).statistic if np.std(y)>0 and np.std(p)>0 else np.nan)
            samples["high_critical_f1"].append(f1_score(
                np.round(y*10.0,6)>=7.0,np.round(p*10.0,6)>=7.0,zero_division=0))
        diagnostics["bootstrap_95_ci"]={"method":"commit-level percentile bootstrap","iterations":bootstrap_iterations,
            "seed":seed,"metrics":{name:{"lower":json_float(np.nanpercentile(values,2.5)),
                "upper":json_float(np.nanpercentile(values,97.5))} for name,values in samples.items()}}
    return diagnostics,true_class,predicted_class

def write_score_predictions(path,frame,target,prediction,true_class,predicted_class):
    table=pd.DataFrame({"row_index":np.arange(len(frame)),"commit_id":frame["commit_id"].astype(str),
        "true_is_vul":frame["is_vul"].to_numpy().astype(int),"score_mask":frame["score_mask"].to_numpy(),
        "true_score_normalized":target,"predicted_score_normalized":prediction,
        "true_cvss":target*10,"predicted_cvss":prediction*10,
        "signed_error_cvss":(prediction-target)*10,"absolute_error_cvss":np.abs(prediction-target)*10,
        "true_severity":[SCORE_SEVERITY_NAMES[i] for i in true_class],
        "predicted_severity":[SCORE_SEVERITY_NAMES[i] for i in predicted_class],
        "true_high_critical":true_class>=2,"predicted_high_critical":predicted_class>=2})
    table.to_csv(path,index=False)

def write_binary_predictions(path,frame,target,probability,threshold):
    predicted=probability>=threshold
    pd.DataFrame({"row_index":np.arange(len(frame)),"commit_id":frame["commit_id"].astype(str),
        "true_is_vul":target.astype(int),"vulnerability_probability":probability,
        "vulnerability_threshold":threshold,"predicted_is_vul":predicted.astype(int),
        "correct":predicted==(target.astype(int)==1)}).to_csv(path,index=False)

def softmax(logits):
    shifted=logits-np.max(logits,axis=1,keepdims=True); exponent=np.exp(shifted)
    return exponent/exponent.sum(axis=1,keepdims=True)

def write_severity_predictions(path,frame,target,logits,names):
    probability=softmax(logits); predicted=probability.argmax(axis=1)
    table=pd.DataFrame({"row_index":np.arange(len(frame)),"commit_id":frame["commit_id"].astype(str),
        "true_score_normalized":frame["score"].to_numpy(),"true_cvss":frame["score"].to_numpy()*10,
        "true_severity_id":target,"true_severity":[names[i] for i in target],
        "predicted_severity_id":predicted,"predicted_severity":[names[i] for i in predicted],
        "prediction_confidence":probability.max(axis=1),"correct":predicted==target,
        "severity_band_distance":np.abs(predicted-target)})
    for index,name in enumerate(names): table[f"probability_{name.lower()}"]=probability[:,index]
    table.to_csv(path,index=False)

def write_multitask_predictions(path,frame,pred,threshold):
    y=pred["is_vul"].astype(int); probability=pred["output"]; score=pred["severity"]
    predicted_vul=probability>=threshold; true_class=score_severity(pred["score"]); predicted_class=score_severity(score)
    true_names=np.where(y==1,[SCORE_SEVERITY_NAMES[i] for i in true_class],"None")
    predicted_names=np.where(predicted_vul,[SCORE_SEVERITY_NAMES[i] for i in predicted_class],"None")
    pd.DataFrame({"row_index":np.arange(len(frame)),"commit_id":frame["commit_id"].astype(str),
        "true_is_vul":y,"vulnerability_probability":probability,"vulnerability_threshold":threshold,
        "predicted_is_vul":predicted_vul.astype(int),"score_mask":pred["score_mask"],
        "true_score_normalized":pred["score"],"predicted_score_normalized":score,
        "true_cvss":pred["score"]*10,"predicted_cvss":score*10,
        "true_severity":true_names,"predicted_severity":predicted_names,
        "true_high_critical":(y==1)&(true_class>=2),
        "predicted_block":predicted_vul&(predicted_class>=2)}).to_csv(path,index=False)

def severity_metrics(target, logits, vulnerable_only=False):
    names = SCORE_SEVERITY_NAMES if vulnerable_only else SEVERITY_NAMES
    labels = range(len(names))
    probability=softmax(logits); prediction = probability.argmax(axis=1)
    precision,recall,f1,support = precision_recall_fscore_support(
        target,prediction,labels=labels,zero_division=0)
    per_class = {name:{"precision":json_float(precision[i]),"recall":json_float(recall[i]),
        "f1":json_float(f1[i]),"support":int(support[i])} for i,name in enumerate(names)}
    try: macro_roc=json_float(roc_auc_score(target,probability,labels=list(labels),multi_class="ovr",average="macro"))
    except ValueError: macro_roc=None
    return {"macro_f1":json_float(f1_score(target,prediction,labels=labels,average="macro",zero_division=0)),
        "weighted_f1":json_float(f1_score(target,prediction,labels=labels,average="weighted",zero_division=0)),
        "macro_precision":json_float(precision_score(target,prediction,labels=labels,average="macro",zero_division=0)),
        "macro_recall":json_float(recall_score(target,prediction,labels=labels,average="macro",zero_division=0)),
        "accuracy":json_float(accuracy_score(target,prediction)), "mcc":json_float(matthews_corrcoef(target,prediction)),
        "log_loss":json_float(log_loss(target,probability,labels=list(labels))), "macro_ovr_roc_auc":macro_roc,
        "quadratic_weighted_kappa":json_float(cohen_kappa_score(target,prediction,weights="quadratic")),
        "within_one_band":json_float(np.mean(np.abs(target-prediction)<=1)),
        "mean_absolute_band_distance":json_float(np.mean(np.abs(target-prediction))),
        "per_class":per_class, "confusion_matrix":confusion_matrix(target,prediction,labels=labels).astype(int).tolist(),
        "class_order":list(names)}

def severity_baseline(train_target,test_target,class_count,names):
    counts=np.bincount(train_target,minlength=class_count); majority=int(np.argmax(counts))
    prediction=np.full(len(test_target),majority,dtype=np.int64)
    return {"strategy":"training majority class","majority_class":names[majority],
        "training_class_counts":{names[i]:int(counts[i]) for i in range(class_count)},
        "accuracy":json_float(accuracy_score(test_target,prediction)),
        "macro_f1":json_float(f1_score(test_target,prediction,labels=range(class_count),average="macro",zero_division=0)),
        "weighted_f1":json_float(f1_score(test_target,prediction,labels=range(class_count),average="weighted",zero_division=0))}

def binary_baseline(train_target,test_target):
    majority=int(np.mean(train_target)>=.5); prediction=np.full(len(test_target),majority,dtype=np.int64)
    return {"strategy":"training majority class","predicted_class":majority,
        "training_positive_rate":json_float(np.mean(train_target)),
        "accuracy":json_float(accuracy_score(test_target,prediction)),
        "f1":json_float(f1_score(test_target,prediction,zero_division=0)),
        "mcc":json_float(matthews_corrcoef(test_target,prediction))}

def calibrate(y, probability):
    thresholds=np.round(np.arange(.10,.901,.01),2)
    scores=np.array([f1_score(y,probability>=t,zero_division=0) for t in thresholds]); index=int(np.argmax(scores))
    return float(thresholds[index]),float(scores[index])

def main():
    args=arguments()
    if not torch.cuda.is_available(): raise SystemExit("CUDA GPU is required")
    seed_all(args.seed); device=torch.device("cuda")
    training_config_path=args.model_dir/"training_config.json"
    training_config=json.loads(training_config_path.read_text()) if training_config_path.is_file() else {}
    task=load_checkpoint_task(args.model_dir,args.task); tokenizer=load_tokenizer(args.model_dir)
    vulnerable_only=(task=="single_severity_vuln" if args.vulnerable_only is None
                     else args.vulnerable_only)
    if args.vulnerable_only is None and "vulnerable_only" in training_config:
        vulnerable_only=bool(training_config["vulnerable_only"])
    saved_strategy=training_config.get("balance_strategy") or training_config.get("imbalance_handling")
    if saved_strategy == "none": saved_strategy = "unweighted"
    if args.balance_strategy and saved_strategy and args.balance_strategy != saved_strategy:
        raise ValueError(f"Requested balance strategy {args.balance_strategy} != checkpoint {saved_strategy}")
    effective_strategy=args.balance_strategy or saved_strategy
    model=(DualHeadModel.load_checkpoint(args.model_dir,device) if task=="multitask"
           else SingleHeadModel.load_checkpoint(args.model_dir,task,device))
    config={"task":task,"balance_strategy":effective_strategy,"vulnerable_only":vulnerable_only}

    train_path,val_path,test_path=evaluation_paths(args)
    val=None
    if task in ("multitask","single_vul","single_score"):
        val=load_frame(val_path,args.max_val_samples,task,vulnerable_only)
    if task in ("multitask","single_vul"):
        val_pred=predict(model,loader(val,tokenizer,args),device,task)
        threshold,best_f1=calibrate(val_pred["is_vul"].astype(int),val_pred["output"])
        config.update(vulnerability_threshold=threshold,validation_f1=best_f1,
                      threshold_search={"minimum":.10,"maximum":.90,"step":.01})
    (args.model_dir/"inference_config.json").write_text(json.dumps(config,indent=2)+"\n")

    test=load_frame(test_path,args.max_test_samples,task,vulnerable_only)
    pred=predict(model,loader(test,tokenizer,args),device,task)
    results={"task":task,"vulnerable_only":vulnerable_only,"balance_strategy":effective_strategy,
        "test_examples":len(test),"calibration":config,"training_config":training_config or None,
        "evaluation":{"seed":args.seed,"train_file":str(train_path),"val_file":str(val_path),
                      "test_file":str(test_path),"model_dir":str(args.model_dir)}}
    if task=="multitask":
        y=pred["is_vul"]; valid=(y==1)&(pred["score_mask"]==1)
        truth=(y==1)&(np.round(pred["score"]*10,6)>=7); blocked=(pred["output"]>=threshold)&(np.round(pred["severity"]*10,6)>=7)
        train=load_frame(train_path,None,task,vulnerable_only); train_valid=(train.is_vul==1)&(train.score_mask==1)
        valid_frame=test.loc[valid].reset_index(drop=True)
        score_diagnostics,true_class,predicted_class=vulnerable_score_diagnostics(
            valid_frame,pred["score"][valid],pred["severity"][valid],args.bootstrap_iterations,args.seed)
        triage_basic=regression_metrics(pred["score"][valid],pred["severity"][valid])
        binary=classification(y.astype(int),pred["output"],threshold)
        binary["majority_baseline"]=binary_baseline(train.is_vul.to_numpy().astype(int),y.astype(int))
        results.update(binary_detection=binary,
            cvss_triage={**triage_basic,"vulnerable_only":triage_basic,
                "constant_baselines":regression_baselines(train.loc[train_valid,"score"].to_numpy(),pred["score"][valid]),
                **score_diagnostics},
            cicd_gate={"threshold_score":.7,"precision":json_float(precision_score(truth,blocked,zero_division=0)),
                "recall":json_float(recall_score(truth,blocked,zero_division=0)),
                "f1":json_float(f1_score(truth,blocked,zero_division=0)),
                "ground_truth_high_critical":int(truth.sum()),"predicted_blocks":int(blocked.sum())})
        write_multitask_predictions(args.model_dir/"test_predictions.csv",test,pred,threshold)
    elif task=="single_vul":
        train=load_frame(train_path,None,task,vulnerable_only)
        results["binary_detection"]=classification(pred["is_vul"].astype(int),pred["output"],threshold)
        results["binary_detection"]["majority_baseline"]=binary_baseline(
            train.is_vul.to_numpy().astype(int),pred["is_vul"].astype(int))
        write_binary_predictions(args.model_dir/"test_predictions.csv",test,pred["is_vul"],pred["output"],threshold)
    elif task=="single_score":
        baseline_train=load_frame(train_path,None,task,vulnerable_only)
        valid=(pred["is_vul"]==1)&(pred["score_mask"]==1)
        diagnostic_frame=test.loc[valid].reset_index(drop=True)
        diagnostics,true_class,predicted_class=vulnerable_score_diagnostics(
            diagnostic_frame,pred["score"][valid],pred["output"][valid],args.bootstrap_iterations,args.seed)
        overall=regression_metrics(pred["score"],pred["output"])
        vulnerable_metrics=regression_metrics(pred["score"][valid],pred["output"][valid])
        if vulnerable_only:
            baselines=regression_baselines(baseline_train["score"].to_numpy(),pred["score"])
            results["score_regression"]={"overall":overall,"vulnerable_only":vulnerable_metrics,
                "constant_baselines":baselines,**diagnostics}
        else:
            train_valid=(baseline_train.is_vul==1)&(baseline_train.score_mask==1)
            results["score_regression"]={"overall":overall,"vulnerable_only":vulnerable_metrics,
                "constant_baselines":{
                    "overall":regression_baselines(baseline_train["score"].to_numpy(),pred["score"]),
                    "vulnerable_only":regression_baselines(
                        baseline_train.loc[train_valid,"score"].to_numpy(),pred["score"][valid])},
                **diagnostics}
        all_true_class=score_severity(pred["score"]); all_predicted_class=score_severity(pred["output"])
        write_score_predictions(args.model_dir/"test_predictions.csv",test,pred["score"],pred["output"],
                                all_true_class,all_predicted_class)
    else:
        vulnerable_only=task=="single_severity_vuln"; names=SCORE_SEVERITY_NAMES if vulnerable_only else SEVERITY_NAMES
        target=pred["severity"].astype(int); train=load_frame(train_path,None,task,vulnerable_only)
        results["severity_classification"]={**severity_metrics(target,pred["output"],vulnerable_only),
            "majority_baseline":severity_baseline(train.severity.to_numpy(),target,len(names),names)}
        write_severity_predictions(args.model_dir/"test_predictions.csv",test,target,pred["output"],names)
    (args.model_dir/"test_results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2),flush=True)

if __name__=="__main__": main()
