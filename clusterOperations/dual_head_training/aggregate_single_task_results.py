#!/usr/bin/env python3
"""Build a cross-run metric table and prediction-file index without merging predictions."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from typing import Any

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results_dir", action="append", required=True, type=Path,
                   help="Repeat for every results root to include")
    p.add_argument("--output_dir", required=True, type=Path)
    p.add_argument(
        "--include_strategy",
        action="append",
        choices=("unweighted", "weighted", "focal"),
        help=(
            "Only export the selected balance strategy. Repeat this option to "
            "include more than one strategy. By default, all strategies are exported."
        ),
    )
    p.add_argument("--expected_runs", type=int)
    return p.parse_args()

def read(path): return json.loads(path.read_text(encoding="utf-8"))

def flatten(value:Any,prefix=""):
    out={}
    if isinstance(value,dict):
        for key,child in value.items(): out.update(flatten(child,f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value,list): out[prefix]=json.dumps(value,separators=(",",":"))
    else: out[prefix]=value
    return out

def infer_name(name):
    model="microsoft/codebert-base" if name.startswith("codebert") else "roberta-base" if name.startswith("roberta") else ""
    language="c_cpp" if "c_cpp" in name else "java" if "java" in name else ""
    task="single_vul" if "vul" in name and "vuln_only" not in name else "single_score" if "score" in name else "single_severity" if "severity" in name else ""
    return model,language,task

def classify(task,vulnerable,strategy):
    if strategy=="focal": return "run_new_focal"
    if strategy=="weighted": return "static_weighted_reference"
    if strategy=="unweighted": return "strict_unweighted_keep"
    if task in ("single_vul","single_severity") and not vulnerable: return "static_weighted_reference_legacy"
    return "strict_unweighted_keep_legacy"

def row_for(root,result_path):
    model_dir=result_path.parent; run_dir=model_dir.parent if model_dir.name=="best_model" else model_dir
    result=read(result_path); config_path=model_dir/"training_config.json"
    config=read(config_path) if config_path.is_file() else (result.get("training_config") or {})
    inferred_model,inferred_language,inferred_task=infer_name(run_dir.name)
    task=config.get("task") or result.get("task") or inferred_task
    vulnerable=bool(config.get("vulnerable_only",result.get("vulnerable_only",task=="single_severity_vuln" or "vuln_only" in str(root))))
    strategy=config.get("balance_strategy") or config.get("imbalance_handling") or result.get("balance_strategy")
    if strategy == "none": strategy = "unweighted"
    # Older checkpoints predate the explicit balance_strategy field. Their
    # training setup is known from the experiment audit: all-data vulnerability
    # and severity used static weights; score and vulnerable-only runs did not.
    if not strategy:
        strategy = "weighted" if task in ("single_vul", "single_severity") and not vulnerable else "unweighted"
    model=config.get("model_name",inferred_model); language=config.get("language",inferred_language)
    if not language:
        data_hint=str(config.get("data_dir") or config.get("train_file") or "")
        language="c_cpp" if "c_cpp" in data_hint else "java" if "java" in data_hint else ""
    prediction=model_dir/"test_predictions.csv"
    row={"run_id":f"{root.name}/{run_dir.name}","results_root":str(root),"run_name":run_dir.name,
         "model_name":model,"language":language,"task":task,"vulnerable_only":vulnerable,
         "balance_strategy":strategy,"seed":config.get("seed"),
         "audit_category":classify(task,vulnerable,strategy),"run_path":str(run_dir),
         "test_results_path":str(result_path),"test_predictions_path":str(prediction) if prediction.is_file() else "",
         "has_predictions":prediction.is_file()}
    row.update(flatten(result,"metric")); return row

def write_csv(path,rows,leading):
    columns=leading+sorted(set().union(*(r.keys() for r in rows))-set(leading)); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=columns); writer.writeheader(); writer.writerows(rows)

def main():
    a=arguments(); roots=[p.expanduser().resolve() for p in a.results_dir]
    missing=[str(p) for p in roots if not p.is_dir()]
    if missing: raise SystemExit(f"Missing result directories: {missing}")
    pairs=[(root,path) for root in roots for path in sorted(root.rglob("test_results.json"))]
    if not pairs: raise SystemExit("No test_results.json files found")
    rows=[row_for(root,path) for root,path in pairs]
    if a.include_strategy:
        included=set(a.include_strategy)
        rows=[row for row in rows if row["balance_strategy"] in included]
    if a.expected_runs is not None and len(rows)!=a.expected_runs:
        strategies=", ".join(a.include_strategy or ["all"])
        raise SystemExit(f"Expected {a.expected_runs} runs after strategy filter ({strategies}), found {len(rows)}")
    if not rows: raise SystemExit("No runs remain after applying the strategy filter")
    out=a.output_dir.expanduser().resolve()
    leading=["run_id","model_name","language","task","vulnerable_only","balance_strategy","seed","audit_category",
             "run_path","test_results_path","test_predictions_path","has_predictions"]
    write_csv(out/"metrics_summary.csv",rows,leading)
    prediction_rows=[{key:r[key] for key in leading} for r in rows]
    write_csv(out/"prediction_index.csv",prediction_rows,leading)
    print(f"Wrote {len(rows)} runs to {out/'metrics_summary.csv'} and {out/'prediction_index.csv'}")

if __name__=="__main__": main()
