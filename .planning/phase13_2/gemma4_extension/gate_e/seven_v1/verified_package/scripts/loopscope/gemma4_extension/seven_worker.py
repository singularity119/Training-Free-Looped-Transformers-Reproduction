"""Run one shard of a confirmed seven-arm Gemma evaluation."""
import argparse
import json
from pathlib import Path
import torch
from acquisition import MODEL_NAMES, setup, write
from evaluation_worker import generate_pair, pairs, validate_record
from tflt.loopscope.phase13_2.evaluation_contract import read_panel

def main():
    p = argparse.ArgumentParser()
    for flag in ("checkpoint","manifest","inputs","output-dir"):
        p.add_argument("--"+flag, type=Path, required=True)
    for flag in ("window-start","worker-count","worker-index"):
        p.add_argument("--"+flag,type=int,required=True)
    p.add_argument("--prior-root",action="append",type=Path,default=[])
    p.add_argument("--mode",choices=["full"],required=True)
    p.add_argument("--gpu-model",choices=["L20Z"],required=True)
    a=p.parse_args()
    manifest=json.loads(a.manifest.read_text())
    window,=manifest["windows"]
    binding=manifest["runtime_binding"]
    a.model=next(k for k,v in MODEL_NAMES.items() if v==binding["model_name"]==manifest["model"])
    assert window["window"]==[a.window_start,a.window_start+4]
    rows=read_panel(a.inputs)
    cells=window["configurations"]
    frozen=json.loads((a.manifest.parent/"seven.json").read_text())
    assert cells==[dict(c,window=window["window"] if c["k"] else None) for c in frozen]
    work=pairs(rows,cells)
    assert len(work)==window["total_pairs"]==15001
    assigned={i:(c,r) for i,c,r in work if i%a.worker_count==a.worker_index}
    by_key={(r["identity"],c["name"]):i for i,(c,r) in assigned.items()}
    dest=a.output_dir/"records"
    dest.mkdir(parents=True,exist_ok=False)
    retained=set()
    candidates=json.loads((a.manifest.parent/"prior_paths.json").read_text()) if a.model=="e4b" and a.window_start==17 else {}
    paths=[Path(path) for i in assigned for path in candidates.get(str(i),[])]
    for root in a.prior_root:
        paths.extend(sorted((root/"records").glob("*.json")))
    for path in paths:
        try:
            record=json.loads(path.read_text())
            i=by_key.get((record["identity"],record["config_name"]))
            if i is None or i in retained: continue
            cell,row=assigned[i]
            if record["provenance"]["binding"]!=binding: continue
            validate_record(record,row,cell,a.window_start,record["pair_index"],a.model,manifest["model"])
        except (ValueError,KeyError,TypeError):
            continue
        record.update(prior_path=str(path),prior_pair_index=record["pair_index"],pair_index=i)
        write(dest/f"{i:06d}.json",record)
        retained.add(i)
    write(a.output_dir/"resume.json",dict(valid_pair_indices=sorted(retained)))
    torch.manual_seed(manifest["model_seed"])
    model,tokenizer,_,runtime=setup(a,binding)
    provenance=dict(binding=binding,runtime=runtime,manifest=str(a.manifest),mode="full")
    for i,(cell,row) in assigned.items():
        if i in retained: continue
        record=generate_pair(model,tokenizer,row,cell,a.window_start,i,provenance)
        write(dest/f"{i:06d}.json",record)
    write(a.output_dir/"summary.json",dict(status="COMPLETE",assigned=len(assigned),reused=len(retained)))

if __name__=="__main__":
    main()
