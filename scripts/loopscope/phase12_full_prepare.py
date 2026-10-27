"""Gate D download and anonymous extraction preparation; never opens gold."""
import argparse
import concurrent.futures
import importlib.util
import json
from pathlib import Path
import random
import subprocess
from collections import Counter

from phase12_v2_extract import read, write, stamp, auto, synthetic, RULE, INPUT
from tflt.loopscope.phase12_pipeline import load_inputs, CELLS, COUNTS, BENCHMARKS

REPO=Path(__file__).resolve().parents[2]
E=REPO.parent/'资产/报告/phase12/gate_e_v2_c1_20261027_r1'
BASE='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_c/c2_20261027T013308Z/sealed/'

def dump(p,x):
    with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2)

def helper(name,file):
    spec=importlib.util.spec_from_file_location(name,E/'review'/file)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def download(root):
    dest=root/'acquisition';dest.mkdir()
    files=['phase_seal.json']+[b+s for b in BENCHMARKS for s in ('_seal.json','_sealed.jsonl')]
    def one(file):
        cmd=['/Users/singularity/.local/bin/ossutil','cp',BASE+file,str(dest/file),'--quiet','--endpoint','oss-cn-zhangjiakou.aliyuncs.com','--retry-times','0','--connect-timeout','5','--read-timeout','60']
        result=subprocess.run(cmd,capture_output=True,text=True)
        if result.returncode:raise RuntimeError((file,result.returncode,result.stderr))
        return dict(command=cmd,exit_code=0,bytes=(dest/file).stat().st_size)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:receipt=list(pool.map(one,files))
    dump(root/'download_receipt.json',dict(utc=stamp(),files=receipt))

def prepare(root):
    for d in ('blind','private','review','sealed'):(root/d).mkdir()
    inputs=load_inputs(INPUT)
    eb={r['id']:r for r in read(E/'blind/all.jsonl')}
    ed={r['id']:r for r in read(E/'sealed/final_decisions.jsonl')}
    ej=read(E/'private/join.jsonl')
    assert len(eb)==len(ed)==len(ej)==13623
    old={(r['canonical_index'],r['cell_key']):(eb[r['id']],ed[r['id']]) for r in ej}
    assert len(old)==13623
    # Old blind c1 output holds the math raw text; no scored file is read.
    math={}
    oldraw=REPO.parent/'资产/报告/phase12/gate_e_c1_partial_20261027T0215Z/blind_partial_seal.jsonl'
    with oldraw.open() as f:
        for line in f:
            r=json.loads(line)
            if r['benchmark']=='math500':math[(r['canonical_index'],r['cell_key'])]=r
    seen=set();new=[];reused=[];compact=[]
    for b in BENCHMARKS:
        count=0
        with (root/'acquisition'/(b+'_sealed.jsonl')).open() as f:
            for line in f:
                r=json.loads(line);key=(r['canonical_index'],r['cell_key']);row=inputs[key[0]]
                assert key not in seen and r['identity']==row['identity'] and r['benchmark']==b and key[1] in CELLS
                seen.add(key);count+=1
                raw=r['raw_completion']
                keep={k:r[k] for k in ('identity','canonical_index','cell_key','benchmark','task','raw_completion','extraction','end_reason','generated_token_count','elapsed_seconds') if k in r}
                compact.append(keep)
                if key in old:
                    blind,decision=old[key]
                    assert raw==blind['output']
                    reused.append(dict(identity=r['identity'],canonical_index=key[0],cell_key=key[1],decision=decision))
                elif b=='math500':
                    assert raw==math[key]['raw_completion'] and r['extraction']==math[key]['extraction']
                else:
                    assert b=='bbh'
                    new.append((r,row['answer_spec']))
        assert count==COUNTS[b]*5
    assert len(seen)==42915 and len(reused)==13623 and len(math)==2500 and len(new)==26792
    random.Random(2026102709).shuffle(new)
    blind=[];join=[]
    for i,(r,spec) in enumerate(new,1):
        item='D%05d'%i
        blind.append(dict(id=item,output=r['raw_completion'],answer_spec=spec))
        join.append(dict(id=item,identity=r['identity'],canonical_index=r['canonical_index'],cell_key=r['cell_key'],benchmark=r['benchmark'],task=r['task']))
    write(root/'blind/all.jsonl',blind);write(root/'private/join.jsonl',join)
    write(root/'private/e_reused_decisions.jsonl',reused);write(root/'private/compact_raw.jsonl',compact)
    dump(root/'preparation.json',dict(utc=stamp(),records=42915,new=26792,reused_nonmath=13623,reused_math=2500,exact_raw_identity_cell_match=True,gold_access=False,kinds=dict(Counter(r['answer_spec']['kind'] for r in blind))))

def screen(root):
    synthetic()
    choice=helper('choice_screen','choice_script_first.py');choice.synthetic()
    bracket=helper('bracket_screen','bracket_script_first.py');bracket.synthetic()
    accepted=[];pending=[]
    for row in read(root/'blind/all.jsonl'):
        kind=row['answer_spec']['kind']
        if kind=='native_choice':out,_=choice.screen(row)
        elif kind=='bracket_sequence':
            sel,why,_=bracket.classify(row['output'])
            out=None
            if sel:
                out=dict(id=row['id'],rule_version=RULE,selected_kind=kind,selected_value=sel['value'],type='CLEAR_FORMAT_SAFE_FINAL',reason='Reused E script-first native terminal commitment screen; rendered wrappers/whitespace only.',evidence_start=sel['start'],evidence_end=sel['end'],evidence=sel['evidence'],method='deterministic_format_safe',reviewer='E_v2_bracket_screen_reused')
        else:out=auto(row)
        (accepted if out else pending).append(out or row)
    write(root/'review/auto.jsonl',accepted);write(root/'review/pending.jsonl',pending)
    for kind in sorted({r['answer_spec']['kind'] for r in pending}):write(root/'review'/('pending_'+kind+'.jsonl'),[r for r in pending if r['answer_spec']['kind']==kind])
    dump(root/'screening.json',dict(utc=stamp(),auto=len(accepted),pending=len(pending),pending_kinds=dict(Counter(r['answer_spec']['kind'] for r in pending)),pending_characters=sum(len(r['output']) for r in pending),gold_access=False))
    print((root/'screening.json').read_text())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['download','prepare','screen']);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    {'download':download,'prepare':prepare,'screen':screen}[a.command](a.root)
