"""Phase12 user-revised final-commitment v2: blind preparation and extraction.

No gold or historical extraction/score is read by extraction commands.
Semantic cases are left pending for actual full-output blinded review.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import json
from pathlib import Path
import random
import re
import sys

from tflt.loopscope.phase12_data import choice_identity, native_payload
from tflt.loopscope.phase12_pipeline import load_inputs

REPO = Path(__file__).resolve().parents[2]
OLD = REPO.parent / "资产/报告/phase12/gate_e_c1_partial_20261027T0215Z/blind_partial_seal.jsonl"
INPUT = REPO.parent / "资产/数据/phase12/gate_a_20261026T0910Z/package/inference"
RULE = "Phase12-final-commitment-v2.0-D13-adapted"


def read(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    with Path(path).open("x") as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def prepare(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    for d in ("blind","private","review","sealed"):
        (root/d).mkdir()
    inputs=load_inputs(INPUT)
    raw=read(OLD)
    assert len(raw)==16123
    selected=[r for r in raw if r["benchmark"]!="math500"]
    assert len(selected)==13623
    random.Random(2026102702).shuffle(selected)
    blind,join=[],[]
    for index,r in enumerate(selected,1):
        item_id="V%05d"%index
        row=inputs[r["canonical_index"]]
        assert row["identity"]==r["identity"]
        spec=row["answer_spec"]
        if spec["kind"]=="choice":
            spec={"kind":"native_choice","options":[dict(label=a,text=t) for a,t in zip("ABCD",row["options"])]}
        blind.append(dict(id=item_id,output=r["raw_completion"],answer_spec=spec))
        join.append(dict(id=item_id,identity=r["identity"],canonical_index=r["canonical_index"],
                         cell_key=r["cell_key"],benchmark=r["benchmark"],task=r["task"]))
    write(root/"blind/all.jsonl",blind)
    write(root/"private/join.jsonl",join)
    write(root/"private/preparation.jsonl",[dict(utc=stamp(),n=len(blind),
          stripped=["gold","old_extraction","correct","cell","config","canonical_index"],
          disclosure="Historical v1 aggregate/results were seen; v2 is a post-v1 user revision. New extraction reads anonymous view only.")])
    print(json.dumps(dict(n=len(blind),kinds=dict(Counter(r["answer_spec"]["kind"] for r in blind)))))


def clean(text):
    text=text.strip().replace("**","").replace("__","").strip("`$ :✅✔✓ ")
    text=re.sub(r"[.!。]+$","",text).strip()
    text=text.strip("`$✅✔✓ ")
    return text


def typed(payload,spec):
    text=clean(payload)
    if spec["kind"]=="native_choice":
        boxed=re.fullmatch(r"\\boxed\{\s*([A-Za-z])\s*\}",text)
        if boxed:
            text="("+boxed[1].upper()+")"
        bare=re.fullmatch(r"\(?\s*([A-Za-z])\s*\)?",text)
        if bare:
            text="("+bare[1].upper()+")"
        parsed=choice_identity(text,spec["options"])
        # Typed unmatched text is preserved by the v1 source-defect supplement,
        # but automated v2 never guesses a semantic option from arbitrary prose.
        return parsed
    if spec["kind"]=="signed_integer":
        if re.fullmatch(r"[+-]?\d+",text):
            return dict(status="ok",kind="signed_integer",value=str(int(text)))
        return dict(status="invalid_answer",kind=None,value=None)
    boxed=re.fullmatch(r"\\boxed\{(.*)\}",text)
    if boxed:
        text=boxed[1].strip()
    return native_payload(text,spec)


def auto(row):
    text,spec=row["output"],row["answer_spec"]
    # Standalone explicit-final lines and BBH's authored final-answer clause.
    rx=re.compile(r"(?im)^[ \t#>*✅✔✓]*(?:\*\*)?(?:(?:final\s+)?answer|final\s+choice|conclusion)"
                  r"\s*(?:\*\*)?\s*(?::|is\b)\s*(?:\n[ \t]*)?([^\n]+)$|"
                  r"(?i:(?:So,? |Therefore,? |Thus,? )?(?:the )?(?:correct )?answer is)\s*:?\s+([^\n]+)")
    candidates=[]
    for m in rx.finditer(text):
        group=1 if m[1] is not None else 2
        parsed=typed(m[group],spec)
        candidates.append((m.start(),m.end(),parsed,m[group]))
    # A final bare/boxed answer is safe only when the complete terminal line
    # consists of the native answer, without explanatory or conditional prose.
    end=len(text.rstrip())
    start=text.rfind("\n",0,end)+1
    last=text[start:end]
    parsed=typed(last,spec)
    is_typed=parsed.get("status")=="ok" and parsed.get("kind",spec["kind"])!="text"
    if is_typed:
        candidates.append((start,end,parsed,last))
    good=[c for c in candidates if c[2].get("status")=="ok" and c[2].get("kind")!="text"]
    if not good:
        return None
    final=good[-1]
    # Do not silently take a late candidate over an unresolved earlier explicit
    # commitment. Differing/invalid clauses require contextual review.
    identities={(c[2].get("kind",spec["kind"]),c[2].get("value")) for c in good}
    if len(identities)!=1:
        return None
    # A standalone final answer may follow explanatory conclusion prose. Other
    # marked clauses must not contain a competing labelled commitment. Leading
    # labels with attached option text still require exact text agreement.
    for c in candidates:
        if c[2].get("status")=="ok" and c[2].get("kind")!="text":
            continue
        if spec["kind"]!="native_choice":
            return None
        payload=clean(c[3])
        lead=re.match(r"^\(?([A-Za-z])\)?(?:\s|[.,:;—-]|$)",payload)
        if lead:
            label=lead[1].upper()
            if label!=final[2].get("value"):
                return None
            remainder=payload[lead.end():].lstrip(" ,.:;—-")
            if remainder and not re.match(r"(?i)^(?:because|since|as |which |it |this |that )",remainder):
                return None
        else:
            labels=re.findall(r"\(([A-Za-z])\)",payload)
            if labels and any(label.upper()!=final[2].get("value") for label in labels):
                return None
            if re.search(r"(?i)\b(?:maybe|or|not|uncertain|cannot)\b",payload):
                return None
    if clean(text[final[1]:]):
        return None
    if final[2].get("kind")=="text":
        return None
    # Sentences explicitly announcing corrections, uncertainty or conflicts are
    # routed to semantic review rather than resolved by surface matching.
    if re.search(r"(?i)\b(?:correction|retract|I was wrong|I made (?:a|an) mistake)\b",text):
        return None
    p=final[2]
    return dict(id=row["id"],rule_version=RULE,selected_kind=p.get("kind",spec["kind"]),
                selected_value=p["value"],type="CLEAR_FORMAT_SAFE_FINAL",reason="Consistent explicit native terminal commitment; no semantic remapping.",
                evidence_start=final[0],evidence_end=final[1],evidence=text[final[0]:final[1]],
                method="deterministic_format_safe",reviewer="phase12_v2_extract.auto")


def candidates(root):
    root=Path(root)
    rows=read(root/"blind/all.jsonl")
    accepted,pending=[],[]
    for row in rows:
        result=auto(row)
        (accepted if result else pending).append(result or row)
    write(root/"review/auto.jsonl",accepted)
    write(root/"review/pending.jsonl",pending)
    print(json.dumps(dict(accepted=len(accepted),pending=len(pending),
                     pending_kinds=dict(Counter(r["answer_spec"]["kind"] for r in pending)))))


def synthetic():
    spec=dict(kind="native_choice",options=[dict(label=a,text=t) for a,t in zip("ABCD",["red","blue","green","white"])])
    for text,value in [("Reasoning.\nAnswer: D","D"),("Reasoning.\nAnswer: (b)","B"),
                       (r"\boxed{C}","C"),("So the answer is (A).","A")]:
        result=auto(dict(id="S",output=text,answer_spec=spec))
        assert result and result["selected_value"]==value,(text,result)
    for text in ["Maybe B or C", "Answer: A\nAnswer: B", "Answer: A is blue", "If necessary choose B"]:
        assert auto(dict(id="S",output=text,answer_spec=spec)) is None,text
    print("synthetic format-safe tests passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("command",choices=["prepare","candidates","synthetic"])
    p.add_argument("--root")
    a=p.parse_args()
    if a.command=="synthetic":synthetic()
    else:{"prepare":prepare,"candidates":candidates}[a.command](a.root)
