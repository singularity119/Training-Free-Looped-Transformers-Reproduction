import re
def norm(t): return re.sub(r'\s+',' ',t.replace('**','').replace('$','')).strip().rstrip('.').casefold()
def auto(t, choices, truncated):
    if truncated: return None
    if not 2 <= len(choices) <= 26: raise ValueError("option count")
    m=re.search(r'(?im)^\s*(?:\*\*)?Final answer\s*:?\s*(?:\*\*)?\s*\(?([A-Z])\)?(?:\*\*)?\s*([\s\S]*?)\s*$',t)
    # Select terminal marker, not earlier reasoning sections.
    ms=list(re.finditer(r'(?im)^\s*(?:\*\*)?Final answer\s*:?\s*(?:\*\*)?\s*\(?([A-Z])\)?(?:\*\*)?\s*',t))
    if not ms: return None
    m=ms[-1]; tail=t[m.end():].strip()
    if m[1] not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(choices)]: return None
    if tail and norm(tail) not in ['',norm(choices[ord(m[1])-65])]: return None
    # An immediately preceding final label with attached contradictory text needs review.
    prev=t[max(0,m.start()-1000):m.start()]
    for q in re.finditer(r'(?im)^\s*Final answer:\s*\(?([A-Z])\)?\s*([^\n]+)',prev):
        other=[i for i,c in enumerate(choices) if norm(q[2])==norm(c)]
        if other and other!=[ord(q[1])-65]: return None
    return dict(predicted_letter=m[1],support=t[m.start():],support_start=m.start(),support_end=len(t))

def strict(t,choices):
    t=t.rstrip()
    line=t.split("\n")[-1]
    m=re.fullmatch(r"Final answer: \(([A-Z])\)",line)
    return m[1] if m and m[1] in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(choices)] else None
