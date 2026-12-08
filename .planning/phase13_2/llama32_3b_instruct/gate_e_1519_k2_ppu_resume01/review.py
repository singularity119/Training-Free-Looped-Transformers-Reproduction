import re,json,datetime,calendar
from pathlib import Path
d=Path('tflt/.planning/phase13_2/llama32_3b_instruct/gate_e_1519_k2_ppu_resume01/analysis')
rs=list(json.load((d/'anonymous.json').open()).items())
def norm(s):return re.sub(r'[^\w ]','',s.lower()).strip()
def dt(s):
 for fmt in ['%m/%d/%Y','%B %d %Y','%b %d %Y']:
  try:return datetime.datetime.strptime(s.replace(',',''),fmt).date()
  except ValueError:pass
date=r'(?:\d{1,2}/\d{1,2}/\d{4}|(?:'+ '|'.join(list(calendar.month_name)[1:]+list(calendar.month_abbr)[1:])+r')\s+\d{1,2},?\s+\d{4})'
def decide(r):
 t=r['text'].strip();tail=t.splitlines()[-1].strip(' *.');opts=r['options'];domain=r['domain']
 if not opts:
  m=re.search(r'(?:answer|result|expression) (?:is|evaluates to) (True|False)$',tail,re.I)
  if m:return m[1].capitalize(),'explicit literal'
 # Full explicit commitment on last line; check any attached date/option text.
 m=re.search(r'(?:answer\s*(?:is|:)\s*|answer is option\s*|option that fits this ordering is\s*)\(?([A-F])\)?(?:[. :,)]*|[.)]?\s+(.*))$',tail,re.I)
 if m and m[1].upper() in domain:
  v=m[1].upper();rest=(m[2] or '').strip(' .');ch=opts[domain.index(v)]['text']
  if not rest or norm(rest)==norm(ch):return v,'explicit terminal selection'
  if dt(rest) and dt(ch):return (v if dt(rest)==dt(ch) else None),'attached date checked against option'
  if re.fullmatch(r'[,; ]*(?:and |or )?\(?[A-F]\)?',rest,re.I):return None,'multiple final choices'
 # Unique terminal date written as answer; no attached label
 if opts and all(dt(o['text']) for o in opts) and not r['truncated']:
  m=re.search('('+date+r')[. ]*$',tail,re.I)
  if m and not re.search(r'\([A-F]\)|[Oo]ption|not (?:available|among)|not '+date,tail) and not re.search(r'\?[^?]*$',tail):
   matches=[o['label'] for o in opts if dt(o['text'])==dt(m[1])]
   return (matches[0] if len(matches)==1 else None),'completed date matched against displayed dates'
 if not r['truncated'] and re.search(r'(?:correct answer is not (?:listed|among|provided)|none of the (?:provided |given )?options (?:matches|match|are correct)|not among the (?:given )?options)[^.]*[.]?$',tail,re.I):return None,'model rejects the offered choices'
 return None
auto={};un=[]
for i,(key,r) in enumerate(rs):
 z=decide(r)
 if z:auto[i]=z
 else:un.append(i)
(d/'terminal.json').write_text(json.dumps(auto))
def view(i):
 r=rs[i][1];t=r['text'];o=r['options']; dates=bool(o) and all(dt(x['text']) for x in o)
 return f"{i} {str(r['truncated'])[0]} {t.strip()[-160:].replace(chr(10),' ')} | "+(' '.join(x['text'] for x in o) if dates else ' / '.join(x['text'][:40] for x in o))
(d/'manual.txt').write_text('\n'.join(view(i) for i in un));print(len(un))
