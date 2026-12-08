"""Prepare a prospective remainder; dispatch only after packing canary validation."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
panel = [json.loads(line) for line in (ROOT / 'panel.jsonl').read_text().splitlines()]
prior = ROOT.parent / 'canary1_20261102T102729Z'
assert json.loads((prior / 'verification/summary.json').read_text())['valid_pairs'] == 4
retained = json.loads((prior / 'pairs.json').read_text())
pending = json.loads((ROOT / 'pairs.json').read_text())
key = lambda p: (p['panel_index'], p['identity'], p['cell_key'])
excluded = {key(p) for p in retained + pending}
assert len(excluded) == 8
remaining = [dict(panel_index=p['panel_index'], identity=p['identity'], cell_key=a)
             for p in panel for a in ('Native','LoopK2','C2','A','B','B-MN')
             if (p['panel_index'],p['identity'],a) not in excluded]
assert len(remaining) == 3832 and len({key(p) for p in remaining}) == 3832
with (ROOT / 'prospective_remainder.json').open('x') as f:
    json.dump({'status':'NOT_DISPATCHED_REQUIRES_PACKING_CANARY_VALIDATION',
               'retained_pairs':retained,'pending_pairs':pending,'pairs':remaining}, f, indent=2)
print('Prospective remainder3832; pending4 must validate before dispatch.')
