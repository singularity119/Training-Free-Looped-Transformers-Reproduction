"""Wait for the mechanical watcher's actionable event; never query or use a model."""
import json
from pathlib import Path
import time

P=Path(__file__).resolve().parent
deadline=time.monotonic()+10800
while time.monotonic()<deadline:
    state=json.loads((P/'watch-state.json').read_text())
    events=[dict(event_id=eid,**row) for eid,row in state.get('outbox',{}).items()
            if row.get('status')!='agent_acknowledged' and not (P/('app_bridge_delivered_'+eid+'.json')).exists()]
    if events:
        print(json.dumps({'kind':'watch_event','events':events,'evidence':str(P/'watch-state.json')}),flush=True)
        break
    if not state.get('active',True) and state.get('completion_result'):
        print(json.dumps({'kind':'completion','evidence':str(P/'watch-state.json')}),flush=True)
        break
    time.sleep(5)
else:
    print(json.dumps({'kind':'bridge_timeout','evidence':str(P/'watch-state.json')}),flush=True)
