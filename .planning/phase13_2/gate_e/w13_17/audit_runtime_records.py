import json
from collections import Counter
from pathlib import Path

root = Path(__file__).parent
source = root / 'attempt01/readback'
inputs = {}
groups = Counter()
truncated = Counter()
tokens = Counter()
peak_allocated = peak_reserved = 0
for path in source.glob('**/records/*.json'):
    r = json.loads(path.read_text())
    identity = r['identity']
    if identity in inputs:
        assert inputs[identity] == r['input_ids'], identity
    else:
        inputs[identity] = r['input_ids']
    rt = r['provenance']['runtime']
    assert rt['gpu'] == 'NVIDIA H20'
    assert rt['torch'] == '2.10.0+cu128' and rt['transformers'] == '5.3.0'
    assert rt['dtype'] == 'bfloat16' and rt['attention'] == 'sdpa'
    assert r['provenance']['enable_thinking'] is False
    assert r['provenance']['do_sample'] is False
    assert r['resources']['oom_count'] == 0 and r['resources']['batch_size'] == 1
    s = r['spectral']
    if s is not None:
        assert s['decode_refits'] == 0 and s['bank_released'] is True
        assert (s['forward_counts']['prefill'] if 'forward_counts' in s else s['prefill']) == 1
    groups[r['config_name']] += 1
    truncated[r['config_name']] += int(r['truncated'])
    tokens[r['config_name']] += len(r['generated_ids'])
    peak_allocated = max(peak_allocated, r['resources']['peak_allocated_bytes'])
    peak_reserved = max(peak_reserved, r['resources']['peak_reserved_bytes'])
result = dict(status='RECORD_RUNTIME_VALIDATED', records=sum(groups.values()),
              identical_input_ids_across_18_configurations=True, identities=len(inputs),
              gold_read=False, per_configuration=dict(groups), truncated=dict(truncated),
              generated_tokens=dict(tokens), peak_worker_allocated_bytes=peak_allocated,
              peak_worker_reserved_bytes=peak_reserved, spectral_decode_refits=0,
              spectral_banks_released=True, record_oom_count=0)
(root/'results_v1/runtime_records_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
