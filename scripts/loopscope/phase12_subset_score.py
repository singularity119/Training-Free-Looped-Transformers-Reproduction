#!/usr/bin/env python3
"""Score a declared portion of the reduced panel using sealed decisions."""
import argparse
import json
from pathlib import Path
from tflt.loopscope.phase12_followup_acquisition import load_inputs
from tflt.loopscope.phase12_subset_scoring import run, PURE, CODE
from tflt.loopscope.phase12_followup_scoring import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('inference', 'seal', 'records', 'scoring-root', 'output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--mode', choices=('pure','code'), required=True)
    p.add_argument('--python-autologi')
    p.add_argument('--python-lcb')
    p.add_argument('--work')
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    sandbox = None
    if args.mode == 'code':
        from tflt.loopscope.phase12_followup_scoring_namespace import NamespaceSandbox
        sandbox = NamespaceSandbox(args.scoring_root, python_autologi=args.python_autologi,
                                   python_lcb=args.python_lcb, work_root=Path(args.work)/'sandboxes')
        probe = sandbox.probe()
        write_json(Path(args.work)/'isolation_probe.json', probe)
        if probe.get('isolation_verified') is not True:
            raise RuntimeError('deployment_isolation_probe_failed')
    elif args.workers != 1:
        p.error('pure scoring is single stream')
    result = run(load_inputs(args.inference), args.seal, args.records, args.scoring_root,
                 args.output, PURE if args.mode == 'pure' else CODE, sandbox, args.workers)
    print(json.dumps({'complete':result['complete'],'groups':result['groups']},ensure_ascii=False),flush=True)
    return 0 if result['complete'] else 3


if __name__ == '__main__':
    raise SystemExit(main())
