"""Consume the frozen reduced seal; reuse B score_one without re-extraction."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from .phase12_followup_scoring import jsonl, key, require, score_one, write_json
from .phase12_followup_population import validate_expected, SELECTED_COUNTS, ROLLOUTS

SCHEMA = 'loopscope.phase12.followup.subset.scoring.v1'
PURE = ('aime2025', 'zebralogic', 'supergpqa')
CODE = ('autologi', 'livecodebench')


def admit(inputs, manifest):
    require(manifest.get('schema') == SCHEMA and manifest.get('scope') == 'FORMAL_TEST', 'subset seal required')
    require(manifest.get('target_gold_loaded') is False and manifest.get('acquisition_complete') is True
            and manifest.get('all_planned_identities_recorded') is True
            and manifest.get('both_supergpqa_decisions_sealed') is True
            and manifest.get('expected_n') == 17035 and manifest.get('engineering_missing_n') == 0,
            'incomplete blind seal')
    return validate_expected(inputs, manifest['planned_records'], manifest['population_plan'])


def selected_records(path, expected, benchmarks):
    wanted = {key(row): row for row in expected if row['benchmark'] in benchmarks}
    seen = set()
    for row in jsonl(path):
        if row['benchmark'] not in benchmarks:
            continue
        identity = key(row)
        require(identity in wanted and identity not in seen, 'unexpected or duplicate scored identity')
        require(all(row.get(name) == value for name, value in wanted[identity].items()), 'sealed schedule differs')
        require(row.get('target_gold_loaded') is False, 'decision was not blind')
        seen.add(identity)
        # Discard raw tokens/text immediately; scoring consumes the sealed decision only.
        yield {**wanted[identity], 'extraction': row['extraction']}
    require(seen == set(wanted), 'scoring denominator incomplete')


def targets_for(scoring_root, benchmarks, needed):
    targets = {}
    for benchmark in benchmarks:
        for target in jsonl(Path(scoring_root) / (benchmark + '_scoring.jsonl')):
            identity = target['identity']
            if identity in needed:
                require(identity not in targets, 'duplicate scoring target')
                targets[identity] = target
    require(set(targets) == needed, 'target join incomplete')
    return targets


def summarize(scored, expected, benchmarks):
    groups = defaultdict(list)
    for row in scored:
        groups[(row['benchmark'], row['cell_key'])].append(row)
    summary = []
    cells = list(dict.fromkeys(row['cell_key'] for row in expected))
    for benchmark in benchmarks:
        for cell in cells:
            values = groups[(benchmark, cell)]
            n = SELECTED_COUNTS[benchmark] * ROLLOUTS[benchmark]
            require(len(values) == n, 'scored group denominator differs')
            valid = sum(type(row['score'].get('correct')) is bool for row in values)
            correct = sum(row['score'].get('correct') is True for row in values)
            item = dict(benchmark=benchmark, cell_key=cell, planned_n=n, scored_n=valid,
                        correct_n=correct, environment_or_missing_n=n-valid, complete=valid == n,
                        accuracy_percent=100*correct/n if valid == n else None,
                        score_statuses=dict(Counter(row['score'].get('score_status', row['score'].get('status', 'unknown')) for row in values)),
                        score_reasons=dict(Counter(row['score'].get('reason', row['score'].get('score_status', 'unknown')) for row in values)),
                        extraction_statuses=dict(Counter(row['extraction'].get('extraction_status', 'unknown') for row in values)))
            if benchmark == 'aime2025':
                item.update(metric='mean_accuracy_over8_per_question', required_formal_denominator_per_cell=240,
                            pass_at_k_or_vote=False)
            if benchmark == 'zebralogic':
                total = sum(row['score'].get('total_cells', 0) for row in values)
                right = sum(row['score'].get('correct_cells', 0) for row in values)
                item.update(primary='full_grid_accuracy', cell_correct_n=right, cell_total_n=total,
                            auxiliary_cell_accuracy=right/total if total else None)
            if benchmark == 'supergpqa':
                control = [row['score'].get('author_control_correct') for row in values]
                cvalid = sum(type(value) is bool for value in control)
                cright = sum(value is True for value in control)
                item.update(author_control_correct_n=cright, author_control_scored_n=cvalid,
                            author_control_accuracy_percent=100*cright/n if cvalid == n else None,
                            extraction_differences=dict(Counter(row['extraction'].get('divergence_reason') or 'same' for row in values)))
                item['complete'] = item['complete'] and cvalid == n
            summary.append(item)
    baseline = {row['benchmark']: row for row in summary if row['cell_key'] == 'native'}
    for row in summary:
        native = baseline[row['benchmark']]['accuracy_percent']
        row['delta_vs_native_pp'] = row['accuracy_percent']-native if row['accuracy_percent'] is not None and native is not None else None
    return dict(schema=SCHEMA, scope='USER_REDUCED_EXPLORATORY_SUBSAMPLE', groups=summary,
                complete=all(row['complete'] for row in summary), benchmark_pooling=False,
                inference_performed=False, extraction_rerun=False, target_gold_loaded=True)


def run(inputs, seal_path, records_path, scoring_root, output, benchmarks, sandbox=None, workers=1):
    manifest = json.loads(Path(seal_path).read_text())
    lookup = admit(inputs, manifest)
    expected = manifest['planned_records']
    needed = {row['identity'] for row in expected if row['benchmark'] in benchmarks}
    targets = targets_for(scoring_root, benchmarks, needed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    def score(record):
        result = score_one(lookup[record['identity']], record['extraction'], targets[record['identity']], sandbox)
        return {**record, 'score': result, 'extraction_was_blind': True, 'target_gold_loaded': True}

    records = selected_records(records_path, expected, benchmarks)
    scored = []
    with (output / 'scored.jsonl').open('x') as handle:
        if workers == 1:
            results = map(score, records)
            pool = None
        else:
            # NamespaceSandbox makes independent unique per-request roots and cgroups.
            # Only subprocesses execute candidates; these threads dispatch admitted sandboxes.
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(max_workers=workers)
            results = pool.map(score, records)
        try:
            for result in results:
                handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')
                handle.flush()
                scored.append(result)
                if len(scored) % 100 == 0:
                    print(json.dumps({'scored_n':len(scored),'expected_n':sum(SELECTED_COUNTS[b]*ROLLOUTS[b]*5 for b in benchmarks)}), flush=True)
        finally:
            if pool:
                pool.shutdown(wait=True)
    result = summarize(scored, expected, benchmarks)
    result.update(source_seal=str(seal_path), source_records=str(records_path), benchmarks=list(benchmarks),
                  backend='linux_namespace_v1' if sandbox else 'pure_script', workers=workers)
    write_json(output / 'summary.json', result)
    return result
