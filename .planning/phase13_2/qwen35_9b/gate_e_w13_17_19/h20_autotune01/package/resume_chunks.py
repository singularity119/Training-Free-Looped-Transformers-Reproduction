"""Split each original rank's chunks among three workers on the same GPU."""
import json


def assignment(rank, count, workers_per_gpu):
    indices = range(rank % 8, count, 8)
    for off in range(8 * (rank // 8), len(indices), 8 * workers_per_gpu):
        members = list(indices[off:off + 8])
        yield f'r{rank % 8:02d}-i{members[0]:04d}-rows.jsonl', members


def recover(path, members, base, validate):
    found = {}
    try:
        handle = path.open('rb')
    except FileNotFoundError:
        return found
    with handle:
        for line in handle:
            try:
                record = json.loads(line)
                index = record['pair_index'] - base
                if index in members:
                    validate(record, index)
                    found.setdefault(index, record)
            except (ValueError, KeyError, IndexError, TypeError):
                continue
    return found
