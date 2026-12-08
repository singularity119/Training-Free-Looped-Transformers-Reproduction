"""Split each original rank's chunks among three workers on the same GPU."""
import json


def original_chunks(count):
    for off in range(0,count,32*8):
        for rank in range(32):
            first = off + rank
            if first < count:
                members = list(range(first,min(count,first+32*8),32))
                yield f'r{rank:02d}-i{first:04d}-rows.jsonl', members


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
