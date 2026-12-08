"""Read complete JSONL chunks after OSS mount publication."""
import json
import time


def read_chunk(path, expected_rows):
    for attempt in range(12):
        try:
            with path.open('rb') as handle:
                rows = [json.loads(line) for line in handle]
            if len(rows) == expected_rows:
                return rows
        except (FileNotFoundError, ValueError):
            pass
        if attempt < 11:
            time.sleep(min(2 ** attempt, 8))
    raise IOError(f'{path}: expected {expected_rows} readable records')


def publish_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    if read_chunk(path, 1) != [obj]:
        raise IOError(f'{path}: completion record differs')
