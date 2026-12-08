"""Check closed records by content after Jindo exposes them."""
import json
import time


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode()


def read_verified(path, *, payload):
    for attempt in range(10):
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            data = None
        if data is not None:
            matches = data == payload
            if matches:
                return
        if attempt < 9:
            time.sleep(min(2 ** attempt, 8))
    raise IOError(f"closed object failed content verification: {path}")


def publish(path, value):
    payload = encode(value)
    path.write_bytes(payload)
    read_verified(path, payload=payload)


def read_marker(path):
    while True:
        try:
            return json.loads(path.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(3)
