"""Publish only closed files. Restart scans only committed names."""
import json
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

@contextmanager
def publish(path):
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="sfa_publish_") as local:
        temp = Path(local) / path.name
        with temp.open("x", encoding="utf-8") as stream:
            yield stream
        publish_local(temp, path)

def publish_local(temp, path):
        for attempt in range(5):
            try:
                with temp.open("rb") as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=262144)
                with temp.open("rb") as src, path.open("rb") as dst:
                    for chunk in iter(lambda: src.read(262144), b""):
                        if dst.read(len(chunk)) != chunk:
                            raise IOError(f"readback differs: {path}")
                    if dst.read(1):
                        raise IOError(f"trailing bytes: {path}")
                return
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

def put(path, value):
    with publish(path) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")

def validate(r, row, cell, index, rank, window):
    from tflt.loopscope.phase11_accuracy import termination
    expected = dict(row)
    expected["input_token_ids"] = expected.pop("input_ids")
    expected.update(config=cell, group_id=cell["group_id"], window=window, work_index=index,
                    rank=rank, model_seed=20261104, target_gold_loaded=False)
    expected.update(termination(r["generated_token_ids"], [151645,151643],8192))
    if any(r.get(k) != v for k,v in expected.items()) or not isinstance(r["raw_completion"],str):
        raise ValueError(f"checkpoint differs at pair {index}")
    return r

def finish_shard(group, root, rows, cell, ci, rank, world, generate, window):
    shard = group / f"shard-{rank:03d}.jsonl"
    indices = range(rank,len(rows),world)
    def checked(r,i):
        return validate(r,rows[i],cell,ci*len(rows)+i,rank,window)
    if shard.exists():
        with shard.open() as f:
            for i in indices:
                checked(json.loads(next(f)),i)
            if f.read(): raise ValueError(f"unexpected rows in {shard}")
    else:
        seed = root / "seed" / cell["group_id"] / shard.name
        prior = {}
        if seed.exists():
            with seed.open() as f:
                for line in f:
                    r = json.loads(line)
                    i = r["work_index"]-ci*len(rows)
                    if i not in indices or i in prior: raise ValueError(f"invalid seed index {i}")
                    prior[i] = checked(r,i)
        checkpoints = group / "records" / f"{rank:03d}"
        checkpoints.mkdir(parents=True,exist_ok=True)
        with publish(shard) as stream:
            for i in indices:
                checkpoint = checkpoints / f"{i:05d}.json"
                if i in prior:
                    r = prior[i]
                elif checkpoint.exists():
                    r = checked(json.loads(checkpoint.read_text()),i)
                else:
                    r = checked(generate(i),i)
                    put(checkpoint,r)
                stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    put(group/f"done-{rank:03d}.json",dict(rows=len(indices),shard=shard.name))
