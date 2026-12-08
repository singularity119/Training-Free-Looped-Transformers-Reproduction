"""Materialize the MDL upload directory and the separately mounted SFA package."""
import argparse
import json
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent
ROUND = HERE.parent.parent
ORIGINAL = ROUND.parent / "sfa_round1_20261118" / "attempts/formal_20261118115717/package"
MOUNT = Path("/data/oss_bucket_0/deltalake/other_sample")
MODEL_KEY = "users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507"
PROFILE = "nebula_pytorch260_l20z_cu128"


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"historical deployment source no longer matches: {old!r}")
    return text.replace(old, new, 1)


def adapt_runtime(root):
    code = root / "runtime/scripts/loopscope"
    model_module = root / "runtime/src/tflt/loopscope/phase13_gpqa_retest.py"
    model_module.write_text(replace_once(model_module.read_text(), "/jindofs_temp/" + MODEL_KEY,
                                         str(MOUNT / MODEL_KEY)))
    loader = code / "phase13_gpqa_retest_worker.py"
    src = replace_once(loader.read_text(),
        "{'cu121': ('2.3.1+cu121', '12.1'), 'cu128': ('2.10.0+cu128', '12.8')}",
        repr({PROFILE: ("2.6.0", "12.8")}))
    src = replace_once(src, "(torch.__version__, torch.version.cuda) == expected[profile]",
                       "(torch.__version__.split('+')[0], torch.version.cuda) == expected[profile]")
    src = replace_once(src, "'A100' in torch.cuda.get_device_name(0).upper(), 'one A100 visible",
                       "'L20Z' in torch.cuda.get_device_name(0).upper(), 'one L20Z visible")
    src = replace_once(src, "    tokenizer = AutoTokenizer.from_pretrained",
        "    require(importlib.metadata.version('tokenizers') == '0.21.1', 'tokenizers version differs')\n"
        "    tokenizer = AutoTokenizer.from_pretrained")
    src = replace_once(src, "torch_file=torch.__file__,", "torch_file=torch.__file__, "
                       "tokenizers=importlib.metadata.version('tokenizers'),")
    loader.write_text(src)
    worker = code / "sfa_worker.py"
    src = replace_once(worker.read_text(), 'Path(LEGACY_MODEL_DIR), "cu121"',
                       f'Path(LEGACY_MODEL_DIR), "{PROFILE}"')
    src = replace_once(src, 'directory = root / "output" / f"worker-{rank}"',
                       'directory = Path(os.environ["SFA_OUTPUT_ROOT"]) / f"worker-{rank}"')
    src = replace_once(src, "            if work:\n", '''            from nebula_resume import resume_work
            work, resume = resume_work(root, Path(LEGACY_MODEL_DIR), rank, work)
            write_json(directory / "resume.json", resume)
            if work:
''')
    src = replace_once(src, "                completed += 1", '''                if completed == 0:
                    write_json(directory / "first_record.json", dict(active, rank=rank))
                completed += 1''')
    src = replace_once(src, "dict(completed=completed, assigned=len(work))",
                       'dict(completed=completed, assigned=len(work), '
                       'verified_previous=resume["verified_previous"], assigned_before_resume=resume["assigned_before_resume"])')
    worker.write_text(src)
    shutil.copyfile(HERE / "nebula_resume.py", root / "runtime/src/nebula_resume.py")
    verifier = (ROUND / "code/verify_readback.py").read_text()
    # The standalone verifier otherwise resolves a Mac-only default on import.
    verifier = replace_once(verifier,
        'ROUND.parents[3] / "资产/数据/phase12/gate_b_20261026T1040Z/tokenizer/tokenizer.json"',
        f'Path({str(MOUNT / MODEL_KEY / "tokenizer.json")!r})')
    (root / "runtime/src/sfa_verify.py").write_text(verifier)


def adapt_launcher(root):
    # Preserve historical staging, per-rank placement, signals, deadlines and write boundaries.
    src = (ORIGINAL / "bootstrap.py").read_text()
    start = src.index('    output = root / "output"\n')
    end = src.index('    tmp = Path(tempfile.mkdtemp', start)
    src = src[:start] + '''    sys.path.insert(0, str(root / "runtime/src"))
    from nebula_resume import claim_generation
    output, evidence, state = claim_generation(root, node, min(deadline, started + 120))
''' + src[end:]
    src = replace_once(src, 'children = {}', '''env.update(SFA_OUTPUT_ROOT=str(output),
               SFA_GENERATION=str(state["generation"]), SFA_NODE=str(node))
    children = {}''')
    start = src.index('        phase = "setup"\n')
    end = src.index('        phase = "workers"\n', start)
    src = src[:start] + '''        import importlib.metadata
        write_json(evidence / "environment.json", dict(
            runtime_profile=config["runtime_profile"], interpreter=sys.executable,
            torch=importlib.metadata.version("torch"), transformers=importlib.metadata.version("transformers"),
            tokenizers=importlib.metadata.version("tokenizers"), dependencies="MDL pytorch260 + requirements.txt"))
''' + src[end:]
    src = replace_once(src, 'source, venv = tmp / "runtime", tmp / "venv"', 'source = tmp / "runtime"')
    # MDL can install requirements into the platform interpreter's user site or
    # an existing PYTHONPATH. Preserve both for the packed child interpreters.
    src = replace_once(src, 'PYTHONPATH=str(source / "src"), PYTHONNOUSERSITE="1"',
                       'PYTHONPATH=os.pathsep.join(filter(None, (str(source / "src"), os.getenv("PYTHONPATH"))))')
    src = replace_once(src, 'args = [str(venv / "bin/python"), str(worker)',
                       'args = [sys.executable, str(worker)')
    (root / "bootstrap.py").write_text(src)


def load_missing(path, config):
    requested = json.loads(path.read_text())
    if not isinstance(requested, list) or not requested:
        raise ValueError("missing_keys must be a nonempty list of bench/identity/group triples")
    selected = set()
    for value in requested:
        if not isinstance(value, list) or len(value) != 3 or any(not isinstance(k, str) for k in value):
            raise ValueError("invalid missing key triple")
        selected.add(tuple(value))
    permitted = set()
    for panel in (ORIGINAL / "inputs").glob("*.jsonl"):
        with panel.open() as stream:
            for line in stream:
                row = json.loads(line)
                permitted.update((row["bench"], row["identity"], g["group_id"]) for g in config["cells"])
    if len(selected) != len(requested) or not selected <= permitted:
        raise ValueError("missing key list contains duplicate or unknown keys")
    report_path = path.with_name("verification.json")
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if (report["mode"] != "formal" or report["expected"] != 34608 or
                report["missing_count"] != len(selected) or
                report["unique_valid"] + len(selected) != report["expected"]):
            raise ValueError("missing keys do not match the formal readback counts")
    return requested


def build(run, missing=None):
    config = json.loads((ORIGINAL / "config.json").read_text())
    for cell in config["cells"]:
        cell["k"] = 3
    keys = load_missing(missing, config) if missing else None
    run = run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    package, mounted = run / "package", run / "mount_package"
    key = "users/557030/tflt/phase13/sfa_k3_20261119_nebula/" + run.name
    mount_root = MOUNT / key
    package.mkdir()
    mounted.mkdir()
    shutil.copyfile(HERE / "nebula_entry.py", package / "nebula_entry.py")
    write_json(package / "run.json", dict(mount_root=str(mount_root)))
    write_json(package / "cluster.json", dict(worker=dict(cpu=8000, gpu=800, memory=500000)))
    (package / "requirements.txt").write_text("transformers==4.51.3\ntokenizers==0.21.1\n"
                                             "huggingface-hub==0.30.2\nsafetensors==0.5.3\n")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ORIGINAL / "runtime", mounted / "runtime", ignore=ignore)
    shutil.copytree(ORIGINAL / "inputs", mounted / "inputs", ignore=ignore)
    adapt_runtime(mounted)
    adapt_launcher(mounted)
    for name, replacements in {
        "sfa_worker.py": [('k=2','k=3'), ('"k":2','"k":cell["k"]'), ('else 2)', 'else cell["k"])')],
        "sfa_runtime.py": [('k != 2','k != 3'), ('K2','K3')],
    }.items():
        file, = mounted.rglob(name)
        source = file.read_text()
        for old, new in replacements:
            assert old in source
            source = source.replace(old,new)
        file.write_text(source)
    if (config["mode"], config["cards"], config["packing"], config["max_new_tokens"],
        config["missing_only"]) != ("formal", 16, 5, 8192, False):
        raise ValueError("historical SFA production package differs")
    config.update(root=str(mount_root), output=str(mount_root / "output"), model_dir=str(MOUNT / MODEL_KEY),
                  runtime_profile=PROFILE, platform="nebula", node_count=2, cards_per_node=8,
                  output_scope="independent_nebula_replica", expected_unique_keys=34608,
                  missing_only=keys is not None, attempt_expected_keys=len(keys) if keys else 34608)
    if keys is not None:
        write_json(mounted / "missing_keys.json", keys)
    write_json(mounted / "config.json", config)
    deployment = dict(package=str(package), mount_package=str(mounted), mount_root=str(mount_root),
                      oss_root="oss://sampool-bucket/deltalake/other_sample/" + key,
                      model_oss="oss://sampool-bucket/deltalake/other_sample/" + MODEL_KEY,
                      source_package=str(ORIGINAL), runtime_profile=PROFILE, entry="nebula_entry.py",
                      cards=16, nodes=2, cards_per_node=8, packing=5, world=80, expected_unique_keys=34608,
                      attempt_expected_keys=config["attempt_expected_keys"], missing_only=config["missing_only"],
                      missing_keys_source=str(missing.resolve()) if missing else None,
                      generation_roots=["output", "output-g<N>-node<node>"])
    write_json(run / "deployment.json", deployment)
    return deployment


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--missing", type=Path, help="formal readback missing_keys.json")
    args = p.parse_args()
    print(json.dumps(build(args.run, args.missing), ensure_ascii=False))
