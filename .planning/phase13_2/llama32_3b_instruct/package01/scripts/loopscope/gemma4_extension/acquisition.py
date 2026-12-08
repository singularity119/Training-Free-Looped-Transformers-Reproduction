#!/usr/bin/env python3
"""Llama Instruct 2507 Native calibration: original-order shards and cached dual probes."""
import argparse
from dataclasses import asdict
import gc
import json
import math
import os
from pathlib import Path
import platform
import time


def write(path, value):
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(encoded + "\n")


def answer_arguments(row):
    spec = row.get("answer_spec", {})
    if spec.get("kind") == "literal":
        return {"answer_kind": "boolean"}
    labels = (spec.get("labels") or [r["label"] for r in spec.get("options", [])]
              or row.get("choice_labels") or list("ABCDEFGHIJ"[:len(row.get("options", []))]))
    if not labels:
        raise ValueError("missing task answer grammar")
    return {"answer_kind": "letter", "allowed_letters": "".join(labels)}


def validate_record(record, row, binding):
    """Serialization/identity checks; numerical forward assertions run on GPU."""
    if record.get("schema_version") != 1 or record.get("model") != "l32":
        raise ValueError("record schema/model drift")
    for key in ("identity", "benchmark", "stratum"):
        if record.get(key) != row[key]:
            raise ValueError("record membership drift: " + key)
    if record.get("model_name") != binding["model_name"] or record.get("target_gold_loaded") is not False:
        raise ValueError("model/label isolation drift")
    if any(k in record for k in ("gold", "target_gold", "correct", "accuracy", "target_answer")):
        raise ValueError("unexpected target/outcome field")
    for key in ("input_ids", "generated_ids"):
        if not isinstance(record.get(key), list) or not record[key] or any(type(x) is not int or x < 0 for x in record[key]):
            raise ValueError("invalid token IDs")
    ids, generated = record["input_ids"], record["generated_ids"]
    if "prompt_tokens" in row and len(ids) != row["prompt_tokens"]:
        raise ValueError("rendered prompt length differs")
    if len(generated) > 8192 or not isinstance(record.get("generated_text"), str):
        raise ValueError("invalid generation length/text")
    eos = binding["eos_token_id"]
    ended = generated[-1] in eos
    if any(x in eos for x in generated[:-1]):
        raise ValueError("generation continued beyond EOS")
    if ended:
        if record.get("truncated") is not False or record.get("stop_reason") != "eos" or record.get("terminal_token_id") != generated[-1]:
            raise ValueError("invalid EOS record")
    elif (len(generated) != 8192 or record.get("truncated") is not True or record.get("stop_reason") != "max_new_tokens" or record.get("terminal_token_id") is not None):
        raise ValueError("invalid budget stop")
    anchor = record["answer_anchor"]
    if anchor["status"] == "ok":
        index = anchor["token_index"]
        if not ended or type(index) is not int or not 0 <= index < len(generated) - 1:
            raise ValueError("invalid answer token index")
        allowed = answer_arguments(row)
        values = ["True", "False"] if allowed["answer_kind"] == "boolean" else allowed["allowed_letters"]
        if anchor.get("value") not in values:
            raise ValueError("answer outside task grammar")
        positions = {"p0": len(ids)-1, "panswer": len(ids)+index-1}
    else:
        if anchor["status"] not in {"truncated", "no_final_commitment", "ambiguous_commitments", "no_terminal_commitment", "unstable_token_boundary"}:
            raise ValueError("unknown missing reason")
        if record.get("panswer") is not None or anchor.get("token_index") is not None or ((anchor["status"] == "truncated") != (not ended)):
            raise ValueError("missing answer improperly substituted")
        positions = {"p0": len(ids)-1}
    for name, position in positions.items():
        value = record[name]
        if value["prediction_position"] != position:
            raise ValueError("probe position drift")
        for metric in ("entropy", "kl_to_final"):
            numbers = value[metric]
            if len(numbers) != 29 or any(type(x) not in (int,float) or not math.isfinite(x) for x in numbers):
                raise ValueError("probe must have 29 finite boundaries")
        if not math.isfinite(value["projection_max_abs"]) or value["projection_max_abs"] < 0:
            raise ValueError("invalid projection error")
    if not isinstance(record.get("resources"), dict) or not isinstance(record.get("provenance"), dict):
        raise ValueError("missing execution provenance")
    return record


def scalar_probe(value, position):
    if value is None:
        return None
    return {"entropy": value["entropy"].reshape(-1).tolist(),
            "kl_to_final": value["kl_to_final"].reshape(-1).tolist(),
            "projection_max_abs": value["projection_max_abs"],
            "prediction_position": int(position),
            "boundary_sequence_lengths": value["boundary_sequence_lengths"],
            "final_logit_softcapping": value["final_logit_softcapping"]}


def render(tokenizer, text, device="cpu"):
    return tokenizer.apply_chat_template([{"role":"user", "content":text}], tokenize=True,
        add_generation_prompt=True, date_string="26 Nov 2026", return_dict=False,
        return_tensors="pt").to(device)


def memory(torch):
    torch.cuda.synchronize()
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "allocated_bytes_at_end": torch.cuda.memory_allocated()}


def setup(args, binding):
    import torch
    import transformers
    from tflt.loopscope.gemma4_extension.probe import RawBoundaryProbe
    if transformers.__version__ != "5.3.0" or torch.__version__.split("+")[0] != "2.10.0":
        raise RuntimeError("frozen runtime differs")
    if torch.cuda.device_count() != 1 or "810" not in torch.cuda.get_device_name() or not str(torch.version.cuda).startswith("13."):
        raise RuntimeError("each worker requires one visible PPU810")
    if args.checkpoint.name != binding["model_name"] or binding["model_name"] != "Llama-3.2-3B-Instruct":
        raise ValueError("frozen checkpoint binding differs")
    if binding["eos_token_id"] != [128001,128008,128009] or binding["pad_token_id"] is not None or binding["suppress_tokens"] != []:
        raise ValueError("frozen generation binding differs")
    runtime = dict(model=args.model, checkpoint=str(args.checkpoint), python=platform.python_version(),
        torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        visible_gpu_count=1, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        worker_index=args.worker_index, worker_count=args.worker_count, batch_size=1, dtype="bfloat16", attention="eager")
    write(args.output_dir / "runtime.json", runtime)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    cls = getattr(transformers, binding["loader_class"])
    model, info = cls.from_pretrained(args.checkpoint, local_files_only=True, dtype=torch.bfloat16,
                                    attn_implementation="eager", output_loading_info=True)
    write(args.output_dir / "loading_info.json", {k:sorted(v) if isinstance(v,set) else v for k,v in info.items()})
    if any(info.values()):
        raise ValueError("checkpoint loading diagnostics not empty")
    model.cuda().eval()
    decoder = model.model
    if model.config.model_type != "llama" or len(decoder.layers) != 28 or decoder.config._attn_implementation != "eager":
        raise ValueError("Llama depth or attention binding differs")
    if model.generation_config.eos_token_id != binding["eos_token_id"] or tokenizer.pad_token_id != binding["pad_token_id"]:
        raise ValueError("Llama terminal token binding differs")
    write(args.output_dir / "profile.json", dict(model_name=binding["model_name"], boundaries=29,
          native_class=type(model).__name__, attention="eager", final_logit_softcapping=None))
    return model, tokenizer, RawBoundaryProbe(decoder.layers, decoder.norm, model.lm_head, None), runtime


def acquire(model, tokenizer, probe, row, binding, provenance, keep_last=False):
    import torch
    from tflt.loopscope.gemma4_extension.probe import generate_native_with_p0, replay_answer_probe, locate_answer
    ids = render(tokenizer, row["user_message"], "cuda")
    if ids.shape[1] != row["prompt_tokens"]:
        raise ValueError("rendered prompt length drift")
    mask = torch.ones_like(ids)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    last, first = [], []
    def observe(index, logits):
        if index == 0:
            torch.cuda.synchronize()
            first.append(time.monotonic()-started)
        if keep_last:
            last[:] = [index, logits.detach().cpu().clone()]
    generated = generate_native_with_p0(model,probe,ids,mask,max_new_tokens=8192,
        eos_token_ids=binding["eos_token_id"],suppress_token_ids=binding["suppress_tokens"],
        step_observer=observe,atol=.02,rtol=.02)
    gen_memory = memory(torch)
    gen_seconds = time.monotonic()-started
    tokens = generated["generated_ids"]
    anchor = locate_answer(tokenizer,tokens,**answer_arguments(row),truncated=generated["truncated"],
                           terminal_token_ids=binding["eos_token_id"])
    torch.cuda.reset_peak_memory_stats()
    replay_start = time.monotonic()
    replay = replay_answer_probe(model,probe,ids,mask,tokens,anchor,atol=.02,rtol=.02)
    replay_memory = memory(torch)
    record = dict(schema_version=1,model="l32",model_name=binding["model_name"],
        **{k:row[k] for k in ("identity","benchmark","stratum")}, input_ids=ids[0].tolist(),prompt_tokens=int(ids.shape[1]),
        generated_ids=tokens,generated_text=tokenizer.decode(tokens,skip_special_tokens=False,
            clean_up_tokenization_spaces=False),stop_reason=generated["stop_reason"],
        terminal_token_id=generated["terminal_token_id"],truncated=generated["truncated"],
        answer_anchor=asdict(anchor),p0=scalar_probe(generated["p0"],ids.shape[1]-1),
        panswer=scalar_probe(replay,None if anchor.token_index is None else ids.shape[1]+anchor.token_index-1),
        resources=dict(generation_seconds=gen_seconds,replay_seconds=time.monotonic()-replay_start,
            prefill_and_p0_seconds=first[0],generation_tokens_per_second=len(tokens)/gen_seconds,
            generation_memory=gen_memory,replay_memory=replay_memory,
            measured_cache_tokens=int(ids.shape[1])+len(tokens)-1,oom_count=0),
        provenance=provenance,target_gold_loaded=False)
    return record,last


def late_shape_check(model,tokenizer,probe,record,last,binding,out):
    """One original-ID cached reference plus a late cached replay, engineering only."""
    import torch
    from tflt.loopscope.gemma4_extension.probe import AnswerAnchor, replay_answer_probe, locate_answer
    ids = torch.tensor([record["input_ids"]],device="cuda")
    mask = torch.ones_like(ids)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    if len(record["generated_ids"]) == 8192 and last:
        tokens = record["generated_ids"]
        anchor = AnswerAnchor("ok",8191)
        expected = last[1]
        kind = "scientific_generation_last_prediction_engineering_replay"
        reference_memory = record["resources"]["generation_memory"]
        reference_seconds = record["resources"]["generation_seconds"]
    else:
        filler = tokenizer.encode(" Let us reason carefully.",add_special_tokens=False)
        tail = tokenizer.encode("\nFinal answer: (A)",add_special_tokens=False)+[binding["eos_token_id"][0]]
        if not filler or len(tail) >= 8192:
            raise ValueError("invalid engineering token sequence")
        tokens = (filler*((8192//len(filler))+1))[:8192-len(tail)]+tail
        anchor = locate_answer(tokenizer,tokens,allowed_letters="A",terminal_token_ids=binding["eos_token_id"])
        if anchor.status != "ok" or anchor.token_index < 8100:
            raise ValueError("synthetic late answer anchor missing")
        expected = None
        with torch.inference_mode():
            output = model(input_ids=ids,attention_mask=mask,use_cache=True,logits_to_keep=1)
            growing = mask
            for index in range(8191):
                growing = torch.cat((growing,growing.new_ones((1,1))),dim=1)
                output = model(input_ids=ids.new_tensor([[tokens[index]]]),attention_mask=growing,
                    past_key_values=output.past_key_values,use_cache=True,logits_to_keep=1)
                if index+1 == anchor.token_index:
                    expected = output.logits[:,-1].detach().cpu().clone()
            if expected is None:
                raise AssertionError("late reference not captured")
            reference_memory = memory(torch)
            reference_seconds = time.monotonic()-started
            del output
        kind = "fixed_teacher_forced_8192_late_semantic_anchor"
    torch.cuda.reset_peak_memory_stats()
    replay_start = time.monotonic()
    replay = replay_answer_probe(model,probe,ids,mask,tokens,anchor,atol=.02,rtol=.02)
    actual = replay["native_logits"].float()
    expected = expected.float()
    torch.testing.assert_close(actual,expected,atol=.02,rtol=.02)
    if not torch.equal(actual.argmax(-1),expected.argmax(-1)):
        raise AssertionError("late reference/replay greedy argmax differs")
    result = dict(kind=kind,scientific_member=False,prompt_tokens=int(ids.shape[1]),
        generated_or_forced_tokens=8192,measured_cache_tokens=int(ids.shape[1])+8191,
        anchor=asdict(anchor),native_replay_max_abs=float((actual-expected).abs().max()),
        native_replay_argmax_equal=True,projection_max_abs=replay["projection_max_abs"],
        reference_memory=reference_memory,late_replay_memory=memory(torch),
        reference_seconds=reference_seconds,replay_seconds=time.monotonic()-replay_start,
        elapsed_seconds=time.monotonic()-started,workers_per_gpu=1,batch_size=1,oom_count=0,
        atol=.02,rtol=.02)
    write(out/"long_shape_replay.json",result)
    return result


def prior_records(roots,rows,binding):
    expected = {r["identity"]:r for r in rows}
    valid,invalid = {},[]
    for root in roots:
        for path in sorted(root.glob("**/records/*.json")):
            try:
                record = json.loads(path.read_text())
                validate_record(record,expected[record["identity"]],binding)
            except (ValueError,KeyError,TypeError) as error:
                invalid.append(dict(path=str(path),error=str(error)))
                continue
            identity = record["identity"]
            if identity in valid and valid[identity] != record:
                raise ValueError("conflicting valid prior record: "+identity)
            valid[identity] = record
    return valid,invalid


def run(args):
    from tflt.loopscope.gemma4_extension.profile import verify_reused_calibration
    started = time.monotonic()
    verify_reused_calibration(args.calibration)
    with args.calibration.open(encoding="utf-8") as handle:
        rows = [json.loads(x) for x in handle if x.strip()]
    binding = json.loads((args.calibration.parent/"runtime_binding.json").read_text())
    prior,invalid = prior_records(args.prior_root,rows,binding)
    write(args.output_dir/"resume.json",dict(prior_roots=[str(p) for p in args.prior_root],
        valid_identities=list(prior),invalid_records_preserved=invalid))
    model,tokenizer,probe,runtime = setup(args,binding)
    for row in rows:
        row["prompt_tokens"] = int(render(tokenizer,row["user_message"]).shape[1])
    # Readback of reused records also checks this tokenizer's actual lengths.
    for row in rows:
        if row["identity"] in prior:
            validate_record(prior[row["identity"]],row,binding)
    package = json.loads((Path(__file__).resolve().parents[3]/"package_manifest.json").read_text())
    provenance = dict(runtime=runtime,package=package,binding=binding,source_manifest=str(args.calibration),
        mode=args.mode,max_new_tokens=8192,template_date="26 Nov 2026",do_sample=False,
        eos_token_id=binding["eos_token_id"],pad_token_id=binding["pad_token_id"],atol=.02,rtol=.02)
    indexed = list(enumerate(rows))
    assigned = [min(indexed,key=lambda x:(-x[1]["prompt_tokens"],x[0]))] if args.mode=="admission" else indexed[args.worker_index::args.worker_count]
    completed = []
    for index,row in assigned:
        reused = row["identity"] in prior
        if reused and args.mode=="full":
            continue
        progress = dict(identity=row["identity"],manifest_index=index,completed=len(completed),time_unix=time.time())
        (args.output_dir/"progress.json").write_text(json.dumps(progress))
        if reused:
            record,last = prior[row["identity"]],[]
        else:
            record,last = acquire(model,tokenizer,probe,row,binding,provenance,keep_last=args.mode=="admission")
            record["manifest_index"] = index
            validate_record(record,row,binding)
            path = args.output_dir/"records"/f"{index:06d}.json"
            write(path,record)
            validate_record(json.loads(path.read_text()),row,binding)
        completed.append(row["identity"])
        if args.mode=="admission":
            shape = late_shape_check(model,tokenizer,probe,record,last,binding,args.output_dir)
            write(args.output_dir/"admission.json",dict(status="ADMISSION_COMPLETE",model="l32",
                identity=row["identity"],manifest_index=index,prompt_tokens=row["prompt_tokens"],
                full_budget=8192,scientific_record_reused=reused,shape=shape,workers_per_gpu=1,
                elapsed_seconds=time.monotonic()-started,
                remaining_worst_case_worker_hours=365*(shape["reference_seconds"]+shape["replay_seconds"])/3600,
                limitation="One independent worker per PPU; concurrent packing not validated"))
        gc.collect()
    write(args.output_dir/"summary.json",dict(status="COMPLETE",model="l32",mode=args.mode,
        worker_index=args.worker_index,assigned_count=len(assigned),completed_identities=completed,
        prior_valid_count=len(prior),elapsed_seconds=time.monotonic()-started,oom_count=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["l32"],required=True)
    for key in ("checkpoint","calibration","output-dir"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--worker-index",type=int,default=0)
    parser.add_argument("--worker-count",type=int,default=8)
    parser.add_argument("--mode",choices=["admission","full"],required=True)
    parser.add_argument("--prior-root",type=Path,action="append",default=[])
    args = parser.parse_args()
    if args.worker_count not in (8, 16) or not 0 <= args.worker_index < args.worker_count:
        raise ValueError("requires independent fixed shards across the allocation")
    args.output_dir.mkdir(parents=True,exist_ok=False)
    (args.output_dir/"records").mkdir()
    try:
        run(args)
    except BaseException as error:
        write(args.output_dir/"failure.json",dict(type=type(error).__name__,message=str(error),
            oom="out of memory" in str(error).lower(),time_unix=time.time()))
        raise


if __name__=="__main__":
    main()
