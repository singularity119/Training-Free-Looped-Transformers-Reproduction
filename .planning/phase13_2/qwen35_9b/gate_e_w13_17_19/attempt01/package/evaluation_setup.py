"""Gate E model setup; native/SDPA numerical path retained from Gate C."""
import functools
import os
import platform
from preflight import inspect_vendor_kernels, write_json

def setup(args):
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import modeling_qwen3_5 as impl
    from tflt.loopscope.phase13_2.adapter import resolve_text_modules
    from tflt.loopscope.phase13_2.probe import RawBoundaryProbe
    runtime = {"python": platform.python_version(), "torch": torch.__version__,
               "transformers": transformers.__version__, "cuda": torch.version.cuda,
               "kernel_policy": args.kernel_policy, "checkpoint": args.checkpoint,
               "dtype": "bfloat16", "attention": args.attention_backend, "batch_size": 1,
               "visible_gpu_count": torch.cuda.device_count(),
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "worker_index": args.worker_index, "worker_count": args.worker_count}
    if torch.__version__.split("+")[0] != "2.10.0" or transformers.__version__ != "5.3.0":
        raise RuntimeError("frozen runtime drift")
    if torch.version.cuda != "12.8":
        raise RuntimeError("expected CUDA 12.8 torch build")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("each worker must see one CUDA GPU")
    runtime.update(gpu=torch.cuda.get_device_name(),
                   total_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    if args.gpu_model not in runtime["gpu"]:
        raise RuntimeError(f"allocated GPU is not the authorized {args.gpu_model}")
    write_json(args.output_dir / "runtime.json", runtime)
    optional = ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule",
                "fused_recurrent_gated_delta_rule", "FusedRMSNormGated")
    calls = {}
    if args.kernel_policy == "fused":
        compatibility = inspect_vendor_kernels(impl)
        for name in optional[:-1]:
            fn = getattr(impl, name)
            def counted(*a, _fn=fn, _name=name, **kw):
                calls[_name] = calls.get(_name, 0) + 1
                return _fn(*a, **kw)
            setattr(impl, name, functools.wraps(fn)(counted))
    else:
        compatibility = {"policy": "native", "optional_functions_before_selection":
                         {n: getattr(impl, n) is not None for n in optional}}
        for name in optional:
            setattr(impl, name, None)
        impl.is_fast_path_available = False
    write_json(args.output_dir / "kernel_compatibility.json", compatibility)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    if (tokenizer.eos_token_id, tokenizer.pad_token_id) != (248046, 248044):
        raise ValueError("tokenizer EOS/pad drift")
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation=args.attention_backend, output_loading_info=True)
    write_json(args.output_dir / "loading_info.json", info)
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError("checkpoint loading did not close")
    if any(not x.startswith("mtp.") for x in info.get("unexpected_keys", [])):
        raise RuntimeError("unexpected checkpoint keys")
    model = model.to("cuda").eval()
    decoder, layers, norm, head = resolve_text_modules(model)
    if decoder.config.hidden_size != 4096 or len(layers) != 32 or decoder.config.layer_types != (["linear_attention"] * 3 + ["full_attention"]) * 8:
        raise ValueError("frozen architecture drift")
    if decoder.config._attn_implementation != args.attention_backend:
        raise ValueError("full attention backend differs from requested route")
    dispatch = [{"layer": i, "norm": type(layer.linear_attn.norm).__module__ + "." + type(layer.linear_attn.norm).__name__,
                 "chunk": layer.linear_attn.chunk_gated_delta_rule.__module__,
                 "recurrent": layer.linear_attn.recurrent_gated_delta_rule.__module__}
                for i, layer in enumerate(layers) if hasattr(layer, "linear_attn")]
    write_json(args.output_dir / "constructed_dispatch.json", dispatch)
    return model, tokenizer, RawBoundaryProbe(layers, norm, head), runtime, calls
