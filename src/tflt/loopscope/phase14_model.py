"""Gate B Qwen3 runtime, independent of the historical inference wrapper.

The base is registered exactly once. Decoder layers are invoked through their
original ownership path, including both Euler iterations. This module targets
the tensor-returning Qwen3 decoder interface in Transformers 4.57.1.
"""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class LoRALinear(nn.Module):
    """Unmerged rank-8 adapter; original projection stays frozen."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / rank

    def forward(self, x):
        return self.base(x) + nn.functional.linear(
            nn.functional.linear(x, self.lora_A), self.lora_B
        ) * self.scaling


class LoopCache:
    """One request's KV state, keyed by (iteration, original layer).

    Outside-window layers use iteration -1. Each view binds a fixed iteration;
    no global current-iteration variable or layer_idx mutation is involved.
    """

    def __init__(self):
        self.slots = {}
        self.seen_tokens = 0

    def view(self, iteration: int):
        return _CacheView(self, iteration)


class _CacheView:
    def __init__(self, owner: LoopCache, iteration: int):
        self.owner = owner
        self.iteration = iteration

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        slot = (self.iteration, layer_idx)
        old = self.owner.slots.get(slot)
        if old is not None:
            key_states = torch.cat((old[0], key_states), dim=-2)
            value_states = torch.cat((old[1], value_states), dim=-2)
        self.owner.slots[slot] = (key_states, value_states)
        return key_states, value_states


class Phase14LoopModel(nn.Module):
    def __init__(self, base, scope="WINDOW", checkpoint_layers=True,
                 window=(15, 18), iterations=2):
        super().__init__()
        if scope not in {"LORA", "WINDOW", "FULL"}:
            raise ValueError(f"Unknown training scope: {scope}")
        if iterations not in {1, 2}:
            raise ValueError("Only K1 engineering alignment and frozen K2 supported")
        if not 0 <= window[0] <= window[1] < len(base.model.layers):
            raise ValueError("Invalid loop window")
        if base.config._attn_implementation not in {"sdpa", "eager"}:
            raise ValueError("Phase14 explicit causal mask requires SDPA or eager")
        if getattr(base.config, "use_sliding_window", False):
            raise ValueError("This frozen Qwen runtime requires full attention")
        if "past_key_values" not in inspect.signature(base.model.layers[0].forward).parameters:
            raise ValueError("Requires Qwen3 tensor-returning past_key_values interface")
        self.base = base
        self.scope = scope
        self.window = tuple(window)
        self.iterations = iterations
        self.checkpoint_layers = checkpoint_layers
        # Disable HF's separate checkpoint wrapper; ours has an explicit contract.
        self.base.gradient_checkpointing_disable()
        self.base.config.use_cache = False
        self.base.requires_grad_(scope == "FULL")
        if scope == "WINDOW":
            for layer in self.base.model.layers[window[0]:window[1] + 1]:
                layer.requires_grad_(True)
        elif scope == "LORA":
            for layer in self.base.model.layers[window[0]:window[1] + 1]:
                for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                                      (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
                    for name in names:
                        setattr(parent, name, LoRALinear(getattr(parent, name)))

    def trainable_parameters(self):
        # nn.Module.parameters removes aliases by object identity by default.
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_manifest(self):
        return [{"name": n, "shape": list(p.shape), "numel": p.numel(),
                 "trainable": p.requires_grad, "dtype": str(p.dtype)}
                for n, p in self.named_parameters()]

    def forward(self, input_ids, attention_mask=None, position_ids=None,
                use_cache=False, past_key_values=None, prompt_positions=None,
                return_logits=True):
        if self.training and (use_cache or past_key_values is not None):
            raise ValueError("Training requires use_cache=False and past_key_values=None")
        if not use_cache and past_key_values is not None:
            raise ValueError("A supplied cache must be explicitly enabled")
        if use_cache and torch.is_grad_enabled():
            raise ValueError("Inference cache requires no_grad/inference_mode")
        cache = (past_key_values if past_key_values is not None else LoopCache()) if use_cache else None
        if cache is not None and not isinstance(cache, LoopCache):
            raise TypeError("Phase14 requires its request-local LoopCache")
        hidden = self.base.model.embed_tokens(input_ids)
        batch, length = input_ids.shape
        past_length = cache.seen_tokens if cache is not None else 0
        total_length = past_length + length
        if attention_mask is None:
            attention_mask = torch.ones((batch, total_length), dtype=torch.long, device=input_ids.device)
        if attention_mask.shape != (batch, total_length):
            raise ValueError("attention_mask must cover the complete cached prefix and current chunk")
        cache_position = torch.arange(past_length, total_length, device=input_ids.device)
        if position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids = position_ids.masked_fill(attention_mask == 0, 0)[:, -length:]
        if position_ids.shape != (batch, length):
            raise ValueError("position_ids must match current tokens")
        # Same physical and RoPE positions in every loop iteration. Physical KV
        # positions include padding; RoPE positions count valid tokens per row.
        key_positions = torch.arange(total_length, device=input_ids.device)
        allowed = (key_positions[None, :] <= cache_position[:, None])[None, None]
        allowed = allowed & attention_mask[:, None, None, :].bool()
        causal_mask = torch.zeros((batch, 1, length, total_length), dtype=hidden.dtype, device=hidden.device)
        causal_mask.masked_fill_(~allowed, torch.finfo(hidden.dtype).min)
        rope = self.base.model.rotary_emb(hidden, position_ids)

        def run_layer(layer_index, value, iteration):
            layer = self.base.model.layers[layer_index]
            cache_view = cache.view(iteration) if cache is not None else None

            def layer_forward(x):
                # This closure is fixed per invocation. Recompute neither
                # changes cache nor appends any regularization side effects.
                return layer(x, attention_mask=causal_mask, position_ids=position_ids,
                             past_key_values=cache_view, use_cache=use_cache,
                             cache_position=cache_position, position_embeddings=rope)

            if self.training and self.checkpoint_layers:
                return checkpoint(layer_forward, value, use_reentrant=False)
            return layer_forward(value)

        start, end = self.window
        for index in range(start):
            hidden = run_layer(index, hidden, -1)
        sampled_residuals, sampled_inputs = [], []
        if prompt_positions is not None:
            if len(prompt_positions) != batch or any(len(p) == 0 for p in prompt_positions):
                raise ValueError("One nonempty prompt-position tensor is required per sample")
        for iteration in range(self.iterations):
            initial = hidden
            transformed = initial
            for index in range(start, end + 1):
                transformed = run_layer(index, transformed, iteration)
            residual = transformed - initial
            if prompt_positions is not None:
                sampled_inputs.append(tuple(initial[b, p] for b, p in enumerate(prompt_positions)))
                sampled_residuals.append(tuple(residual[b, p] for b, p in enumerate(prompt_positions)))
            # K1 is the native engineering reference, avoiding a redundant
            # subtract/add and its BF16 rounding. K2 uses the frozen Euler step.
            hidden = transformed if self.iterations == 1 else initial + residual / 2
        for index in range(end + 1, len(self.base.model.layers)):
            hidden = run_layer(index, hidden, -1)
        hidden = self.base.model.norm(hidden)
        if cache is not None:
            cache.seen_tokens = total_length
        return {"logits": self.base.lm_head(hidden) if return_logits else None,
                "hidden_states": hidden, "residuals": tuple(sampled_residuals),
                "loop_inputs": tuple(sampled_inputs), "past_key_values": cache}

    def save_checkpoint(self, path, metadata=None):
        """Save all trained parameters; frozen initial snapshot remains external."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        state = self.state_dict()
        selected = state if self.scope == "FULL" else {n: state[n] for n in names}
        torch.save({n: t.detach().cpu() for n, t in selected.items()}, path / "weights.pt")
        (path / "config.json").write_text(json.dumps({
            "scope": self.scope, "window": list(self.window), "iterations": self.iterations,
            "checkpoint_layers": self.checkpoint_layers, "trainable_names": sorted(names),
            "metadata": metadata or {},
        }, indent=2) + "\n")

    def load_checkpoint(self, path):
        path = Path(path)
        config = json.loads((path / "config.json").read_text())
        if (config["scope"], tuple(config["window"]), config["iterations"]) != (
                self.scope, self.window, self.iterations):
            raise ValueError("Checkpoint runtime identity differs")
        expected = {n for n, p in self.named_parameters() if p.requires_grad}
        if set(config["trainable_names"]) != expected:
            raise ValueError("Checkpoint trainable parameter set differs")
        state = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        if self.scope != "FULL" and set(state) != expected:
            raise ValueError("Checkpoint does not contain exactly the trained parameters")
        result = self.load_state_dict(state, strict=self.scope == "FULL")
        if result.unexpected_keys or (expected & set(result.missing_keys)):
            raise ValueError("Checkpoint omitted or added trained parameters")
        return config
