"""Greedy left-padded generation with separate historical SFA banks for each question."""
from contextlib import ExitStack
from functools import wraps
import time

from preflight import render, memory
from sfa_runtime import SFARuntime
from tflt.loopscope.phase11_adapter import generation_token_metadata, _cache_length, _output_cache
from tflt.loopscope.phase13_2.probe import _reset_native_state
from tflt.loopscope.phase13_2.spectral import SpectralWindowAdapter


class RowBanks:
    def __init__(self, banks, k):
        self.banks = banks
        self.active = [True] * len(banks)
        self.k = k

    def __call__(self, delta, step):
        import torch
        parts = []
        for i, bank in enumerate(self.banks):
            row = delta[i:i+1]
            parts.append(bank(row, step) if self.active[i] else row)
        return torch.cat(parts, dim=0)


def generate(model, tok, rows, cell, start, indices, provenance, budget=8192):
    import torch
    from transformers import GenerationConfig
    prompts = [render(tok, row['user_message'], 'cuda')[0] for row in rows]
    width = max(map(len, prompts))
    ids = prompts[0].new_full((len(rows), width), 248044)
    mask = torch.zeros_like(ids)
    for i, prompt in enumerate(prompts):
        ids[i,-len(prompt):] = prompt
        mask[i,-len(prompt):] = 1
    banks = []
    records = [[] for _ in rows]
    active = [True] * len(rows)
    original = model.forward
    before_expected = 0
    local = 'forward' in model.__dict__
    clock = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    _reset_native_state(model)
    with ExitStack() as scope:
        for i,row in enumerate(rows):
            if cell['policy'] in ('native','loop'):
                break
            bank = SFARuntime(cell['policy'],cell['k'],cell['strength'],cell['m'],row['benchmark'])
            meta = generation_token_metadata(ids[i].tolist(),mask[i].tolist(),tok.all_special_ids,248044)
            scope.enter_context(bank.question(row['identity'], meta['position'],meta['valid_positions'],meta['token_ids']))
            banks.append(bank)
        router = RowBanks(banks,cell['k']) if banks else None
        if cell['policy'] != 'native':
            scope.enter_context(SpectralWindowAdapter(model,start,cell,router))

        @wraps(original)
        def forward(*args, **kwargs):
            nonlocal before_expected
            tokens = kwargs['input_ids']
            length = tokens.shape[1]
            before = _cache_length(kwargs.get('past_key_values'))
            kind = 'decode' if before_expected else 'prefill'
            if before != before_expected or length != (1 if before_expected else width):
                raise ValueError('incremental cache length mismatch')
            if kind == 'decode':
                for i, token in enumerate(tokens[:,0].tolist()):
                    active[i] = active[i] and token != 248046
            with ExitStack() as contexts:
                if router:
                    router.active = active
                    for i,bank in enumerate(banks):
                        if active[i]:
                            contexts.enter_context(bank.forward_context(kind,length))
                output = original(*args,**kwargs)
            after = _cache_length(_output_cache(output))
            if after != before + length:
                raise ValueError('cache advancement mismatch')
            before_expected = after
            for i in range(len(rows)):
                if active[i]:
                    records[i].append(dict(kind=kind,sequence_length=length,cache_length_before=before,cache_length_after=after))
            return output

        model.forward = forward
        try:
            config = GenerationConfig(do_sample=False,num_beams=1,use_cache=True,max_new_tokens=budget,
                                      eos_token_id=[248046],pad_token_id=248044)
            with torch.inference_mode():
                seq = model.generate(input_ids=ids,attention_mask=mask,generation_config=config,logits_to_keep=1)
        finally:
            if local:
                model.forward = original
            else:
                del model.forward
            _reset_native_state(model)
    resources = memory(torch)
    elapsed = time.monotonic()-clock
    result = []
    for i,row in enumerate(rows):
        tokens = seq[i,width:].tolist()
        ended = 248046 in tokens
        if ended:
            tokens = tokens[:tokens.index(248046)+1]
        hist = records[i]
        if len(hist) != len(tokens):
            raise ValueError('per-row lifecycle length differs')
        result.append(dict(schema_version=1,identity=row['identity'],benchmark=row['benchmark'],
            stratum=row['stratum'],task=row.get('task'),config_name=cell['group_id'],
            config=dict(cell,benchmark=row['benchmark']),window=[start,start+4],pair_index=indices[i],
            kernel_policy='native_torch',attention_backend='sdpa',target_gold_loaded=False,
            input_ids=prompts[i].tolist(),generated_ids=tokens,
            generated_text=tok.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False),
            raw_generated_text=tok.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False),
            max_new_tokens=budget,truncated=not ended,stop_reason='eos' if ended else 'max_new_tokens',
            terminal_token_id=248046 if ended else None,spectral=banks[i].compact_summary() if banks else None,
            lifecycle=dict(prefill_count=1,decode_count=len(hist)-1,first_forward=hist[0],last_forward=hist[-1]),
            resources=dict(resources,batch_size=len(rows),generation_seconds=elapsed,generated_tokens=len(tokens),
              tokens_per_second=len(tokens)/elapsed,prompt_tokens=len(prompts[i]),measured_cache_tokens=width+len(tokens)-1,oom_count=0),
            provenance=dict(provenance,batch_size=len(rows))))
    return result
