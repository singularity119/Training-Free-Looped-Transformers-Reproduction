"""Apply the historical singleton categorical draw using one RNG per row."""
import torch


class FixedSeedRowDraw:
    def __init__(self, count, device, seed):
        self.generators = [torch.Generator(device=device).manual_seed(seed) for _ in range(count)]

    def __call__(self, input_ids, scores):
        if scores.shape[0] != len(self.generators):
            raise ValueError('unexpected sampling batch size')
        # Same one-row softmax and multinomial shapes as the pinned HF singleton.
        # The native HF sampler receives a point mass on each chosen token.
        picks = []
        for row, generator in zip(scores.split(1), self.generators):
            probs = torch.nn.functional.softmax(row, dim=-1)
            picks.append(torch.multinomial(probs, 1, generator=generator))
        return torch.full_like(scores, -float('inf')).scatter_(1, torch.cat(picks), 0.)
