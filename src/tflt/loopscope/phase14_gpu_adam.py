"""Shard FP32 masters and AdamW moments across ranks; retain replicated BF16 weights."""
import time
import torch
import torch.distributed as dist


def verify_sharded_update():
    rank, world = dist.get_rank(), dist.get_world_size()
    params = [torch.nn.Parameter(torch.tensor([.25, -.5], device="cuda", dtype=torch.bfloat16))
              for _ in range(world)]
    refs = [torch.nn.Parameter(p.detach().float().clone()) for p in params]
    opt = GPUAdam(params, .001)
    ref = torch.optim.AdamW(refs, lr=.001, weight_decay=0, foreach=False)
    for step in range(2):
        for i, (p, q) in enumerate(zip(params, refs)):
            signs = torch.tensor([1., (-1.) ** (i + step)], device="cuda")
            p.grad = (signs * (rank + 1) / 16).bfloat16()
            q.grad = signs * (world * (world + 1) / 32)
        expected = torch.nn.utils.clip_grad_norm_(refs, 1., foreach=False)
        ref.step()
        actual, _, _ = opt.step(.001)
        torch.testing.assert_close(torch.tensor(actual, device="cuda"), expected)
        for i, p in enumerate(params):
            torch.testing.assert_close(p, refs[i].bfloat16(), atol=0, rtol=0)
        for i, master in opt.owned.items():
            torch.testing.assert_close(master, refs[i], atol=1e-7, rtol=1e-6)
    return opt.metadata()


class GPUAdam:
    def __init__(self, parameters, lr):
        self.parameters = list(parameters)
        world = dist.get_world_size()
        self.owners = [0] * len(self.parameters)
        loads = [0] * world
        for i in sorted(range(len(self.parameters)), key=lambda i: -self.parameters[i].numel()):
            owner = min(range(world), key=loads.__getitem__)
            loads[owner] += self.parameters[i].numel()
            self.owners[i] = owner
        self.owned = {i: torch.nn.Parameter(p.detach().float().clone())
                      for i, p in enumerate(self.parameters) if self.owners[i] == dist.get_rank()}
        self.optimizer = torch.optim.AdamW(self.owned.values(), lr=lr, betas=(.9, .999),
                                           eps=1e-8, weight_decay=0, fused=True)

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)
        for p in self.parameters:
            p.grad = None

    @torch.no_grad()
    def step(self, lr):
        start = time.monotonic()
        for i, p in enumerate(self.parameters):
            grad = p.grad.float()
            dist.reduce(grad, dst=self.owners[i], op=dist.ReduceOp.SUM)
            if i in self.owned:
                self.owned[i].grad = grad
            p.grad = None
        torch.cuda.synchronize()
        reduced = time.monotonic()
        squared = torch.stack([m.grad.norm().square() for m in self.owned.values()]).sum()
        dist.all_reduce(squared)
        norm = squared.sqrt()
        if not torch.isfinite(norm):
            raise RuntimeError("NONFINITE_GLOBAL_GRAD_NORM")
        scale = (1 / (norm + 1e-6)).clamp(max=1)
        for m in self.owned.values():
            m.grad.mul_(scale)
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.step()
        for i, m in self.owned.items():
            self.parameters[i].copy_(m)
        torch.cuda.synchronize()
        updated = time.monotonic()
        for p, owner in zip(self.parameters, self.owners):
            dist.broadcast(p, src=owner)
        torch.cuda.synchronize()
        return norm.item(), reduced - start + time.monotonic() - updated, updated - reduced

    def metadata(self):
        states = [v for s in self.optimizer.state.values() for v in s.values() if torch.is_tensor(v)]
        assert states and all(v.is_cuda and v.dtype == torch.float32 for v in states)
        return {"optimizer": "sharded_fused_gpu_adamw", "master_device": "cuda",
                "state_device": "cuda", "owned_numel": sum(p.numel() for p in self.owned.values())}
