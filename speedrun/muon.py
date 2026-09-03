"""Muon: momentum orthogonalised by a quintic Newton-Schulz iteration.

Reference implementation follows Keller Jordan's modded-nanogpt.

Turing note: the upstream implementation runs the Newton-Schulz iteration in
bfloat16. The T4 has no bf16 support, so `ns_dtype` defaults to float32 here.
On an Ampere+ card you can set ns_dtype=torch.bfloat16 to get the original speed.
"""

import torch
from torch import Tensor


@torch.no_grad()
def zeropower_via_newtonschulz5(G: Tensor, steps: int = 5, eps: float = 1e-7,
                                dtype: torch.dtype = torch.float32) -> Tensor:
    """Approximate the orthogonal factor U V^T of G's SVD.

    Quintic iteration with coefficients tuned to blow up the small singular
    values fast. It does not converge to machine precision -- that is fine and
    intentional; the point is a cheap approximate orthogonalisation.
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.to(dtype)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """MomentUm Orthogonalised by Newton-schulz.

    For 2D hidden weights only. Embeddings, the LM head, and 1D params should be
    handled by AdamW -- see GPT.param_groups().
    """

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5,
                 weight_decay: float = 0.0,
                 ns_dtype: torch.dtype = torch.float32):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, weight_decay=weight_decay,
                        ns_dtype=ns_dtype)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                assert g.ndim == 2, "Muon expects 2D params; route others to AdamW"

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                update = g.add(buf, alpha=momentum) if group["nesterov"] else buf

                update = zeropower_via_newtonschulz5(
                    update, steps=group["ns_steps"], dtype=group["ns_dtype"]
                )

                # Scale so the update RMS is roughly shape-independent.
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if group["weight_decay"] != 0.0:
                    p.mul_(1 - lr * group["weight_decay"])
                p.add_(update.to(p.dtype), alpha=-lr * scale)

        return loss
