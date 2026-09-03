"""GPT backbone, held FIXED across every experimental arm.

Modern-but-boring: RoPE, RMSNorm, QK-norm, ReLU^2 MLP, untied embeddings, no biases.
This mirrors the modded-nanogpt backbone so that measured gains come from the DATA,
not from fixing a weak baseline.

Turing note: nothing here uses bf16. The T4 (SM 7.5) has no bf16 support.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50304  # 50257 padded to a multiple of 128
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    seq_len: int = 1024
    mlp_ratio: int = 4
    rope_base: float = 10000.0

    @property
    def head_dim(self) -> int:
        assert self.n_embd % self.n_head == 0, "n_embd must divide by n_head"
        hd = self.n_embd // self.n_head
        assert hd % 2 == 0, "head_dim must be even for RoPE"
        return hd


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Functional RMSNorm, no learnable gain. Computed in fp32 for AMP stability."""
    dtype = x.dtype
    x = x.float()
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return out.to(dtype)


class Rotary(nn.Module):
    """Split-half rotary position embeddings with a cached cos/sin table."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        half = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (T, half)
        self.register_buffer("cos", freqs.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, :, None, :], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, nh, hd)
        T = x.shape[1]
        cos = self.cos[:, :T].to(x.dtype)
        sin = self.sin[:, :T].to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = -x1 * sin + x2 * cos
        return torch.cat((y1, y2), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.rotary = Rotary(cfg.head_dim, cfg.seq_len, cfg.rope_base)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, nh, hd)

        # QK-norm: stabilises attention logits, standard in the speedrun backbone
        q, k = rms_norm(q), rms_norm(k)
        q, k = self.rotary(q), self.rotary(k)

        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, nh, T, hd)
        # SDPA picks the memory-efficient backend on Turing.
        # FlashAttention-2 requires SM 8.0+ and will NOT run on a T4.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = cfg.mlp_ratio * cfg.n_embd
        self.fc = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.proj = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.relu(self.fc(x)).square())  # ReLU^2


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.attn = CausalSelfAttention(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(rms_norm(x))
        x = x + self.mlp(rms_norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)  # untied
        self.apply(self._init)
        # scale residual-path output projections by depth
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.wte(idx)
        for block in self.blocks:
            x = block(x)
        x = rms_norm(x)
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)).float(), targets.reshape(-1)
        )
        return logits, loss

    # -- accounting helpers -------------------------------------------------

    def n_params(self, non_embedding: bool = True) -> int:
        """Non-embedding count is what the 6ND FLOP estimate should use."""
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.wte.weight.numel() + self.lm_head.weight.numel()
        return total

    def param_groups(self):
        """Split params for the Muon/AdamW hybrid.

        Muon operates on 2D hidden matrices. Embeddings, the LM head, and any
        1D params go to AdamW -- orthogonalising those hurts.
        """
        muon, adamw = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_embed = name.startswith("wte") or name.startswith("lm_head")
            if p.ndim == 2 and not is_embed:
                muon.append(p)
            else:
                adamw.append(p)
        return muon, adamw
