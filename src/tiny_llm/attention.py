"""Scaled dot-product attention, causal self-attention, and RoPE."""

import math

import torch
from torch import Tensor, nn

from .layers import Linear


def softmax(x: Tensor, dim: int = -1) -> Tensor:
    exponentials = (x - x.amax(dim=dim, keepdim=True)).exp()
    return exponentials / exponentials.sum(dim=dim, keepdim=True)


def attention_weights(q: Tensor, k: Tensor, mask: Tensor | None = None) -> Tensor:
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    if mask is None:
        return softmax(scores)
    if mask.dtype != torch.bool:
        raise ValueError("Attention mask must be boolean; True keeps a key")
    scores = scores.masked_fill(~mask, -torch.inf)
    empty = ~mask.any(dim=-1, keepdim=True)
    return softmax(scores.masked_fill(empty, 0)).masked_fill(~mask, 0)


def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
    return attention_weights(q, k, mask) @ v


def causal_mask(length: int, *, device=None) -> Tensor:
    return torch.ones(length, length, dtype=torch.bool, device=device).tril()


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10_000):
        super().__init__()
        if head_dim <= 0 or head_dim % 2 or not math.isfinite(theta) or theta <= 0:
            raise ValueError("RoPE needs a positive even head dimension and positive finite theta")
        self.register_buffer("frequencies", theta ** (-torch.arange(0, head_dim, 2) / head_dim))

    def forward(self, x: Tensor, positions: Tensor) -> Tensor:
        angles = positions.to(self.frequencies.dtype)[..., None] * self.frequencies
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, theta: float = 10_000):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads:
            raise ValueError("A positive d_model must be divisible by a positive num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.query = Linear(d_model, d_model)
        self.key = Linear(d_model, d_model)
        self.value = Linear(d_model, d_model)
        self.output = Linear(d_model, d_model)
        self.rope = RotaryPositionalEmbedding(self.head_dim, theta)

    def _split_heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-2, -3)

    def forward(self, x: Tensor) -> Tensor:
        length = x.size(-2)
        positions = torch.arange(length, device=x.device)
        q = self.rope(self._split_heads(self.query(x)), positions)
        k = self.rope(self._split_heads(self.key(x)), positions)
        v = self._split_heads(self.value(x))
        heads = scaled_dot_product_attention(q, k, v, causal_mask(length, device=x.device))
        return self.output(heads.transpose(-2, -3).flatten(-2))
