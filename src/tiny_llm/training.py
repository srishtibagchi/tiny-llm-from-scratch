"""Next-token training primitives and autoregressive generation."""

import math

import numpy as np
import torch
from torch import Tensor

from .attention import softmax
from .model import TransformerLM


def get_batch(
    tokens: np.ndarray, batch_size: int, context_length: int, rng: np.random.Generator,
    *, device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor]:
    if tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError("Expected a one-dimensional integer token stream")
    if min(batch_size, context_length) <= 0 or len(tokens) <= context_length:
        raise ValueError("Batch and context sizes must be positive and the stream must exceed the context")
    starts = rng.integers(len(tokens) - context_length, size=batch_size)
    indices = starts[:, None] + np.arange(context_length)
    return (
        torch.as_tensor(tokens[indices], dtype=torch.long, device=device),
        torch.as_tensor(tokens[indices + 1], dtype=torch.long, device=device),
    )


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    gold = shifted.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (shifted.exp().sum(dim=-1).log() - gold).mean()


class AdamW(torch.optim.Optimizer):
    """epsilon on the uncorrected second moment, decay after the adaptive step."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if not (lr >= 0 and eps > 0 and weight_decay >= 0 and all(0 <= beta < 1 for beta in betas)):
            raise ValueError("Invalid AdamW hyperparameters")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise ValueError("AdamW does not support sparse gradients")
                state = self.state[param]
                if not state:
                    state.update(step=0, m=torch.zeros_like(param), v=torch.zeros_like(param))
                state["step"] += 1
                step, m, v = state["step"], state["m"], state["v"]
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                size = lr * math.sqrt(1 - beta2**step) / (1 - beta1**step)
                param.addcdiv_(m, v.sqrt() + group["eps"], value=-size)
                param.mul_(1 - lr * group["weight_decay"])
        return loss


def cosine_learning_rate(step: int, peak: float, floor: float, warmup: int, total: int) -> float:
    if not (step >= 0 and total > warmup >= 0 and peak >= floor >= 0):
        raise ValueError("Expected a nonnegative step, total > warmup >= 0, and peak >= floor >= 0")
    if step < warmup:
        return peak * step / warmup
    phase = min(1.0, (step - warmup) / (total - warmup))
    return floor + (peak - floor) * (1 + math.cos(math.pi * phase)) / 2


def train_step(
    model: TransformerLM, optimizer: torch.optim.Optimizer, x: Tensor, y: Tensor,
    lr: float, max_grad_norm: float = 1.0,
) -> float:
    model.train()
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    loss = cross_entropy(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def top_p_probabilities(logits: Tensor, temperature: float = 1.0, top_p: float = 1.0) -> Tensor:
    """Next-token distribution after temperature scaling and nucleus (top-p) filtering."""
    if not math.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("Expected a finite positive temperature and 0 < top_p <= 1")
    probs = softmax(logits / temperature)
    sorted_probs, order = probs.sort(descending=True)
    # Keep a token if the more likely tokens before it have not yet reached top_p, so the top token always survives.
    keep = sorted_probs.cumsum(-1) - sorted_probs < top_p
    nucleus = torch.zeros_like(probs).scatter(-1, order, sorted_probs * keep)
    return nucleus / nucleus.sum(-1, keepdim=True)


@torch.no_grad()
def generate(
    model: TransformerLM, prompt_ids: list[int], max_new_tokens: int,
    *, temperature: float = 1.0, top_p: float = 1.0, eos_token_id: int | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Return only the newly sampled IDs, ending early after `eos_token_id`.

    A temperature of zero means greedy decoding; otherwise sample from the top-p nucleus.
    """
    if (not prompt_ids or max_new_tokens < 0 or not math.isfinite(temperature) or temperature < 0
            or not 0 < top_p <= 1 or any(not 0 <= idx < model.vocab_size for idx in prompt_ids)):
        raise ValueError("Expected valid prompt IDs, a nonnegative token count, a finite nonnegative "
                         "temperature, and 0 < top_p <= 1")
    device = next(model.parameters()).device
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        context = torch.tensor(ids[-model.context_length:], device=device).unsqueeze(0)
        logits = model(context)[0, -1]
        if temperature == 0:
            token = logits.argmax().item()
        else:
            token = torch.multinomial(top_p_probabilities(logits, temperature, top_p), 1, generator=generator).item()
        ids.append(token)
        if token == eos_token_id:
            break
    return ids[len(prompt_ids):]
