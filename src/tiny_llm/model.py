"""Pre-norm Transformer block and decoder-only language model."""

from torch import Tensor, nn

from .attention import CausalSelfAttention
from .layers import Embedding, Linear, RMSNorm, SwiGLU


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, theta: float = 10_000):
        super().__init__()
        self.attention_norm = RMSNorm(d_model)
        self.attention = CausalSelfAttention(d_model, num_heads, theta)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class TransformerLM(nn.Module):
    def __init__(
        self, vocab_size: int, context_length: int, d_model: int,
        num_layers: int, num_heads: int, d_ff: int, theta: float = 10_000,
    ):
        super().__init__()
        if min(vocab_size, context_length, num_layers, d_ff) <= 0:
            raise ValueError("Vocabulary, context length, layer count, and FFN width must be positive")
        self.context_length = context_length
        self.vocab_size = vocab_size
        self.embedding = Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, theta) for _ in range(num_layers)
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, ids: Tensor) -> Tensor:
        if ids.ndim == 0 or not 1 <= ids.size(-1) <= self.context_length:
            raise ValueError(f"Expected between 1 and {self.context_length} tokens per sequence")
        x = self.embedding(ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm(x))
