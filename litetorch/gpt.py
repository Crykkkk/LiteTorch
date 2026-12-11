"""A causal, decoder-only Transformer with GPT-2 Small as one configuration."""

from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

import litetorch as lt
from litetorch import nn
from clownpiece.amp import projection_dtype


_PRESETS = {
    "tiny": dict(vocab_size=256, block_size=128, n_layer=2, n_head=4, n_embd=128),
    "mini": dict(vocab_size=4096, block_size=512, n_layer=6, n_head=6, n_embd=384),
    "gpt2": dict(vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768),
}


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 50257
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0

    def __post_init__(self):
        for name in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    @classmethod
    def preset(cls, name: str, **overrides) -> "GPTConfig":
        if name not in _PRESETS:
            raise ValueError(f"unknown GPT preset {name!r}. Expected one of {', '.join(_PRESETS)}")
        return cls(**(_PRESETS[name] | overrides))


def _normal_parameter(shape, rng, device, std):
    values = rng.standard_normal(shape, dtype=np.float32)
    values *= std
    return nn.Parameter(lt.from_numpy(values, device=device))


class _Embedding(nn.Embedding):
    def __init__(self, count, width, rng, device):
        # Reuse the indexed forward path with bulk, seeded initialization.
        nn.Module.__init__(self)
        self.num_embd = count
        self.embd_dim = width
        self.weight = _normal_parameter((count, width), rng, device, 0.02)


class _Projection(nn.Linear):
    def __init__(self, inputs, outputs, rng, device, *, std=0.02):
        # Use the existing Linear dispatch, including CUDA autocast.
        nn.Module.__init__(self)
        self.in_features = inputs
        self.out_features = outputs
        self.weight = _normal_parameter((outputs, inputs), rng, device, std)
        self.bias = nn.Parameter(lt.zeros([outputs], device=device))


def _dropout(x, probability, rng):
    if probability == 0.0:
        return x
    keep = rng.random(x.shape, dtype=np.float32) >= probability
    mask = keep.astype(np.float32)
    mask /= 1.0 - probability
    return x * lt.from_numpy(mask, device=x.device).to(dtype=x.dtype)


class _CausalAttention(nn.Module):
    def __init__(self, config, rng, device, residual_std):
        super().__init__()
        width = config.n_embd
        self.n_head = config.n_head
        self.head_dim = width // config.n_head
        self.scale = self.head_dim ** -0.5
        self.qkv = _Projection(width, 3 * width, rng, device)
        self.proj = _Projection(width, width, rng, device, std=residual_std)

    def forward(self, hidden, mask, dropout, rng):
        batch, sequence, width = hidden.shape
        qkv = self.qkv(hidden).reshape([batch, sequence, 3, self.n_head, self.head_dim])
        query, key, value = (part.squeeze(2).transpose(1, 2) for part in qkv.chunk(3, 2))
        scores = query @ key.transpose(-2, -1)
        if (scores.is_cuda and sequence <= 1024 and not dropout
                and mask.dtype == lt.float32 and not mask.requires_grad):
            from clownpiece.autograd.cuda import attention_softmax
            weights = attention_softmax(scores, mask, self.scale)
        else:
            weights = (scores.to(dtype=lt.float32) * self.scale + mask).softmax(-1)
            weights = _dropout(weights, dropout, rng).to(dtype=value.dtype)
        context = (weights @ value).transpose(1, 2).reshape([batch, sequence, width])
        return self.proj(context)


class _Block(nn.Module):
    def __init__(self, config, rng, device, residual_std):
        super().__init__()
        width = config.n_embd
        self.ln_1 = nn.LayerNorm(width).to(device)
        self.attn = _CausalAttention(config, rng, device, residual_std)
        self.ln_2 = nn.LayerNorm(width).to(device)
        self.fc = _Projection(width, 4 * width, rng, device)
        self.gelu = nn.GELU()
        self.proj = _Projection(4 * width, width, rng, device, std=residual_std)

    def forward(self, hidden, mask, dropout, rng):
        attention = self.attn(self.ln_1(hidden), mask, dropout, rng)
        hidden = hidden + _dropout(attention, dropout, rng)
        mlp = self.proj(self.gelu(self.fc(self.ln_2(hidden))))
        return hidden + _dropout(mlp, dropout, rng)


class GPT(nn.Module):
    """Pre-norm GPT with a single parameter for token lookup and vocabulary logits."""

    def __init__(self, config: GPTConfig, *, seed: int = 0, device: str = "cpu"):
        super().__init__()
        self.config = config
        init_seed, dropout_seed = np.random.SeedSequence(seed).spawn(2)
        rng = np.random.Generator(np.random.PCG64(init_seed))
        self._dropout_rng = np.random.Generator(np.random.PCG64(dropout_seed))
        self.token_embedding = _Embedding(config.vocab_size, config.n_embd, rng, device)
        self.position_embedding = _Embedding(config.block_size, config.n_embd, rng, device)
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        self.blocks = nn.ModuleList(_Block(config, rng, device, residual_std)
                                    for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd).to(device)
        positions = np.arange(config.block_size, dtype=np.int64)
        self._positions = nn.Buffer(lt.from_numpy(positions, device=device))
        causal_mask = np.triu(np.full((config.block_size, config.block_size), -np.inf,
                                      dtype=np.float32), k=1)
        self._causal_mask = nn.Buffer(lt.from_numpy(causal_mask, device=device))

    def __lt_graph_state__(self):
        # Only deterministic forwards are replayable. Never freeze a sampled
        # dropout mask into a cached program.
        if self.training and self.config.dropout:
            return None
        return vars(self.config)

    def get_rng_state(self) -> dict:
        """Return a checkpointable copy of the training dropout generator state."""
        return deepcopy(self._dropout_rng.bit_generator.state)

    def set_rng_state(self, state: dict) -> None:
        self._dropout_rng.bit_generator.state = deepcopy(state)

    def forward(self, tokens: lt.Tensor, *, return_hidden: bool = False):
        """Return logits and, optionally, the embedding, block and final norm outputs."""
        if not isinstance(tokens, lt.Tensor) or tokens.dtype not in (lt.int32, lt.int64):
            raise TypeError("tokens must be a LiteTorch int32 or int64 tensor")
        if tokens.dim() != 2 or min(tokens.shape) == 0:
            raise ValueError("tokens must have shape (batch, sequence) with both dimensions positive")
        sequence = tokens.shape[1]
        if sequence > self.config.block_size:
            raise ValueError("sequence length exceeds block_size")
        if tokens.device != self.token_embedding.weight.device:
            raise ValueError("tokens and model must be on the same device")

        dropout = self.config.dropout if self.training else 0.0
        rng = self._dropout_rng
        mask = self._causal_mask[:sequence, :sequence]
        position = self.position_embedding(self._positions[:sequence])
        hidden = _dropout(self.token_embedding(tokens) + position, dropout, rng)
        states = [hidden] if return_hidden else None
        for block in self.blocks:
            hidden = block(hidden, mask, dropout, rng)
            if return_hidden:
                states.append(hidden)
        hidden = self.ln_f(hidden)
        # Cast the table in parameter order. Casting its transpose would
        # materialize [width, vocab] and leave a strided FP32 leaf gradient,
        # preventing the embedding scatter from reusing the head gradient.
        weight = self.token_embedding.weight
        dtype = projection_dtype() if weight.is_cuda else None
        if dtype is not None:
            weight = weight.to(dtype=dtype)
        logits = hidden @ weight.transpose(0, 1)
        if return_hidden:
            return logits, (*states, hidden)
        return logits
