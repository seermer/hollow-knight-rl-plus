"""Action distributions over policy-head outputs (spec 04 §2): what ``Sample`` and policy losses use."""

from __future__ import annotations

import torch
from torch import Tensor


class CategoricalDist:
    """A categorical distribution over the last dim of ``logits``, optionally restricted to legal actions.

    Illegal actions get the dtype's lowest logit rather than ``-inf``, so entropy and log-probabilities stay finite.
    """

    def __init__(self, logits: Tensor, legal: Tensor | None = None) -> None:
        if legal is not None:
            if legal.shape[-1] != logits.shape[-1]:
                raise ValueError(f"mask/action has {legal.shape[-1]} entries for {logits.shape[-1]} actions")
            logits = logits.masked_fill(~legal.bool(), torch.finfo(logits.dtype).min)
        self.log_probs = logits.log_softmax(-1)

    def sample(self, generator: torch.Generator | None = None) -> Tensor:
        probs = self.log_probs.exp()
        flat = probs.reshape(-1, probs.shape[-1])
        if generator is not None:
            flat = flat.to(generator.device)
        out = torch.multinomial(flat, 1, generator=generator).squeeze(-1)
        return out.reshape(probs.shape[:-1]).to(probs.device)

    def mode(self) -> Tensor:
        return self.log_probs.argmax(-1)

    def log_prob(self, action: Tensor) -> Tensor:
        return self.log_probs.gather(-1, action.long()[..., None]).squeeze(-1)

    def entropy(self) -> Tensor:
        return -(self.log_probs.exp() * self.log_probs).sum(-1)
