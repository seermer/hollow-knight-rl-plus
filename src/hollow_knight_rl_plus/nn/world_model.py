"""World-model modules (spec 00 §4 model-based, 05 §1): a recurrent latent dynamics core, a pixel decoder, MLP heads.

``LatentDynamics`` is a recurrent state-space model in the style of DreamerV3 (Hafner et al. 2023): a deterministic
GRU state ``h`` and a stochastic state ``z`` of ``stoch`` categorical variables with ``classes`` values each,

    h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}])     prior   p(z_t | h_t)
    feature_t = [h_t, z_t]                      posterior q(z_t | h_t, embed_t)

As a model module it is a recurrent **core** (04 §1.1): the actor carries ``h`` and ``z`` as ``state/*``, and the
learner unrolls it over replay windows with ``SequenceForward``. ``imagine`` steps it without observations, which is
what ``ImaginationSource`` uses.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .layers import lazy_linear


def _mlp(sizes: Sequence[int], out: int | None, activation: type[nn.Module] = nn.SiLU) -> list[nn.Module]:
    layers: list[nn.Module] = []
    for size in sizes:
        layers += [nn.LazyLinear(size), nn.LayerNorm(size), activation()]
    if out is not None:
        layers.append(nn.LazyLinear(out))
    return layers


class LatentDynamics(nn.Module):
    """``(embed [N, E], prev_action [N, A], h [N, deter], z [N, stoch·classes])``
    ``-> (feature [N, deter + stoch·classes], post_logits [N, stoch, classes], prior_logits [N, stoch, classes],
    h' , z')``.

    ``z`` is a one-hot sample of the posterior with straight-through gradients; ``unimix`` mixes 1% uniform into
    both distributions (DreamerV3), which keeps their KL finite.
    """

    def __init__(self, deter: int = 256, stoch: int = 16, classes: int = 16, hidden: int = 256, unimix: float = 0.01):
        super().__init__()
        self.deter, self.stoch, self.classes, self.unimix = deter, stoch, classes, unimix
        self.feature_size = deter + stoch * classes
        self.state_shapes = {"h": (deter,), "z": (stoch * classes,)}
        self.inp = nn.Sequential(*_mlp([hidden], None))
        self.cell = nn.GRUCell(hidden, deter)
        self.prior = nn.Sequential(*_mlp([hidden], stoch * classes))
        self.post = nn.Sequential(*_mlp([hidden], stoch * classes))

    def _logits(self, raw: Tensor) -> Tensor:
        logits = raw.unflatten(-1, (self.stoch, self.classes))
        if self.unimix > 0:
            probs = (1 - self.unimix) * logits.softmax(-1) + self.unimix / self.classes
            logits = probs.log()
        return logits

    def sample(self, logits: Tensor, mode: bool = False) -> Tensor:
        """One-hot ``[N, stoch·classes]`` from ``[N, stoch, classes]`` logits, straight-through."""
        probs = logits.softmax(-1)
        index = probs.argmax(-1) if mode else torch.distributions.Categorical(logits=logits).sample()
        hard = nn.functional.one_hot(index, self.classes).to(probs.dtype)
        return (hard + probs - probs.detach()).flatten(-2)

    def step(self, h: Tensor, z: Tensor, action: Tensor) -> Tensor:
        return self.cell(self.inp(torch.cat([z, action.to(z.dtype)], -1)), h)

    def forward(
        self, embed: Tensor, prev_action: Tensor, h: Tensor, z: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        h, z = h.to(embed.dtype), z.to(embed.dtype)
        h2 = self.step(h, z, prev_action)
        prior = self._logits(self.prior(h2))
        post = self._logits(self.post(torch.cat([h2, embed], -1)))
        z2 = self.sample(post)
        return torch.cat([h2, z2], -1), post, prior, h2, z2

    def imagine(self, h: Tensor, z: Tensor, action: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """One step without an observation: ``(feature', h', z')`` with ``z'`` sampled from the prior."""
        h2 = self.step(h, z, action)
        z2 = self.sample(self._logits(self.prior(h2)))
        return torch.cat([h2, z2], -1), h2, z2


class MLPHead(nn.Module):
    """An MLP over the last dim: ``[N, F] -> [N, outputs]``, or ``[N]`` with ``outputs=None`` (a scalar such as a
    predicted reward, a continuation logit or a value). ``init_gain`` scales the last layer (0.01 starts a policy
    near uniform)."""

    def __init__(self, outputs: int | None = None, hidden: Sequence[int] = (256, 256), init_gain: float = 1.0) -> None:
        super().__init__()
        self.outputs = outputs
        self.body = nn.Sequential(*_mlp(hidden, None))
        self.out = lazy_linear(outputs or 1, "orthogonal", init_gain)

    def forward(self, x: Tensor) -> Tensor:
        y = self.out(self.body(x))
        return y if self.outputs is not None else y.squeeze(-1)


class PixelDecoder(nn.Module):
    """Reconstructs ``[C, H, W]`` pixels in ``[0, 1]`` from a feature: an MLP to ``C·H·W`` values (small images;
    a transposed-conv decoder can replace it through config)."""

    def __init__(self, shape: Sequence[int], hidden: Sequence[int] = (256, 256)) -> None:
        super().__init__()
        self.shape = tuple(int(s) for s in shape)
        self.net = nn.Sequential(*_mlp(hidden, int(torch.Size(self.shape).numel())))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).unflatten(-1, self.shape)
