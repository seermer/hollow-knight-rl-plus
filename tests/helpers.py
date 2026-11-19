"""Shared test fixtures: a small pixel record spec, a Rainbow model and stages, synthetic episodes."""

import torch
from tensordict import TensorDict

from hollow_knight_rl_plus.agent.model import Model, keyed
from hollow_knight_rl_plus.components.after import ResetNoise, TargetUpdate, UpdatePriorities
from hollow_knight_rl_plus.components.algorithm import PipelineAlgorithm, Program, Replay
from hollow_knight_rl_plus.components.forward import Forward
from hollow_knight_rl_plus.components.losses import CategoricalTDLoss
from hollow_knight_rl_plus.components.optimize import ClipNorm, SingleOptimizer, adam
from hollow_knight_rl_plus.components.prepare import NStepReturn, StackFrames
from hollow_knight_rl_plus.components.targets import CategoricalTarget
from hollow_knight_rl_plus.core.counters import Counters
from hollow_knight_rl_plus.core.specs import Binary, Categorical, Composite, Meta, Unbounded
from hollow_knight_rl_plus.data.replay import AnchorSampler, ReplayBuffer
from hollow_knight_rl_plus.data.sources import BufferSource
from hollow_knight_rl_plus.envs.base.gym_adapter import GymAdapter
from hollow_knight_rl_plus.envs.sim.mock import MockEnv
from hollow_knight_rl_plus.nn.encoders import ConvEncoder
from hollow_knight_rl_plus.nn.heads import CategoricalQHead
from hollow_knight_rl_plus.runners.collector import record_spec

A, H = 3, 8  # actions, image size
RECORD = Composite(
    obs={"pixels": Unbounded((1, H, H), torch.uint8)},
    action={"index": Categorical(A)},
    reward=Unbounded(meta=Meta(provenance="mod", privileged=True)),
    terminated=Binary(),
    truncated=Binary(),
    valid=Binary(),
    is_init=Binary(),
    episode_id=Unbounded((), torch.int64),
    t=Unbounded((), torch.int64),
    mask={"valid_action": Binary()},
)


def make_model(actions: int = A) -> Model:
    enc = ConvEncoder(channels=(16,), kernels=(4,), strides=(2,))
    head = CategoricalQHead(actions, atoms=13, v_min=-1.0, v_max=5.0, hidden=64)
    return Model(
        {
            "encoder": keyed(enc, ["obs/pixels"], ["pred/latent"]),
            "q_head": keyed(head, ["pred/latent"], ["pred/q_logits", "pred/q"]),
        },
        acting=["encoder", "q_head"],
    )


def acting(step):
    """Mark a step as run by the actor too (what the reserved ``acting`` config field does)."""
    step.acting = True
    return step


def rainbow_stages(n: int = 3, k: int = 4, next_action=None):
    return {
        "prepare": {"frames": acting(StackFrames(k=k)), "nstep": NStepReturn(n=n, gamma=0.5)},  # returns <= 2
        "forward": {"online": Forward(["encoder", "q_head"])},
        "targets": {"q": CategoricalTarget(double=True, next_action=next_action)},
        "losses": {"td": CategoricalTDLoss()},
        "after": {"priority": UpdatePriorities(), "target": TargetUpdate(every=50), "noise": ResetNoise()},
    }


def synthetic_episode(eid: int, length: int, gen: torch.Generator) -> TensorDict:
    """Each frame's brightness says which action pays 1 at that step; other actions pay 0.

    Actions are uniformly random (behaviour policy). Reward arrives with the next record (01 §4.1).
    """
    n = length + 1
    good = torch.randint(0, A, (n,), generator=gen)
    action = torch.randint(0, A, (n,), generator=gen)
    td = RECORD.zero((n,))
    td["obs", "pixels"] = (good * 100 + 20).to(torch.uint8).reshape(n, 1, 1, 1).expand(n, 1, H, H).clone()
    td["action", "index"] = action
    td["reward"][1:] = (action[:-1] == good[:-1]).float()
    td["episode_id"] = torch.full((n,), eid)
    td["t"] = torch.arange(n)
    td["valid"] = torch.ones(n, dtype=torch.bool)
    td["is_init"] = td["t"] == 0
    td["terminated"] = td["t"] == n - 1
    td["mask", "valid_action"] = td["t"] < n - 1
    return td


def adapter(**kw) -> GymAdapter:
    return GymAdapter(lambda: MockEnv(**kw), seed=0)


def build_rainbow(env: GymAdapter, capacity=5000, seed=0, selectors=(), next_action=None):
    torch.manual_seed(seed)
    counters = Counters()
    spec = record_spec(env.record_spec, env.action_spec, selectors)
    buffer = ReplayBuffer(spec, capacity, sampler=AnchorSampler(prioritized=True), seed=seed)
    program = Program(
        source=BufferSource(buffer),
        stages=rainbow_stages(next_action=next_action),
        optimize=SingleOptimizer(adam(lr=1e-3), grad_transforms={"clip": ClipNorm(10.0)}),
        loop=Replay(batch_size=32),
    )
    algo = PipelineAlgorithm({"main": program})
    algo.build(make_model(), counters)
    return algo, counters, spec, buffer
