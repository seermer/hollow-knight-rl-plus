"""Schedules, selectors, the acting-path validator and the actor."""

from typing import ClassVar

import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus.agent.actor import Actor, LocalWeightSync
from hollow_knight_rl_plus.agent.schedules import Constant, Cosine, Exponential, Linear, Piecewise
from hollow_knight_rl_plus.agent.selectors import (
    ActorContext,
    EpsilonGreedy,
    Greedy,
    MaskedEpsilonGreedy,
    MaskedGreedy,
    MaskedUniform,
    Uniform,
)
from hollow_knight_rl_plus.components.prepare import NStepReturn, StackFrames
from hollow_knight_rl_plus.core.counters import CounterSnapshot
from hollow_knight_rl_plus.core.learning import Step
from hollow_knight_rl_plus.core.pipeline import PipelineError, plan_acting
from hollow_knight_rl_plus.core.specs import Categorical, Composite, Meta, Unbounded
from hollow_knight_rl_plus.ops.frames import stack_frames
from tests.helpers import RECORD, A, make_model, synthetic_episode

ACTION_SPEC = Composite(index=Categorical(A))


def snap(**kw) -> CounterSnapshot:
    return CounterSnapshot(**kw)


def test_schedules():
    assert Constant(0.3)(snap()) == 0.3
    lin = Linear(1.0, 0.1, steps=100, delay=10)
    assert lin(snap(env_steps=0)) == 1.0 and lin(snap(env_steps=60)) == pytest.approx(0.55)
    assert lin(snap(env_steps=10_000)) == pytest.approx(0.1)
    assert Linear(0.0, 1.0, 10, counter="updates.main")(snap(updates={"main": 5})) == 0.5
    assert Exponential(1.0, 0.5, steps=10, floor=0.2)(snap(env_steps=10)) == 0.5
    assert Exponential(1.0, 0.5, steps=10, floor=0.2)(snap(env_steps=100)) == 0.2
    assert Cosine(1.0, 0.0, 10)(snap(env_steps=5)) == pytest.approx(0.5)
    pw = Piecewise([(0, 0.0), (10, 1.0), (20, 0.0)])
    assert pw(snap(env_steps=5)) == 0.5 and pw(snap(env_steps=15)) == 0.5 and pw(snap(env_steps=99)) == 0.0


def ctx(seed=0):
    return ActorContext(counters=snap(), action_spec=ACTION_SPEC, rng=torch.Generator().manual_seed(seed))


def test_only_masked_selectors_use_the_mask():
    q = torch.tensor([[1.0, 5.0, 3.0]])
    td = TensorDict({("pred", "q"): q, ("mask", "action"): torch.tensor([[True, False, True]])}, batch_size=[1])
    assert Greedy()(td, ctx())["action", "index"].item() == 1  # as in Rainbow: the mask is ignored
    assert MaskedGreedy()(td, ctx())["action", "index"].item() == 2
    assert ("mask", "action") in MaskedGreedy().requires and not Greedy().optional


def test_epsilon_greedy_and_uniform():
    td = TensorDict(
        {
            ("pred", "q"): torch.tensor([[1.0, 5.0, 3.0]]).expand(2000, 3),
            ("mask", "action"): torch.tensor([[True, True, False]]).expand(2000, 3),
        },
        batch_size=[2000],
    )
    assert (EpsilonGreedy(0.0)(td, ctx())["action", "index"] == 1).all()
    out = EpsilonGreedy(1.0)(td, ctx())
    assert set(out["action", "index"].tolist()) == {0, 1, 2} and (out["behavior", "epsilon"] == 1.0).all()
    assert set(MaskedEpsilonGreedy(1.0)(td, ctx())["action", "index"].tolist()) == {0, 1}
    assert set(Uniform()(td, ctx())["action", "index"].tolist()) == {0, 1, 2}
    assert set(MaskedUniform()(td, ctx())["action", "index"].tolist()) == {0, 1}


def test_plan_acting_sizes_history_and_rejects_privileged_reads():
    model = make_model()
    plan = plan_acting(RECORD, {"frames": StackFrames(4)}, model, model.acting, (("pred", "q"),))
    assert plan.history == 4 and plan.spec["obs/pixels"].shape[0] == 4

    with pytest.raises(PipelineError, match="lookahead 0"):
        plan_acting(
            RECORD, {"frames": StackFrames(4), "nstep": NStepReturn(3)}, model, model.acting, allow_privileged=True
        )

    # a module reading a privileged mod signal is rejected unless explicitly allowed
    leaky = RECORD.set("obs/pixels", RECORD["obs/pixels"].with_meta(privileged=True, provenance="mod"))
    model = make_model()
    with pytest.raises(PipelineError, match="privileged"):
        plan_acting(leaky, {}, model, model.acting)
    plan_acting(leaky, {}, model, model.acting, allow_privileged=True)

    with pytest.raises(PipelineError, match="selector needs"):
        plan_acting(RECORD, {}, model, model.acting, (("pred", "nope"),))

    # the model was materialised for 1 channel; 4 stacked channels no longer fit -> build error, not a crash
    with pytest.raises(PipelineError, match="cannot run"):
        plan_acting(RECORD, {"frames": StackFrames(4)}, model, model.acting)


class Recording(Greedy):
    """Greedy that also keeps the observation the modules saw."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def __call__(self, td, ctx):
        self.seen.append(td["obs", "pixels"].clone())
        return super().__call__(td, ctx)


def test_actor_stacks_frames_like_learning_and_resets_at_episode_start():
    model = make_model()
    selector = Recording()
    plan = plan_acting(RECORD, {"frames": StackFrames(4)}, model, model.acting, selector.requires)
    actor = Actor(model, plan, selector, ACTION_SPEC)
    ep1 = synthetic_episode(1, 5, torch.Generator().manual_seed(0))
    ep2 = synthetic_episode(2, 3, torch.Generator().manual_seed(1))
    for ep in (ep1, ep2):
        for t in range(ep.batch_size[0]):
            out = actor.act(ep[t : t + 1], snap())
            assert out["action", "index"].shape == (1,)
            assert out["behavior", "policy_version"].item() == -1
    # learning-time stacking of the same episodes gives the same inputs
    expected = []
    for ep in (ep1, ep2):
        stacked, _ = stack_frames(ep["obs", "pixels"][None], ep["is_init"][None], 4)
        expected += list(stacked[0])
    assert all(torch.equal(a[0], b) for a, b in zip(selector.seen, expected, strict=True))


def test_weight_sync_reaches_the_actor():
    model = make_model()
    plan = plan_acting(RECORD, {"frames": StackFrames(4)}, model, model.acting, (("pred", "q"),))
    actor = Actor(model, plan, Greedy(), ACTION_SPEC)
    sync = LocalWeightSync(model.acting)
    assert sync.poll() is None
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    sync.publish(model, version=3)
    packet = sync.poll()
    assert packet is not None and sync.poll() is None  # delivered once
    actor.load_weights(packet)
    assert actor.policy_version == 3
    for (k, a), (_, b) in zip(model.state_dict().items(), actor.model.state_dict().items(), strict=True):
        assert torch.equal(a, b), k


@pytest.mark.parametrize("source", ["cpu", "cuda"])
def test_repeated_weight_loads_use_the_fast_copy(source):
    """After the first load the actor copies into its own tensors (grouped transfers), also across devices."""
    if source == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    model = make_model()
    plan = plan_acting(RECORD, {"frames": StackFrames(4)}, model, model.acting, (("pred", "q"),))
    actor = Actor(model, plan, Greedy(), ACTION_SPEC)
    sync = LocalWeightSync(model.acting)
    learner = model.to(source)  # planning materialised it; the actor holds its own copy
    for version in range(3):
        with torch.no_grad():
            for p in learner.parameters():
                p.normal_()
        sync.publish(learner, version=version)
        packet = sync.poll()
        assert packet is not None
        actor.load_weights(packet)
        mine = actor.model.state_dict()
        for k, v in packet.state.items():
            assert torch.equal(mine[k], v.cpu()), k
    assert actor._targets is not None  # the fast path was taken after the first load


def test_actor_modes_control_noise():
    model = make_model()
    plan = plan_acting(RECORD, {"frames": StackFrames(4)}, model, model.acting, (("pred", "q"),))
    actor = Actor(model, plan, Greedy(), ACTION_SPEC)
    rec = synthetic_episode(1, 2, torch.Generator().manual_seed(0))[0:1]
    eps = [m.weight_eps.clone() for m in actor.model.modules() if hasattr(m, "weight_eps")]
    actor.set_mode("eval")
    actor.act(rec, snap())
    assert all(
        torch.equal(a, m.weight_eps)
        for a, m in zip(eps, [m for m in actor.model.modules() if hasattr(m, "weight_eps")], strict=True)
    )
    actor.set_mode("train")
    actor.act(rec, snap())
    assert not torch.equal(eps[0], next(m for m in actor.model.modules() if hasattr(m, "weight_eps")).weight_eps)
    with pytest.raises(ValueError):
        actor.set_mode("explore")


def test_exploration_is_its_own_switch_not_the_training_flag():
    """NoisyNet exploration is inference with noise: the actor stays in eval() (so normalisation and dropout behave
    as at inference) in both modes, and only evaluation turns noise off. The learner trains with noise on."""
    from hollow_knight_rl_plus.nn.layers import NoisyLinear

    model = make_model()
    plan = plan_acting(RECORD, {"frames": StackFrames(4)}, model, model.acting, (("pred", "q"),))
    actor = Actor(model, plan, Greedy(), ACTION_SPEC)
    rec = synthetic_episode(1, 2, torch.Generator().manual_seed(0))[0:1]
    actor.act(rec, snap())  # materialise lazy layers
    noisy = [m for m in actor.model.modules() if isinstance(m, NoisyLinear)]
    assert noisy
    for mode, on in (("train", True), ("eval", False), ("train", True)):
        actor.set_mode(mode)
        assert not any(m.training for m in actor.model.modules()), mode  # inference in both modes
        assert all(m.explore is on for m in noisy), mode

    layer = NoisyLinear(4, 3)
    x = torch.randn(2, 4)
    layer.eval()  # eval() alone does not remove the noise
    assert not torch.allclose(layer(x), torch.nn.functional.linear(x, layer.weight_mu, layer.bias_mu))
    layer.explore = False
    layer.train()  # nor does train() add it back
    assert torch.allclose(layer(x), torch.nn.functional.linear(x, layer.weight_mu, layer.bias_mu))
    assert all(m.explore for m in model.modules() if isinstance(m, NoisyLinear))  # the learner's copy is untouched


def test_privileged_meta_is_respected_for_selector_inputs():
    model = make_model()
    spec = RECORD.set("mask/action", Unbounded((A,), torch.bool, meta=Meta(privileged=True)))
    with pytest.raises(PipelineError, match="mask/action"):
        plan_acting(spec, {}, model, model.acting, (("pred", "q"), ("mask", "action")))


class CopyPixels(Step):
    """Acting step 1 of a chain: writes ``aux/pixels`` (not in records)."""

    requires: ClassVar = {("obs", "pixels"): None}
    provides = (("aux", "pixels"),)

    def describe(self, available, model):
        return Composite().set(("aux", "pixels"), available["obs/pixels"])

    def __call__(self, batch, ctx):
        batch.set(("aux", "pixels"), batch.get(("obs", "pixels")).clone())
        return batch


class CopyAgain(Step):
    """Acting step 2: reads what step 1 made."""

    requires: ClassVar = {("aux", "pixels"): None}
    provides = (("aux", "again"),)

    def describe(self, available, model):
        return Composite().set(("aux", "again"), available["aux/pixels"])

    def __call__(self, batch, ctx):
        batch.set(("aux", "again"), batch.get(("aux", "pixels")))
        return batch


class ReadsAux(Greedy):
    requires = (("pred", "q"), ("aux", "again"))


def test_a_selector_may_read_what_acting_steps_derive():
    model = make_model()
    selector = ReadsAux()
    steps = {"frames": StackFrames(3), "copy": CopyPixels(), "again": CopyAgain()}
    plan = plan_acting(RECORD, steps, model, model.acting, selector.requires)
    actor = Actor(model, plan, Greedy(), ACTION_SPEC)
    actor.set_selector(selector)  # aux/again is made each decision, not read from the history
    assert plan.history == 3


def test_a_chain_of_acting_steps_reads_only_record_keys_from_records():
    model = make_model()
    plan = plan_acting(RECORD, {"copy": CopyPixels(), "again": CopyAgain()}, model, model.acting, (("pred", "q"),))
    assert ("aux", "pixels") not in plan.record_inputs and ("obs", "pixels") in plan.record_inputs
    actor = Actor(model, plan, Greedy(), ACTION_SPEC)
    ep = synthetic_episode(1, 3, torch.Generator().manual_seed(0))
    for t in range(3):
        assert actor.act(ep[t : t + 1], snap())["action", "index"].shape == (1,)


class WritesAux(Step):
    """Declares the whole ``aux`` subtree; writes ``aux/q``."""

    requires: ClassVar = {("obs", "pixels"): None}
    provides = (("aux",),)

    def describe(self, available, model):
        return Composite().set(("aux", "q"), Unbounded((A,)))

    def __call__(self, batch, ctx):
        batch.set(("aux", "q"), torch.zeros(*batch.batch_size, A))
        return batch


class ReadsAuxQ(Greedy):
    def __init__(self):
        super().__init__(q_key="aux/q")


def test_a_selector_may_read_a_key_nested_below_what_a_step_declares():
    model = make_model()
    selector = ReadsAuxQ()
    plan = plan_acting(RECORD, {"aux": WritesAux()}, model, model.acting, selector.requires)
    assert ("aux", "q") not in plan.record_inputs
    actor = Actor(model, plan, selector, ACTION_SPEC)
    actor.set_selector(selector)
    ep = synthetic_episode(1, 2, torch.Generator().manual_seed(0))
    assert actor.act(ep[0:1], snap())["action", "index"].shape == (1,)
