"""Hybrid actions (00 §4, 04 §2, 02 §4): composite policies, conditional fields, hybrid codecs, the hybrid preset."""

import math

import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus import plugins
from hollow_knight_rl_plus.agent.distributions import (
    BetaPolicy,
    CategoricalDist,
    CategoricalPolicy,
    CompositePolicy,
)
from hollow_knight_rl_plus.agent.selectors import ActorContext, Sample
from hollow_knight_rl_plus.cli import compose
from hollow_knight_rl_plus.core import keys as K
from hollow_knight_rl_plus.core.counters import Counters
from hollow_knight_rl_plus.core.specs import Bounded, Categorical, Composite
from hollow_knight_rl_plus.envs.base.codecs import BinnedParameterized, Parameterized
from hollow_knight_rl_plus.envs.base.inputs import InputEvent, InputTimeline
from hollow_knight_rl_plus.envs.sim.mock import mock_hybrid
from hollow_knight_rl_plus.runners.build import BuildError, build_run
from hollow_knight_rl_plus.runners.collector import CollectTarget
from hollow_knight_rl_plus.runners.schedule import CollectSpec, LearnSpec, Phase
from tests.components.test_ppo import _budget

N, B = 3, 5
SPEC = Composite(
    type=Categorical(N), duration=Bounded((N,), torch.tensor([0.0, 0.1, 0.2]), torch.tensor([0.0, 0.5, 1.0]))
)


def hybrid_policy() -> CompositePolicy:
    policy = CompositePolicy(
        {"type": CategoricalPolicy("pred/logits", field="type"), "duration": BetaPolicy("pred/a", "pred/b")},
        conditional={"duration": "type"},
    )
    policy.bind(SPEC)
    return policy


def batch() -> TensorDict:
    g = torch.Generator().manual_seed(0)
    return TensorDict(
        {
            ("pred", "logits"): torch.randn(B, N, generator=g),
            ("pred", "a"): 1 + torch.rand(B, N, generator=g) * 3,
            ("pred", "b"): 1 + torch.rand(B, N, generator=g) * 3,
        },
        batch_size=[B],
    )


def test_conditional_log_prob_counts_only_the_chosen_branch():
    td = batch()
    dist = hybrid_policy()(td)
    action = dist.sample(torch.Generator().manual_seed(1))
    assert set(action.keys()) == {"type", "duration"} and action["duration"].shape == (B, N)
    assert SPEC.contains(action)
    expected = []
    for i in range(B):
        k = int(action["type"][i])
        lp = td["pred", "logits"][i].log_softmax(-1)[k]
        low, high = SPEC["duration"].bounds()
        if high[k] > low[k]:
            w = float(high[k] - low[k])
            z = (action["duration"][i, k] - float(low[k])) / w
            beta = torch.distributions.Beta(td["pred", "a"][i, k], td["pred", "b"][i, k])
            lp = lp + beta.log_prob(z) - math.log(w)
        expected.append(lp)
    assert torch.allclose(dist.log_prob(action), torch.stack(expected), atol=1e-5)
    # changing an unchosen branch's duration changes nothing
    other = action.clone()
    other["duration"] = torch.where(
        torch.nn.functional.one_hot(action["type"], N).bool(),
        action["duration"],
        torch.full_like(action["duration"], 0.3),
    ).clamp(*[b.float() for b in SPEC["duration"].bounds()])
    assert torch.allclose(dist.log_prob(other), dist.log_prob(action))


def test_conditional_entropy_matches_its_definition_and_a_monte_carlo_estimate():
    td = batch()
    dist = hybrid_policy()(td)
    p = td["pred", "logits"].softmax(-1)
    h_type = CategoricalDist(td["pred", "logits"]).entropy()
    h_dur = dist.fields["duration"].entropy()  # [B, N], 0 for the fixed type 0
    assert (h_dur[:, 0] == 0).all()
    assert torch.allclose(dist.entropy(), h_type + (p * h_dur).sum(-1), atol=1e-6)
    g = torch.Generator().manual_seed(2)
    samples = [dist.log_prob(dist.sample(g)) for _ in range(4000)]
    assert torch.allclose(-torch.stack(samples).mean(0), dist.entropy(), atol=0.06)


def test_binned_conditional_categorical_scores_one_bin_under_the_chosen_type():
    spec = Composite(type=Categorical(N), duration_bin=Categorical(4))
    policy = CompositePolicy(
        {
            "type": CategoricalPolicy("pred/logits", field="type"),
            "duration_bin": CategoricalPolicy("pred/bins", field="duration_bin", mask_key=None),
        },
        conditional={"duration_bin": "type"},
    )
    policy.bind(spec)
    td = TensorDict({("pred", "logits"): torch.randn(B, N), ("pred", "bins"): torch.randn(B, N, 4)}, batch_size=[B])
    dist = policy(td)
    action = dist.sample()
    assert action["duration_bin"].shape == (B,) and spec.contains(action)
    rows = torch.arange(B)
    expected = (
        td["pred", "logits"].log_softmax(-1)[rows, action["type"]]
        + td["pred", "bins"].log_softmax(-1)[rows, action["type"], action["duration_bin"]]
    )
    assert torch.allclose(dist.log_prob(action), expected, atol=1e-6)


def test_sample_writes_every_field_and_its_log_prob():
    policy = hybrid_policy()
    sel = Sample(dist=policy)
    assert sel.compatible(SPEC) and not Sample().compatible(SPEC)
    td = batch()
    out = sel(td, ActorContext(counters=Counters().snapshot(), action_spec=SPEC))
    action = out.get(K.ACTION)
    assert SPEC.contains(action)
    assert torch.allclose(out.get(K.BEHAVIOR_LOG_PROB), policy(td).log_prob(action))


def test_selectors_that_cannot_act_on_a_hybrid_action_fail_the_build_clearly():
    for algo, schedule in (("rainbow", "tiny"), ("ppo", "tiny_onpolicy")):
        cfg = compose(["env=mock_hybrid", f"algo={algo}", f"schedule={schedule}", "run.device=cpu"])
        with pytest.raises(BuildError, match=r"actor.selector: .* cannot act on this env's action .*model.dist"):
            build_run(cfg, plugins.registry(), device="cpu")


def test_gym_dict_action_spaces_become_action_fields():
    env = mock_hybrid(seed=0)
    assert set(env.action_spec.keys()) == {("type",), ("duration",)}
    env.open()
    env.reset()
    action = TensorDict({("action", "type"): torch.tensor([1]), ("action", "duration"): torch.zeros(1, 3)}, [1])
    rec = env.step(action)
    assert rec.batch_size == torch.Size([1])
    env.close()


def hybrid_build(*overrides):
    cfg = compose(["env=mock_hybrid", "algo=ppo_hybrid", "schedule=tiny_onpolicy", "run.device=cpu", *overrides])
    return build_run(cfg, plugins.registry(), device="cpu")


def test_the_hybrid_preset_stores_both_fields_and_trains_both_heads():
    b = hybrid_build()
    spec = b.record_spec[K.ACTION]
    assert set(spec.keys()) == {("type",), ("duration",)}
    runner = b.algorithm.runners["main"]
    params = lambda: [p.detach().clone() for p in b.algorithm.model.select("duration_head")]
    collector, learner = b.runner.collector, b.runner.learner
    collector.open()
    try:
        learner.publish_weights()
        collector.collect(CollectTarget(steps=40))
        rollout = runner.program.source.snapshot()
        before = params()
        learner.update(_budget())
    finally:
        collector.close()
    real = rollout.get(K.MASK_VALID_ACTION) & rollout.get(("mask", "observed"))
    assert spec.contains(rollout.get(K.ACTION)[real])
    lp = rollout.get(K.BEHAVIOR_LOG_PROB)[real]
    assert torch.isfinite(lp).all()
    assert any(not torch.equal(a, c) for a, c in zip(before, params(), strict=True))  # the duration head learns


def test_ppo_learns_the_duration_as_well_as_the_type():
    """Right type with random durations scores about 8.1 of 12; a perfect policy 12. 16k steps, eval by mode."""
    torch.manual_seed(0)
    b = hybrid_build("algo.programs.main.stages.optimize.optimizer.lr=1e-3", "run.seed=1")
    dist = b.runner.collector.actor.selector.dist
    schedule = [
        Phase(
            "train",
            {"env_steps": 16384},
            CollectSpec(mode="train", target=CollectTarget(steps=256)),
            LearnSpec(trigger="every_k_steps", per_trigger=1),
        ),
        Phase(
            "eval",
            {"phase.episodes": 10},
            CollectSpec(mode="eval", selector=Sample(mode=True, dist=dist), sinks=[], target=CollectTarget(episodes=1)),
        ),
    ]
    report = b.runner.run(schedule)
    assert report.metrics["eval/return_mean"] >= 9.0, report.metrics


# --- codecs -------------------------------------------------------------------------------------

MACROS = ["noop", "left", "right+jump", "attack!", "left+attack!"]


def act(kind: int, duration: float, n: int = len(MACROS)) -> TensorDict:
    return TensorDict({"type": torch.tensor(kind), "duration": torch.full((n,), duration)}, batch_size=[])


def events(tl: InputTimeline) -> set[tuple[float, str, float]]:
    return {(round(e.at, 6), e.input, e.value) for e in tl.events}


def test_parameterized_holds_for_the_duration_and_carries_long_holds():
    codec = Parameterized(MACROS, low=0.05, high=0.6)
    low, high = codec.action_spec["duration"].bounds()
    assert low.tolist() == [0.0, 0.05, 0.05, 0.0, 0.05] and high[0] == high[3] == 0  # nothing held: fixed
    s0 = codec.initial_state()
    tl, s1 = codec.decode(act(1, 0.05), TensorDict(), s0, 0.1)
    assert events(tl) == {(0.0, "left", 1.0), (0.05, "left", 0.0)}
    assert (s1["held"] == 0).all()
    tl, s1 = codec.decode(act(2, 0.25), TensorDict(), s0, 0.1)  # beyond the tick: no release, 0.15 s carried
    assert events(tl) == {(0.0, "right", 1.0), (0.0, "jump", 1.0)}
    tl, s2 = codec.decode(act(3, 0.0), TensorDict(), s1, 0.1)  # an attack tap keeps the carried hold
    assert {(0.0, "jump", 1.0), (0.05, "attack", 0.0)} <= events(tl)
    tl, s3 = codec.decode(act(4, 0.0), TensorDict(), s2, 0.1)  # left ends the carried right; jump goes on
    pressed = {e.input for e in tl.events if e.value > 0}
    assert "right" not in pressed and {"left", "jump", "attack"} <= pressed
    assert (0.05, "jump", 0.0) in events(tl) and (s3["held"] == 0).all()


def test_parameterized_encodes_hold_lengths_and_tick_long_presses():
    codec = Parameterized(MACROS, low=0.05, high=0.6)
    observed = InputTimeline((InputEvent(0.0, "left", 1.0), InputEvent(0.03, "left", 0.0)))
    action, _ = codec.encode(observed, codec.initial_state(), 0.1)
    assert int(action["type"]) == 1 and float(action["duration"][1]) == pytest.approx(0.05)  # clamped to low
    observed = InputTimeline((InputEvent(0.02, "right", 1.0), InputEvent(0.02, "jump", 1.0)))
    action, _ = codec.encode(observed, codec.initial_state(), 0.1)
    assert int(action["type"]) == 2 and float(action["duration"][2]) == pytest.approx(0.08)
    assert float(codec.encode_pressed({"left"}, tick_s=0.1)["duration"][1]) == pytest.approx(0.1)
    with pytest.raises(ValueError, match="tick_s"):
        codec.encode_pressed({"left"})


def test_binned_parameterized_uses_the_bins():
    codec = BinnedParameterized(MACROS, durations=[0.05, 0.1, 0.3])
    assert codec.action_spec["duration_bin"].n == 3
    tl, state = codec.decode(
        TensorDict({"type": torch.tensor(1), "duration_bin": torch.tensor(2)}), TensorDict(), codec.initial_state(), 0.1
    )
    assert events(tl) == {(0.0, "left", 1.0)} and float(state["held"][0]) == pytest.approx(0.2)
    assert int(codec.encode_pressed({"left"}, tick_s=0.12)["duration_bin"]) == 1
