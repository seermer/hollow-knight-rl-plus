"""PPO pieces: GAE, rollouts, the epochs loop and its version check, the sampling selector, learning on MockEnv."""

import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus import plugins
from hollow_knight_rl_plus.agent.distributions import CategoricalDist
from hollow_knight_rl_plus.agent.selectors import ActorContext, MaskedSample, Sample
from hollow_knight_rl_plus.cli import compose
from hollow_knight_rl_plus.components.algorithm import StalePolicyError
from hollow_knight_rl_plus.core import keys as K
from hollow_knight_rl_plus.core.counters import CounterSnapshot
from hollow_knight_rl_plus.core.learning import Step
from hollow_knight_rl_plus.core.specs import Categorical, Composite
from hollow_knight_rl_plus.data.replay import ReplayBuffer
from hollow_knight_rl_plus.data.sources import RolloutSource
from hollow_knight_rl_plus.ops.returns import gae
from hollow_knight_rl_plus.runners.build import build_run
from hollow_knight_rl_plus.runners.collector import CollectTarget
from hollow_knight_rl_plus.runners.schedule import CollectSpec, LearnSpec, Phase
from tests.helpers import RECORD, synthetic_episode

G, LAM = 0.9, 0.8


def naive_gae(value, reward, ends_terminal, has_action, next_ok):
    """Position-by-position GAE for one row: ``next_ok[t]`` says record t+1 is usable."""
    t_len = len(value)
    adv = [0.0] * t_len
    mask = [bool(has_action[t] and t + 1 < t_len and next_ok[t]) for t in range(t_len)]
    for t in reversed(range(t_len)):
        if not mask[t]:
            continue
        bootstrap = 0.0 if ends_terminal[t + 1] else value[t + 1]
        delta = reward[t + 1] + G * bootstrap - value[t]
        follow = adv[t + 1] if t + 1 < t_len and mask[t + 1] else 0.0
        adv[t] = delta + G * LAM * follow
    return torch.tensor(adv), torch.tensor(mask)


@pytest.mark.parametrize("ending", ["terminated", "truncated", "cut", "invalid"])
def test_gae_matches_the_definition(ending):
    torch.manual_seed(0)
    n = 8
    value, reward = torch.randn(n), torch.randn(n)
    terminated = torch.zeros(n, dtype=torch.bool)
    truncated = torch.zeros(n, dtype=torch.bool)
    valid = torch.ones(n, dtype=torch.bool)
    valid_action = torch.ones(n, dtype=torch.bool)
    if ending in ("terminated", "truncated"):
        (terminated if ending == "terminated" else truncated)[-1] = True
        valid_action[-1] = False  # the final record has no action
    if ending == "invalid":
        valid[4] = False
    out = gae(value, reward, terminated, truncated, G, LAM, valid=valid, valid_action=valid_action)
    next_ok = [bool(valid[t + 1]) if t + 1 < n else False for t in range(n)]
    has_action = [bool(valid_action[t] and valid[t]) for t in range(n)]
    adv, mask = naive_gae(value.tolist(), reward.tolist(), terminated.tolist(), has_action, next_ok)
    assert torch.equal(out.mask, mask)
    assert torch.allclose(out.advantage, adv, atol=1e-6)
    assert torch.allclose(out.ret[mask], (adv + value)[mask], atol=1e-6)
    if ending == "truncated":  # the final record's value is bootstrapped, not dropped
        assert out.advantage[-2] == pytest.approx(float(reward[-1] + G * value[-1] - value[-2]))
    if ending == "cut":
        assert not out.mask[-1] and out.mask[-2]


def test_gae_never_crosses_an_episode_start():
    value = torch.tensor([1.0, 2.0, 3.0, 4.0])
    reward = torch.tensor([0.0, 1.0, 5.0, 1.0])
    is_init = torch.tensor([True, False, True, False])
    zeros = torch.zeros(4, dtype=torch.bool)
    out = gae(value, reward, zeros, zeros, G, LAM, is_init=is_init)
    assert out.mask.tolist() == [True, False, True, False]
    assert out.advantage[0] == pytest.approx(1.0 + G * 2.0 - 1.0)  # no λ-term from the next episode


SPEC = RECORD.merge(Composite().set(K.BEHAVIOR_LOG_PROB, RECORD["reward"]).set(K.BEHAVIOR_POLICY_VERSION, RECORD["t"]))


def records(eid, length, version=0):
    ep = synthetic_episode(eid, length, torch.Generator().manual_seed(eid))
    ep.set(K.BEHAVIOR_LOG_PROB, torch.full((length + 1,), -1.0))
    ep.set(K.BEHAVIOR_POLICY_VERSION, torch.full((length + 1,), version))
    return ep


def test_rollout_snapshot_pads_episode_pieces_and_clears():
    buffer = ReplayBuffer(SPEC, 64)
    source = RolloutSource(buffer)
    buffer.extend(records(0, 4)[2:])  # the tail of an episode cut by the previous rollout
    buffer.extend(records(1, 2))
    buffer.extend(records(2, 5)[:3])  # cut by this rollout's end
    snap = source.snapshot()
    assert snap.batch_size == (3, 3)
    assert snap["mask", "observed"].tolist() == [[True, True, True], [True, True, True], [True, True, True]]
    assert snap["episode_id"][:, 0].tolist() == [0, 1, 2] and snap["t"][0].tolist() == [2, 3, 4]
    buffer.extend(records(3, 6))
    snap = source.snapshot()
    assert snap.batch_size == (4, 7)
    assert snap["mask", "observed"].sum().item() == 3 + 3 + 3 + 7
    assert (snap["info", "index"][~snap["mask", "observed"]] == -1).all()
    source.clear()
    assert len(source) == 0 and source.snapshot().batch_size.numel() == 0
    small = RolloutSource(ReplayBuffer(SPEC, 4))
    small.rollout_buffer.extend(records(0, 2))
    small.rollout_buffer.extend(records(1, 2))
    with pytest.raises(RuntimeError, match="capacity"):
        small.snapshot()


class SeenPositions(Step):
    """Records the storage index of every position a minibatch holds."""

    def __init__(self):
        self.requires = {K.INFO_INDEX: None}
        self.seen: list[list[int]] = []

    def describe(self, available, model):
        return Composite()

    def __call__(self, batch, ctx):
        self.seen.append(batch.get(K.INFO_INDEX).reshape(-1).tolist())
        return batch


def ppo_build(*overrides):
    cfg = compose(["algo=ppo", "schedule=tiny_onpolicy", "env.size=36", "run.device=cpu", *overrides])
    return build_run(cfg, plugins.registry(), device="cpu")


def test_epochs_use_every_position_once_per_epoch_then_clear():
    b = ppo_build("algo.programs.main.loop.epochs=3", "algo.programs.main.loop.minibatches=5")
    runner = b.algorithm.runners["main"]
    seen = SeenPositions()
    seen.name = "seen"
    runner.plan.stages["minibatch"].append(seen)
    collector, learner = b.runner.collector, b.runner.learner
    collector.open()
    try:
        learner.publish_weights()
        collector.collect(CollectTarget(steps=50))
        source = runner.program.source
        rollout = source.snapshot()
        report = learner.update(_budget())
    finally:
        collector.close()
    assert report.updates["main"] == 15 and len(seen.seen) == 15
    per_epoch = [sorted(x for mb in seen.seen[i * 5 : (i + 1) * 5] for x in mb) for i in range(3)]
    assert per_epoch[0] == per_epoch[1] == per_epoch[2]
    assert len(per_epoch[0]) == len(set(per_epoch[0]))  # no position twice in an epoch
    observed = rollout["mask", "observed"]
    # trained: every record with an action and a next record; not the final records nor the cut tail
    assert 40 <= len(per_epoch[0]) < int(observed.sum())
    assert len(source) == 0  # cleared after the update


def test_epochs_shuffle_follows_the_run_seed():
    def first_order(seed):
        loop = ppo_build(f"run.seed={seed}").algorithm.runners["main"].program.loop
        return torch.randperm(64, generator=loop.generator).tolist()

    assert first_order(0) == first_order(0)
    assert first_order(0) != first_order(1)


def test_step_based_ppo_trains_every_action_with_the_actor_observation():
    b = ppo_build("env.episode_length=5", "algo.programs.main.loop.epochs=1", "algo.programs.main.loop.minibatches=1")
    runner = b.algorithm.runners["main"]
    trained = []

    class CheckBehavior(Step):
        def __call__(self, batch, ctx):
            action = batch["action", "index"]
            log_prob = CategoricalDist(batch["pred", "logits"]).log_prob(action)
            torch.testing.assert_close(log_prob, batch[K.BEHAVIOR_LOG_PROB], atol=2e-6, rtol=0)
            trained.append(sorted(zip(batch[K.EPISODE_ID].flatten().tolist(), batch[K.T].flatten().tolist())))
            return batch

    check = CheckBehavior()
    check.name = "check_behavior"
    runner.plan.stages["losses"].append(check)
    report = b.runner.run(
        [
            Phase(
                "train",
                {"env_steps": 12},
                CollectSpec(mode="train", target=CollectTarget(steps=4)),
                LearnSpec(trigger="every_k_steps", per_trigger=1),
            )
        ]
    )
    assert trained == [
        [(0, 0), (0, 1), (0, 2), (0, 3)],
        [(0, 4), (1, 0), (1, 1), (1, 2)],
        [(1, 3), (1, 4), (2, 0), (2, 1)],
    ]
    assert report.metrics["main/metric/rollout_positions"] == 4
    assert report.metrics["main/metric/stale"] == 0


def _budget():
    from hollow_knight_rl_plus.core.learning import UpdateBudget

    return UpdateBudget(updates=1)


def test_rollout_from_another_version_is_refused():
    b = ppo_build()
    collector, learner = b.runner.collector, b.runner.learner
    collector.open()
    try:
        learner.publish_weights()
        collector.collect(CollectTarget(steps=20))
        learner.publish_weights()  # the learner moved on: the rollout is from version 0, it is at 1
        with pytest.raises(StalePolicyError, match="learner at 1"):
            learner.update(_budget())
        collector.collect(CollectTarget(steps=20))  # collected with version 1 after a poll
        assert learner.update(_budget()).updates["main"] > 0
    finally:
        collector.close()


def test_kl_early_stop_ends_the_epochs():
    b = ppo_build(
        "+algo.programs.main.stages.after.kl={_target_:KLEarlyStop,target_kl:-1.0}",
        "algo.programs.main.loop.epochs=4",
    )
    collector, learner = b.runner.collector, b.runner.learner
    collector.open()
    try:
        learner.publish_weights()
        collector.collect(CollectTarget(steps=40))
        report = learner.update(_budget())
    finally:
        collector.close()
    assert report.updates["main"] == 1 and report.stopped_early
    assert report.metrics["main/metric/epochs_stopped"] == 1.0


def test_sample_selector_writes_the_behaviour_log_prob_of_legal_actions():
    logits = torch.tensor([[2.0, 0.0, -1.0]]).expand(500, 3)
    legal = torch.tensor([[True, False, True]]).expand(500, 3)
    td = TensorDict({("pred", "logits"): logits, ("mask", "action"): legal}, batch_size=[500])
    ctx = ActorContext(
        counters=CounterSnapshot(),
        action_spec=Composite(index=Categorical(3)),
        rng=torch.Generator().manual_seed(0),
    )
    assert set(Sample()(td, ctx)["action", "index"].tolist()) == {0, 1, 2}  # the mask is ignored
    out = MaskedSample()(td, ctx)
    a = out["action", "index"]
    assert set(a.tolist()) == {0, 2}
    expected = CategoricalDist(logits, legal).log_prob(a)
    assert torch.allclose(out["behavior", "log_prob"], expected)
    assert torch.allclose(expected[a == 0], torch.tensor(2.0) - torch.logsumexp(torch.tensor([2.0, -1.0]), 0))
    assert (MaskedSample(mode=True)(td, ctx)["action", "index"] == 0).all()


def test_ppo_learns_mock_env():
    """The preset learns MockEnv (optimal return 12, random 4) within 8k steps; evaluated with the most likely
    action. (PPO makes ~500 gradient steps here where the Rainbow preset makes 8k, so it learns more slowly.)"""
    torch.manual_seed(0)
    b = ppo_build("algo.programs.main.stages.optimize.optimizer.lr=1e-3", "run.seed=1")
    schedule = [
        Phase(
            "train",
            {"env_steps": 8192},
            CollectSpec(mode="train", target=CollectTarget(steps=256)),
            LearnSpec(trigger="every_k_steps", per_trigger=1),
        ),
        Phase(
            "eval",
            {"phase.episodes": 10},
            CollectSpec(mode="eval", selector=Sample(mode=True), sinks=[], target=CollectTarget(episodes=1)),
        ),
    ]
    report = b.runner.run(schedule)
    assert report.metrics["eval/return_mean"] >= 10.0, report.metrics


def test_life_loss_ends_returns_but_not_the_game():
    from hollow_knight_rl_plus.components.prepare import LifeLossTerminal

    step = LifeLossTerminal()
    step.name = "life"
    batch = TensorDict(
        {
            ("signals", "lives"): torch.tensor([[5.0, 5, 4, 4, 3, 5, 5]]),
            "terminated": torch.zeros(1, 7, dtype=torch.bool),
            "is_init": torch.tensor([[1, 0, 0, 0, 0, 1, 0]]).bool(),
            ("mask", "observed"): torch.tensor([[1, 1, 1, 1, 1, 1, 1]]).bool(),
        },
        batch_size=[1, 7],
    )
    # a drop marks the record where it shows; a new episode's higher count is not a loss
    assert step(batch, None)["terminated"].int().tolist() == [[0, 0, 1, 0, 1, 0, 0]]
    value = torch.zeros(7)
    reward = torch.ones(7)
    out = gae(
        value, reward, batch["terminated"][0], torch.zeros(7, dtype=torch.bool), G, LAM, is_init=batch["is_init"][0]
    )
    assert out.mask[1] and out.advantage[1] == pytest.approx(1.0)  # no bootstrap across the lost life
    assert out.mask[2]  # the next life starts at the record of the loss


def test_augmentation_before_a_behaviour_comparison_is_refused():
    """DrQ's random shift changes the frames after acting; PPO's ratio would compare against a representation the
    actor never saw (05 §7.1). PPO does not declare the tag, so the trick is refused; forced in, the build fails and
    names it."""
    from hollow_knight_rl_plus.core.pipeline import PipelineError

    with pytest.raises(PipelineError, match=r"ClippedSurrogate.*augment"):
        ppo_build("+algo.programs.main.supports=[obs_augmentation]", "+trick=[drq]")
    from hollow_knight_rl_plus.core.patches import PatchError

    with pytest.raises(PatchError, match="changed nothing"):  # PPO does not declare obs_augmentation
        ppo_build("+trick=[drq]")
    rainbow = build_run(
        compose(["env.size=36", "schedule=tiny", "run.device=cpu", "+trick=[drq]"]), plugins.registry(), device="cpu"
    )
    assert [p.trick for p in rainbow.patches] == ["drq"]  # no behaviour comparison there: allowed
