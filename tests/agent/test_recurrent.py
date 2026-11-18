"""The recurrent path (04 §1.1, §4.3): state stored with records, learning-time unrolls that match acting, deferred
weights, and a memory task that a recurrent model solves and a feedforward one cannot."""

import os

import pytest
import torch

from hollow_knight_rl_plus import plugins
from hollow_knight_rl_plus.cli import compose
from hollow_knight_rl_plus.components.forward import unroll
from hollow_knight_rl_plus.core import keys as K
from hollow_knight_rl_plus.core.learning import UpdateBudget
from hollow_knight_rl_plus.runners.build import build_run
from hollow_knight_rl_plus.runners.collector import CollectTarget

SMALL = [
    "algo=rainbow_rnn",
    "env.size=8",
    "run.device=cpu",
    "algo.programs.main.stages.prepare.frames.k=1",
    "+model.modules.encoder.channels=[16]",
    "+model.modules.encoder.kernels=[4]",
    "+model.modules.encoder.strides=[2]",
    "model.modules.core.hidden=32",
    "model.modules.q_head.hidden=32",
    "buffer.capacity=4000",
]


def build(*overrides):
    return build_run(compose([*SMALL, "schedule=tiny", *overrides]), plugins.registry(), device="cpu")


def collect_episode(b):
    """One episode through the real collector, returned as stored [T] records."""
    collector, learner = b.runner.collector, b.runner.learner
    collector.open()
    try:
        learner.publish_weights()
        collector.collect(CollectTarget(episodes=1))
    finally:
        collector.close()
    buffer = collector.sinks["replay"].buffer
    return buffer.contents()[0]


def test_records_store_the_state_before_each_step_and_unrolls_reproduce_acting():
    b = build()
    records = collect_episode(b)
    h = records.get(("state", "core", "h"))
    assert torch.equal(h[0], torch.zeros_like(h[0]))  # an episode starts from the initial state
    assert not torch.equal(h[1], h[0])  # and carries the state on
    # the learner's unroll over the stored episode, from its first stored state, gives the actor's q values
    model, actor = b.algorithm.model, b.runner.collector.actor
    window = records.unsqueeze(0).clone()
    window.set(K.MASK_OBSERVED, torch.ones(window.batch_size, dtype=torch.bool))
    model.set_exploration(False)
    actor.model.set_exploration(False)
    with torch.no_grad():
        q_learn = unroll(model.eval(), window, ["encoder", "core", "q_head"]).get(("pred", "q"))[0]
        # stepping the same states through the actor's copy, one record at a time
        q_act = torch.stack(
            [
                actor.model.run(records[t : t + 1].clone(), ["encoder", "core", "q_head"]).get(("pred", "q"))[0]
                for t in range(records.batch_size[0])
            ]
        )
    assert torch.allclose(q_learn, q_act, atol=1e-5)
    # starting the unroll mid-episode from the stored state there gives the same values from that point on
    with torch.no_grad():
        q_mid = unroll(model, window[:, 4:].clone(), ["encoder", "core", "q_head"]).get(("pred", "q"))[0]
    assert torch.allclose(q_mid, q_learn[4:], atol=1e-5)


def test_weights_arriving_mid_episode_wait_for_the_next_episode():
    b = build()
    collector, learner = b.runner.collector, b.runner.learner
    collector.open()
    try:
        learner.publish_weights()
        collector.collect(CollectTarget(steps=3))  # mid-episode
        learner.publish_weights()
        collector.collect(CollectTarget(steps=2))
        assert collector.actor.policy_version == 0  # deferred: the episode keeps the weights it started with
        collector.collect(CollectTarget(finish_episode=True, steps=1))
        collector.collect(CollectTarget(steps=1))  # the next episode starts with the new weights
        assert collector.actor.policy_version == 1
    finally:
        collector.close()
    versions = collector.sinks["replay"].buffer.contents()[0].get(K.BEHAVIOR_POLICY_VERSION)
    episodes = collector.sinks["replay"].buffer.contents()[0].get(K.EPISODE_ID)
    for e in episodes.unique():
        assert versions[episodes == e].unique().numel() == 1  # one version per episode


def test_epochs_refuse_recurrent_models():
    b = build_run(compose(["algo=ppo", "schedule=tiny_onpolicy", "env.size=36", "run.device=cpu"]), plugins.registry())
    b.algorithm.model.recurrent = lambda names=None: ["core"]
    with pytest.raises(NotImplementedError, match="recurrent"):
        b.algorithm.update(UpdateBudget(updates=1))


@pytest.mark.skipif(not os.environ.get("HKRL_SLOW"), reason="about 2 minutes; set HKRL_SLOW=1")
def test_recurrent_model_learns_a_memory_task():
    """The paying action is the previous frame's: from the current frame alone a policy gets chance (4 of 12; the
    feedforward preset stays there). With this tiny network the recurrent preset passes 6 within 5k steps; the
    full-size preset reaches 12 by about 3k (M3 results)."""
    torch.manual_seed(0)
    b = build_run(
        compose(
            [
                *SMALL,
                "+env.delay=1",
                "schedule=smoke",
                "schedule.phases.1.until.env_steps=5000",
                "schedule.phases.1.learn.ratio=0.5",
                "algo.programs.main.stages.optimize.optimizer.lr=1e-3",
                "algo.programs.main.stages.after.target.every=100",
            ]
        ),
        plugins.registry(),
        device="cpu",
    )
    report = b.runner.run(b.schedule)
    assert report.metrics["eval/return_mean"] >= 6.0, report.metrics
