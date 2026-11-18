"""World-model programs (00 §4, 05 §1): latent dynamics as a recurrent core, imagination as a source, actor-critic
steps on imagined rows."""

import os

import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus import plugins
from hollow_knight_rl_plus.agent.selectors import Sample, Uniform
from hollow_knight_rl_plus.cli import compose
from hollow_knight_rl_plus.components.world_model import CONTINUE, IMAGINED, LambdaReturn, LatentKL
from hollow_knight_rl_plus.core import keys as K
from hollow_knight_rl_plus.core.data import SampleRequest
from hollow_knight_rl_plus.core.learning import WindowLayout
from hollow_knight_rl_plus.runners.build import BuildError, build_run
from hollow_knight_rl_plus.runners.collector import CollectTarget
from hollow_knight_rl_plus.runners.schedule import CollectSpec, LearnSpec, Phase

SMALL = [
    "world_model.deter=32",
    "world_model.stoch=4",
    "world_model.classes=4",
    "world_model.feature=48",
    "world_model.horizon=5",
    "model.modules.wm_encoder.hidden=32",
    "algo.programs.world_model.trained=8",
]


def wm_build(*overrides, device="cpu"):
    cfg = compose(
        [
            "algo=dreamer",
            "env.size=36",
            "model.modules.wm_decoder.shape=[1,36,36]",
            "schedule=tiny",
            f"run.device={device}",
            *SMALL,
            *overrides,
        ]
    )
    return build_run(cfg, plugins.registry(), device=device)


class Ctx:
    def __init__(self, t):
        self.layout = WindowLayout(past=0, trained=t - 1, future=1)
        self.scalars = TensorDict({}, batch_size=[])


def collect(b, steps):
    collector = b.runner.collector
    collector.open()
    try:
        b.runner.learner.publish_weights()
        collector.collect(CollectTarget(steps=steps))
    finally:
        collector.close()
    return b.runner.collector.sinks["replay"].buffer


def test_the_learner_reproduces_the_actors_latent_state_from_stored_inputs():
    """Records store the state before each step (04 §1.1). Running the core once at record t from its stored state,
    with the previous action as the learner computes it, gives the deterministic state the actor stored at t + 1:
    acting and learning see the same inputs (PreviousAction at acting time reads the history's decisions)."""
    b = wm_build()
    buffer = collect(b, 30)
    recs = buffer.storage.get(torch.arange(12)).unsqueeze(0)  # one episode of MockEnv: 12 decisions, 13 records
    assert recs[K.IS_INIT][0, 0] and not recs[K.IS_INIT][0, 1:].any()
    model = b.algorithm.model
    runner = b.algorithm.runners["world_model"]
    prev = next(s for s in runner.plan.stages["prepare"] if type(s).__name__ == "PreviousAction")
    window = recs.clone()
    window.set(K.MASK_OBSERVED, torch.ones(1, 12, dtype=torch.bool))
    window = prev(window, None)
    a = recs[K.ACTION]["index"][0]
    assert torch.equal(window["obs", "prev_action"][0, 1:].argmax(-1), a[:-1])
    assert (window["obs", "prev_action"][0, 0] == 0).all()
    with torch.no_grad():
        td = model.run(window.reshape(-1).clone(), ["wm_encoder", "wm_dynamics"])
    h_next = td["next_state", "wm_dynamics", "h"]
    assert torch.allclose(h_next[:-1], recs["state", "wm_dynamics", "h"][0, 1:], atol=1e-5)


def test_imagined_rows_are_aligned_windows():
    b = wm_build()
    collect(b, 60)
    source = b.algorithm.runners["behavior"].program.source
    b.algorithm.model.train()
    out = source.sample(SampleRequest(4, 6, future=1))
    assert out.batch_size == torch.Size([4, 6]) and source.spec.contains(out)
    assert (out[K.REWARD][:, 0] == 0).all() and (out[CONTINUE][:, 0] == 1).all()
    assert ((out[CONTINUE] >= 0) & (out[CONTINUE] <= 1)).all() and out[IMAGINED].all()
    assert not out[K.MASK_VALID_ACTION][:, -1].any() and out[K.MASK_VALID_ACTION][:, :-1].all()
    with pytest.raises(ValueError, match="horizon 5"):
        source.sample(SampleRequest(4, 9))


def test_lambda_return_follows_its_recursion():
    step = LambdaReturn(gamma=0.9, lam=0.5)
    step.name = "returns"
    v = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    r = torch.tensor([[0.0, 1.0, 0.0, 2.0]])
    c = torch.tensor([[1.0, 1.0, 0.5, 1.0]])
    batch = TensorDict(
        {("pred", "value"): v, "reward": r, "terminated": torch.zeros(1, 4, dtype=torch.bool), ("info", "continue"): c},
        [1, 4],
    )
    out = step(batch, Ctx(4))
    r3 = 4.0
    r2 = 2.0 + 0.9 * 1.0 * (0.5 * 4.0 + 0.5 * r3)
    r1 = 0.0 + 0.9 * 0.5 * (0.5 * 3.0 + 0.5 * r2)
    r0 = 1.0 + 0.9 * 1.0 * (0.5 * 2.0 + 0.5 * r1)
    assert torch.allclose(out["target", "return"][0], torch.tensor([r0, r1, r2, r3]))
    assert out["mask", "loss", "returns"][0].tolist() == [True, True, True, False]


def test_latent_kl_trains_the_prior_and_the_posterior_through_separate_terms():
    post = torch.randn(1, 3, 4, 5, requires_grad=True)
    prior = torch.randn(1, 3, 4, 5, requires_grad=True)
    batch = TensorDict({("pred", "post_logits"): post, ("pred", "prior_logits"): prior}, [1, 3])
    for dyn, rep, trained, frozen in ((1.0, 0.0, prior, post), (0.0, 1.0, post, prior)):
        post.grad = prior.grad = None
        step = LatentKL(dyn=dyn, rep=rep, free=0.0)
        step.name = "kl"
        ctx = Ctx(4)
        ctx.layout = WindowLayout(past=0, trained=3, future=0)
        step(batch, ctx)
        ctx.scalars["loss", "kl"].backward()
        assert trained.grad.abs().sum() > 0 and (frozen.grad is None or frozen.grad.abs().sum() == 0)
    step = LatentKL(free=1e6)  # below the free bits nothing is trained
    step.name = "kl"
    ctx = Ctx(4)
    ctx.layout = WindowLayout(past=0, trained=3, future=0)
    post.grad = prior.grad = None
    step(batch, ctx)
    ctx.scalars["loss", "kl"].backward()
    assert post.grad.abs().sum() == 0 and prior.grad.abs().sum() == 0


def test_both_programs_learn_and_the_feature_size_is_checked():
    b = wm_build()
    report = b.runner.run(b.schedule)
    assert b.runner.counters.updates == {"world_model": 6, "behavior": 6}
    for k in ("world_model/loss/recon", "world_model/loss/kl", "behavior/loss/policy", "behavior/loss/value"):
        assert k in report.metrics and report.metrics[k] == report.metrics[k]  # present and not NaN
    with pytest.raises((BuildError, ValueError), match="feature"):
        wm_build("world_model.feature=40")


@pytest.mark.skipif(not os.environ.get("HKRL_SLOW"), reason="about 2 minutes on a GPU; set HKRL_SLOW=1")
def test_the_world_model_preset_learns_mock_env_in_imagination():
    """The policy learns only from imagined rollouts; MockEnv's optimum is 12, random about 4."""
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = compose(["algo=dreamer", "env.size=36", "model.modules.wm_decoder.shape=[1,36,36]", f"run.device={device}"])
    b = build_run(cfg, plugins.registry(), device=device)
    schedule = [
        Phase("warmup", {"env_steps": 1000}, CollectSpec(selector=Uniform(), target=CollectTarget(steps=100))),
        Phase(
            "train",
            {"env_steps": 5000},
            CollectSpec(mode="train", target=CollectTarget(steps=16)),
            LearnSpec(ratio=0.25, trigger="every_k_steps"),
        ),
        Phase(
            "eval",
            {"phase.episodes": 20},
            CollectSpec(mode="eval", selector=Sample(mode=True), sinks=[], target=CollectTarget(episodes=1)),
        ),
    ]
    report = b.runner.run(schedule)
    assert report.metrics["eval/return_mean"] >= 11.0, report.metrics
