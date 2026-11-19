"""The Rainbow learner end to end: plan validation, then real updates on replay."""

import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus.components.after import ResetNoise, TargetUpdate
from hollow_knight_rl_plus.components.algorithm import PipelineAlgorithm, Program, Replay
from hollow_knight_rl_plus.components.losses import CategoricalTDLoss
from hollow_knight_rl_plus.components.optimize import ClipNorm, SingleOptimizer, adam
from hollow_knight_rl_plus.components.prepare import StackFrames
from hollow_knight_rl_plus.core.counters import Counters
from hollow_knight_rl_plus.core.learning import UpdateBudget, WindowLayout
from hollow_knight_rl_plus.core.pipeline import PipelineError, StepEntry, plan_program
from hollow_knight_rl_plus.data.replay import AnchorSampler, ReplayBuffer
from hollow_knight_rl_plus.data.sources import BufferSource
from tests.helpers import RECORD, A, H, make_model, rainbow_stages, synthetic_episode


def build(model=None, stages=None, seed=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    buf = ReplayBuffer(RECORD, capacity=4000, sampler=AnchorSampler(prioritized=True, alpha=0.5, beta=0.4), seed=seed)
    for eid in range(150):
        buf.extend(synthetic_episode(eid, 12, gen))
    program = Program(
        source=BufferSource(buf),
        stages=stages or rainbow_stages(),
        optimize=SingleOptimizer(adam(lr=1e-3), grad_transforms={"clip": ClipNorm(10.0)}),
        loop=Replay(batch_size=32),
    )
    algo = PipelineAlgorithm({"main": program})
    counters = Counters()
    algo.build(model or make_model(), counters)
    return algo, counters, buf


def test_plan_orders_stages_sizes_window_and_propagates_privilege():
    algo, _, _ = build()
    plan = algo.runners["main"].plan
    assert [(st, s.name) for st, s in plan.steps()] == [
        ("prepare", "frames"),
        ("prepare", "nstep"),
        ("forward", "online"),
        ("targets", "q"),
        ("losses", "td"),
        ("after", "noise"),
        ("after", "priority"),
        ("after", "target"),
    ]
    # StackFrames(4) gives (3, 0); the target reads stacked obs up to n = 3 ahead: (3, 3) -> T = 7
    assert (plan.layout.past, plan.layout.trained, plan.layout.future) == (3, 1, 3)
    spec = plan.final_spec
    assert spec["bootstrap/reward"].meta.privileged  # derived from the privileged reward
    assert spec["target/probs"].meta.privileged and spec["loss/td"].meta.privileged
    assert not spec["pred/q"].meta.privileged  # online network reads pixels only
    assert spec["obs/pixels"].shape == (4, H, H)


def test_validator_names_missing_providers():
    stages = rainbow_stages()
    stages["prepare"] = {"frames": StackFrames(k=4)}  # NStepReturn removed
    with pytest.raises(PipelineError, match=r"main\.targets\.q \(CategoricalTarget\) requires bootstrap/reward"):
        build(stages=stages)


def test_validator_checks_action_capability():
    with pytest.raises(PipelineError, match=r"losses\.td.*expected \[3 actions"):
        build(model=make_model(actions=4))


def test_validator_rejects_ambiguous_modifiers_and_accepts_explicit_order():
    stages = rainbow_stages()
    stages["prepare"] = {**stages["prepare"], "frames2": StackFrames(k=1)}
    with pytest.raises(PipelineError, match="ambiguous order of modifiers of obs/pixels"):
        build(stages=stages)
    stages["prepare"]["frames2"] = StepEntry(StackFrames(k=1), after=("frames",))
    algo, _, _ = build(stages=stages)
    names = [s.name for s in algo.runners["main"].plan.stages["prepare"]]
    assert names.index("frames") < names.index("frames2")


def test_validator_requires_a_loss_before_optimize():
    stages = rainbow_stages()
    stages["losses"] = {}
    stages["after"] = {}
    with pytest.raises(PipelineError, match="no loss/\\* key"):
        build(stages=stages)


def test_order_cycle_is_reported():
    stages = rainbow_stages()
    stages["after"] = {
        "a": StepEntry(ResetNoise(), after=("b",)),
        "b": StepEntry(TargetUpdate(), after=("a",)),
    }
    with pytest.raises(PipelineError, match="ordering cycle"):
        build(stages=stages)


def test_plan_without_model_io_is_pure():
    """Planning twice gives the same result (describe has no side effects on the model's specs)."""
    algo, _, _ = build()
    program = algo.programs["main"]
    again = plan_program(program.source.spec, program.stages, algo.model, program="main")
    assert again.layout == algo.runners["main"].plan.layout
    assert again.final_spec == algo.runners["main"].plan.final_spec


def greedy_accuracy(algo, gen) -> float:
    """Greedy action of the online network on fresh stacked frames vs the paying action."""
    good = torch.randint(0, A, (512,), generator=gen)
    frames = (good * 100 + 20).to(torch.uint8).reshape(-1, 1, 1, 1).expand(-1, 4, H, H).clone()
    algo.model.eval()
    with torch.no_grad():
        td = algo.model.run(TensorDict({("obs", "pixels"): frames}, batch_size=[512]), ["encoder", "q_head"])
    algo.model.train()
    return float((td["pred", "q"].argmax(-1) == good).float().mean())


def test_rainbow_learns_the_paying_action():
    algo, counters, buf = build()
    gen = torch.Generator().manual_seed(123)
    before = greedy_accuracy(algo, gen)
    priorities_before = buf.sampler.priority.clone()
    report = algo.update(UpdateBudget(updates=300))
    assert report.updates == {"main": 300} and counters.updates["main"] == 300
    assert {"main/loss/td", "main/metric/clip/grad_norm", "main/metric/loss_total"} <= report.metrics.keys()
    assert not torch.equal(priorities_before, buf.sampler.priority)  # PER feedback reached the buffer
    after = greedy_accuracy(algo, gen)
    assert after > 0.95, (before, after)


def test_kl_priority_excludes_target_entropy_but_keeps_training_loss():
    algo, _, _ = build()
    runner = algo.runners["main"]
    # The first target matches the prediction, the second is a terminal point mass, and the third is masked.
    batch = TensorDict(
        {
            ("pred", "q_logits"): torch.zeros(3, 1, 1, 2),
            ("target", "probs"): torch.tensor([[[0.5, 0.5]], [[1.0, 0.0]], [[0.0, 1.0]]]),
            ("action", "index"): torch.zeros(3, 1, dtype=torch.long),
            ("mask", "observed"): torch.tensor([[True], [True], [False]]),
        },
        batch_size=[3, 1],
    )
    ce = CategoricalTDLoss(use_is_weights=False)
    kl = CategoricalTDLoss(use_is_weights=False, priority="kl")
    ce_ctx = runner.context(WindowLayout(past=0, trained=1, future=0))
    kl_ctx = runner.context(ce_ctx.layout)
    ce_priority = ce(batch, ce_ctx)["aux", "td_error"].flatten()
    kl_priority = kl(batch, kl_ctx)["aux", "td_error"].flatten()
    log_two = torch.tensor(2.0).log().item()
    torch.testing.assert_close(ce_priority, torch.tensor([log_two, log_two, 0.0]))
    torch.testing.assert_close(kl_priority, torch.tensor([0.0, log_two, 0.0]))
    torch.testing.assert_close(ce_ctx.scalars, kl_ctx.scalars)


def test_state_dict_round_trip():
    algo, _, _ = build()
    algo.update(UpdateBudget(updates=3))
    sd = algo.state_dict()
    other, _, _ = build(seed=1)
    other.load_state_dict(sd)
    for (k, a), (_, b) in zip(algo.model.state_dict().items(), other.model.state_dict().items(), strict=True):
        assert torch.equal(a, b), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_builds_and_updates_on_cuda():
    """Lazy layers must materialise on the model's device during the dry run."""
    algo, counters, _ = build()
    gpu = PipelineAlgorithm(algo.programs, device="cuda")
    gpu.build(make_model(), counters)
    report = gpu.update(UpdateBudget(updates=2))
    assert report.updates == {"main": 2}
    assert all(p.is_cuda for p in gpu.model.parameters())
    assert all(p.is_cuda for p in gpu.targets.copies.parameters())


def _two_programs(frames_a, frames_b):
    """Two Rainbow programs on one buffer; each prepares obs/pixels with its own StackFrames."""
    buf = ReplayBuffer(RECORD, capacity=400, seed=0)
    buf.extend(synthetic_episode(0, 12, torch.Generator().manual_seed(0)))
    programs = {}
    for name, frames in (("a", frames_a), ("b", frames_b)):
        stages = rainbow_stages()
        stages["prepare"]["frames"] = frames
        programs[name] = Program(
            source=BufferSource(buf), stages=stages, optimize=SingleOptimizer(adam(lr=1e-3)), loop=Replay(8)
        )
    algo = PipelineAlgorithm(programs)
    algo.build(make_model(), Counters())
    return algo


def _frames(fill="repeat", config=True):
    step = StackFrames(k=4, fill=fill)
    step.acting = True
    if config:  # what the builder records for a step written in config
        step._build_config = {"_target_": "StackFrames", "k": 4, "fill": fill, "acting": True}
    return step


def test_acting_steps_come_from_every_program():
    """04 §4.1: the actor runs the acting steps of all programs; one written in both runs once."""
    algo = _two_programs(_frames(), _frames())
    assert list(algo.acting_steps()) == ["frames"]
    with pytest.raises(PipelineError, match="both write obs/pixels"):
        _two_programs(_frames(), _frames("zeros")).acting_steps()  # the actor can build one obs/pixels
    with pytest.raises(PipelineError, match="both write obs/pixels"):
        _two_programs(_frames(config=False), _frames(config=False)).acting_steps()  # not known to be one step
