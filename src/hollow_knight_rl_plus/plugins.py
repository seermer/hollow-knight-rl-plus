"""Plugin bootstrap (spec 09 §3.1) and the framework's own registration (``builtin``).

The framework registers itself through the same entry point as any plugin, so a plugin can replace
any built-in by registering the same ``(group, name)`` later.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
import os
from collections.abc import Sequence

from .core.registry import PluginContext, Registry

log = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "hollow_knight_rl_plus.plugins"
ENV_VAR = "HKRL_PLUGINS"

_registry: Registry | None = None
_loaded: list[dict[str, str]] = []


def register(ctx: PluginContext) -> None:
    """Built-in components, by registry group (09 §3.3)."""
    from .agent import distributions, schedules, selectors
    from .components import after, algorithm, forward, losses, optimize, prepare, reward, targets, world_model
    from .data.datasets import DatasetSource, MixtureSource
    from .data.episodes import EpisodeFileSink
    from .data.replay import AnchorSampler, ReplayBuffer
    from .data.sinks import BufferSink
    from .data.sources import BufferSource, RolloutSource
    from .envs.atari import atari
    from .envs.base.codecs import BinnedParameterized, MacroDiscrete, Parameterized
    from .envs.base.obs import PixelObs
    from .envs.hk.env import HKEnv
    from .envs.sim.mock import mock, mock_hybrid
    from .nn.encoders import ConvEncoder
    from .nn.heads import BetaHead, CategoricalQHead, PolicyHead, ValueHead
    from .nn.recurrent import GRUCore
    from .nn.world_model import LatentDynamics, MLPHead, PixelDecoder
    from .runners.async_driver import AsyncDriver
    from .runners.driver import SyncDriver

    for obj in (atari, mock, mock_hybrid):
        ctx.component(obj, group="env")
    ctx.component(HKEnv, group="env", name="hk")
    for obj in (MacroDiscrete, Parameterized, BinnedParameterized):
        ctx.component(obj, group="action_codec")
    ctx.component(PixelObs, group="obs_pipeline")
    from .envs.hk.frames import ModFrames, WgcFrames

    for obj in (ModFrames, WgcFrames):
        ctx.component(obj, group="frames")
    for obj in (reward.SignalDelta, reward.EventBonus, reward.StepPenalty):
        ctx.component(obj, group="reward_term")
    for obj in (reward.OnEvent, reward.StepLimit):
        ctx.component(obj, group="termination_rule")
    for obj in (
        ConvEncoder,
        CategoricalQHead,
        PolicyHead,
        BetaHead,
        ValueHead,
        GRUCore,
        LatentDynamics,
        MLPHead,
        PixelDecoder,
    ):
        ctx.component(obj, group="module")
    ctx.component(prepare.StackFrames, group="step", provides=["obs/pixels"])
    ctx.component(prepare.ClipReward, group="step", provides=["reward"])
    ctx.component(prepare.RandomShift, group="step", provides=["obs/pixels"])
    ctx.component(
        prepare.NStepReturn, group="step", provides=["bootstrap/reward", "bootstrap/discount", "bootstrap/offset"]
    )
    ctx.component(prepare.LifeLossTerminal, group="step", provides=["terminated"])
    ctx.component(prepare.PreviousAction, group="step", provides=["obs/prev_action"])
    for obj in (
        world_model.ReconstructionLoss,
        world_model.PredictionLoss,
        world_model.ContinueLoss,
        world_model.LatentKL,
        world_model.PolicyGradient,
    ):
        ctx.component(obj, group="step")
    ctx.component(world_model.LambdaReturn, group="step", provides=["target/return", "target/advantage"])
    ctx.component(world_model.ImaginationSource, group="data_source")
    ctx.component(prepare.NormalizeAdvantage, group="step", provides=["target/advantage"])
    ctx.component(
        forward.Forward, group="step", provides=["pred/q", "pred/q_logits", "pred/latent", "pred/logits", "pred/value"]
    )
    ctx.component(forward.SequenceForward, group="step")
    ctx.component(targets.CategoricalTarget, group="step", provides=["target/probs"])
    for obj in (targets.Argmax, targets.MaskedArgmax):
        ctx.component(obj, group="next_action")
    ctx.component(targets.ComputeValues, group="step", provides=["aux/value_old"])
    ctx.component(targets.GAE, group="step", provides=["target/advantage", "target/return"])
    ctx.component(losses.CategoricalTDLoss, group="step", provides=["aux/td_error"])
    for obj in (
        losses.ClippedSurrogate,
        losses.ValueLoss,
        losses.EntropyBonus,
        losses.BehaviorCloning,
        losses.CQLPenalty,
    ):
        ctx.component(obj, group="step")
    for obj in (after.UpdatePriorities, after.TargetUpdate, after.ResetNoise, after.KLEarlyStop):
        ctx.component(obj, group="step")
    ctx.component(optimize.SingleOptimizer, group="optimize_rule")
    ctx.component(optimize.ClipNorm, group="grad_transform")
    ctx.component(optimize.ClipValue, group="grad_transform")
    ctx.component(optimize.adam, group="optimizer")
    ctx.component(algorithm.Replay, group="update_loop")
    ctx.component(algorithm.Epochs, group="update_loop")
    ctx.component(algorithm.PipelineAlgorithm, group="algorithm")
    ctx.component(SyncDriver, group="driver")
    ctx.component(AsyncDriver, group="driver")
    ctx.component(algorithm.Program, group="program")
    ctx.component(BufferSource, group="data_source")
    ctx.component(RolloutSource, group="data_source")
    ctx.component(DatasetSource, group="data_source")
    ctx.component(MixtureSource, group="data_source")
    ctx.component(BufferSink, group="step_sink")
    ctx.component(EpisodeFileSink, group="step_sink")
    ctx.component(AnchorSampler, group="sampler")
    ctx.component(ReplayBuffer, group="buffer")
    for obj in (
        selectors.Greedy,
        selectors.EpsilonGreedy,
        selectors.Uniform,
        selectors.Sample,
        selectors.MaskedGreedy,
        selectors.MaskedEpsilonGreedy,
        selectors.MaskedUniform,
        selectors.MaskedSample,
    ):
        ctx.component(obj, group="action_selector")
    for obj in (
        distributions.CategoricalPolicy,
        distributions.MaskedCategoricalPolicy,
        distributions.BetaPolicy,
        distributions.CompositePolicy,
    ):
        ctx.component(obj, group="action_distribution")
    for obj in (schedules.Constant, schedules.Linear, schedules.Exponential, schedules.Cosine, schedules.Piecewise):
        ctx.component(obj, group="scalar_schedule")
    from .runners.checkpoint import Checkpoint
    from .runtime.logging import MetricsLogger
    from .runtime.tensorboard import TensorBoardLogger

    for obj in (MetricsLogger, TensorBoardLogger, Checkpoint):
        ctx.component(obj, group="hook")
    ctx.config_dir("pkg://hollow_knight_rl_plus.conf")


def registry() -> Registry:
    """The process-wide registry; loads entry-point plugins and ``HKRL_PLUGINS`` on first use."""
    global _registry
    if _registry is None:
        _registry = Registry()
        _load_entry_points(_registry)
        env = [m for m in os.environ.get(ENV_VAR, "").split(",") if m.strip()]
        _load_modules(_registry, env)
    return _registry


def load(modules: Sequence[str]) -> Registry:
    """Load local plugin modules (``hkrl --plugins a,b``; library use before ``compose``)."""
    reg = registry()
    _load_modules(reg, modules)
    return reg


def loaded() -> list[dict[str, str]]:
    """What was loaded, with versions; recorded as ``run.plugins`` (output only)."""
    return list(_loaded)


def _load_entry_points(reg: Registry) -> None:
    eps = sorted(importlib.metadata.entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name != "builtin")
    if not any(e.name == "builtin" for e in eps):  # running from a tree without installed metadata
        register(PluginContext(reg, "builtin"))
        _loaded.append({"name": "builtin", "source": "module", "version": _version()})
    for ep in eps:
        ep.load()(PluginContext(reg, ep.name))
        dist = ep.dist.version if ep.dist is not None else ""
        _loaded.append({"name": ep.name, "source": "entry_point", "version": dist})


def _load_modules(reg: Registry, modules: Sequence[str]) -> None:
    for name in modules:
        name = name.strip()
        if not name or any(p["name"] == name for p in _loaded):
            continue
        module = importlib.import_module(name)
        fn = getattr(module, "register", None)
        if fn is None:
            raise AttributeError(f"plugin module {name!r} has no register(ctx) function")
        fn(PluginContext(reg, name))
        _loaded.append({"name": name, "source": "module", "version": str(getattr(module, "__version__", ""))})
        log.info("loaded plugin %s", name)


def _version() -> str:
    from . import __version__

    return __version__
