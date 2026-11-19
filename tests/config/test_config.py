"""Registry, trick patches, the config builder, and the preset × trick matrix (M1 exit criterion)."""

from pathlib import Path

import pytest

from hollow_knight_rl_plus import plugins
from hollow_knight_rl_plus.cli import compose
from hollow_knight_rl_plus.core.patches import (
    PatchContext,
    PatchError,
    apply_tricks,
    check_applied,
    expand_program_copies,
    matches,
)
from hollow_knight_rl_plus.core.pipeline import PipelineError
from hollow_knight_rl_plus.core.registry import Entry, Registry, RegistryError
from hollow_knight_rl_plus.core.specs import Composite, Unbounded
from hollow_knight_rl_plus.runners.build import BuildError, build_run

CONF = Path(plugins.__file__).parent / "conf"
TRICKS = sorted(p.stem for p in (CONF / "trick").glob("*.yaml"))
SMALL = ["env.size=36", "schedule=tiny", "buffer.capacity=2000", "run.device=cpu"]  # 36 px: smallest Nature-CNN input


# --- registry -----------------------------------------------------------------


def test_registry_scoping_and_errors():
    reg = Registry()
    reg.add(Entry("step", "Categorical", dict))
    reg.add(Entry("action_distribution", "Categorical", list))
    assert reg.resolve("Categorical", "step") is dict and reg.resolve("action_distribution/Categorical") is list
    with pytest.raises(RegistryError, match="ambiguous"):
        reg.resolve("Categorical")
    with pytest.raises(RegistryError, match="unknown step"):
        reg.resolve("Nope", "step")
    assert reg.resolve("collections.OrderedDict").__name__ == "OrderedDict"


def test_plugin_module_overrides_a_builtin():
    reg = plugins.load(["tests.config.plugin_fixture"])
    assert reg.resolve("ResetNoise", "step").__name__ == "LoudResetNoise"
    assert any(p["name"] == "tests.config.plugin_fixture" for p in plugins.loaded())
    from hollow_knight_rl_plus.components.after import ResetNoise

    reg.add(Entry("step", "ResetNoise", ResetNoise))  # restore for other tests
    assert reg.resolve("ResetNoise", "step") is ResetNoise


# --- patches ------------------------------------------------------------------


def base_cfg():
    return {
        "env": {"_target_": "mock"},
        "algo": {
            "programs": {
                "main": {"supports": ["obs_augmentation"], "source": {}, "stages": {"prepare": {"a": 1}}},
                "aux": {"supports": [], "source": {}, "stages": {"prepare": {}}},
            }
        },
    }


def test_glob_matching():
    cfg = base_cfg()
    assert matches(cfg, "algo.programs.*.stages.prepare") == [
        ["algo", "programs", "main", "stages", "prepare"],
        ["algo", "programs", "aux", "stages", "prepare"],
    ]
    assert ["algo", "programs", "main", "stages", "prepare", "a"] in matches(cfg, "algo.**.a")
    assert matches(cfg, "new.path") == [["new", "path"]]  # literal paths may be created


def test_conditions_are_per_match_and_key_conditions_wait_for_pass_two():
    trick = {
        "t": {
            "patches": [
                {
                    "at": "algo.programs.*.stages.prepare",
                    "merge": {"aug": 2},
                    "when": {"program_supports": "obs_augmentation", "source_has_key": "obs/pixels"},
                }
            ]
        }
    }
    cfg = base_cfg()
    spec = Composite(obs={"pixels": Unbounded((1, 4, 4))})
    ctx = PatchContext(tricks=["t"], source_specs={"main": spec, "aux": spec})
    assert apply_tricks(cfg, trick, ctx, pass_no=1) == []  # not a schema path: waits for pass 2
    applied = apply_tricks(cfg, trick, ctx, pass_no=2)
    assert [a.path for a in applied] == ["algo.programs.main.stages.prepare"]
    assert cfg["algo"]["programs"]["main"]["stages"]["prepare"] == {"a": 1, "aug": 2}
    assert "aug" not in cfg["algo"]["programs"]["aux"]["stages"]["prepare"]

    schema_trick = {"s": {"patches": [{"at": "env.size", "set": 4, "when": {"env_has_key": "obs/pixels"}}]}}
    with pytest.raises(PatchError, match="not available for schema-defining paths"):
        apply_tricks(base_cfg(), schema_trick, PatchContext(tricks=["s"]), pass_no=1)


def test_requires_conflicts_and_missing_header():
    ctx = PatchContext(tricks=["a", "b"])
    with pytest.raises(PatchError, match="conflict"):
        apply_tricks(base_cfg(), {"a": {"patches": [], "conflicts": ["b"]}, "b": {"patches": []}}, ctx, 1)
    with pytest.raises(PatchError, match="requires trick 'c'"):
        apply_tricks(base_cfg(), {"a": {"patches": [], "requires": ["c"]}}, ctx, 1)
    with pytest.raises(PatchError, match="# @package trick.patches"):
        apply_tricks(base_cfg(), {"patches": [{"at": "x", "set": 1}]}, PatchContext(tricks=["patches"]), 1)


def test_selectors_are_schema_paths_and_run_is_not_patchable():
    cfg = {**base_cfg(), "actor": {"selector": {"_target_": "Greedy"}}}
    trick = {"t": {"patches": [{"at": "actor.selector", "set": {"_target_": "Uniform"}}]}}
    assert [a.path for a in apply_tricks(cfg, trick, PatchContext(tricks=["t"]), 1)] == ["actor.selector"]
    with pytest.raises(PatchError, match="run"):
        apply_tricks({"run": {}}, {"r": {"patches": [{"at": "run.seed", "set": 1}]}}, PatchContext(tricks=["r"]), 1)


def test_delete_and_set():
    cfg = base_cfg()
    tricks = {
        "t": {
            "patches": [
                {"at": "algo.programs.main.stages.prepare.a", "delete": True},
                {"at": "algo.programs.aux.loop", "set": {"x": 1}},
            ]
        }
    }
    apply_tricks(cfg, tricks, PatchContext(tricks=["t"]), 2)
    assert cfg["algo"]["programs"]["main"]["stages"]["prepare"] == {}
    assert cfg["algo"]["programs"]["aux"]["loop"] == {"x": 1}


# --- builder ------------------------------------------------------------------


def build(*overrides):
    return build_run(compose([*SMALL, *overrides]), plugins.registry(), device="cpu")


def test_default_preset_builds_and_derives_env_info():
    b = build()
    assert b.config["env_info"]["num_actions"] == 3
    assert b.config["model"]["modules"]["q_head"]["num_actions"] == 3
    plan = b.algorithm.runners["main"].plan
    assert (plan.layout.past, plan.layout.future) == (3, 3)
    assert b.runner.collector.actor.plan.history == 4


@pytest.mark.parametrize(
    "override,message",
    [
        ("algo.programs.main.stages.prepare.nstep=null", r"requires bootstrap/reward.*registry: step/NStepReturn"),
        (
            "+algo.programs.main.loop.batchsize=4",
            r"algo\.programs\.main\.loop: Replay has no field\(s\) \['batchsize'\]",
        ),
        ("algo.programs.main.stages.losses.td._target_=TDLoss", "unknown step 'TDLoss'"),
        ("model.acting=[encoder]", "selector needs"),
        ("env.num_actions=4", None),  # consistent: num_actions flows from the env into the head
    ],
)
def test_miswired_presets_are_caught(override, message):
    if message is None:
        assert build(override).config["model"]["modules"]["q_head"]["num_actions"] == 4
        return
    with pytest.raises((BuildError, PipelineError), match=message):
        build(override)


def test_head_action_count_mismatch_is_caught():
    with pytest.raises(PipelineError, match=r"expected \[3 actions"):
        build("model.modules.q_head.num_actions=5")


def test_a_trick_that_changes_nothing_is_an_error():
    """09 §5: the program does not declare obs_augmentation, so DrQ has nowhere to go."""
    with pytest.raises(PatchError, match="'drq' changed nothing"):
        build("+trick=[drq]", "algo.programs.main.supports=[]")


def test_a_patch_that_matches_nothing_is_a_warning(caplog):
    cfg = {"algo": {"programs": {"main": {"stages": {"after": {}}}}}}
    trick = {
        "t": {
            "patches": [
                {"at": "algo.programs.*.stages.after", "merge": {"x": {}}},
                {"at": "algo.programs.*.stages.targets", "merge": {"y": {}}},  # no program has targets
            ]
        }
    }
    applied = apply_tricks(cfg, trick, PatchContext(tricks=["t"]), pass_no=1)
    applied += apply_tricks(cfg, trick, PatchContext(tricks=["t"]), pass_no=2)
    assert check_applied(trick, applied) == ["trick 't' patch 1 (at 'algo.programs.*.stages.targets') matched nothing"]


def test_tricks_see_programs_written_as_copies():
    """A program copied with ${algo.programs.main.stages} is written out before tricks run."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(compose([*SMALL, "+experiment=offline_to_online", "dataset.roots=[x]"]), resolve=False)
    assert cfg["algo"]["programs"]["pretrain"]["stages"] == "${algo.programs.main.stages}"
    expand_program_copies(cfg)
    trick = {"t": {"patches": [{"at": "algo.programs.*.stages.prepare", "merge": {"x": {}}}]}}
    applied = apply_tricks(cfg, trick, PatchContext(tricks=["t"]), pass_no=2)
    assert {a.path for a in applied} == {"algo.programs.main.stages.prepare", "algo.programs.pretrain.stages.prepare"}


#: Each preset with a schedule it can run (on-policy presets have no random warm-up) and the tricks it supports.
PRESETS = {"rainbow": ("tiny", set(TRICKS)), "ppo": ("tiny_onpolicy", set())}


@pytest.mark.parametrize("algo", sorted(PRESETS))
@pytest.mark.parametrize("tricks", [[], *[[t] for t in TRICKS], TRICKS], ids=lambda t: "+".join(t) or "base")
def test_preset_trick_matrix_runs_on_mock(algo, tricks):
    """M1 exit criterion: the preset × trick matrix builds and runs a few updates on MockEnv. A trick that does
    not apply to a preset (e.g. augmentation on PPO) is refused: it would change nothing (09 §5)."""
    schedule, supported = PRESETS[algo]
    overrides = [f"algo={algo}", f"schedule={schedule}"] + ([f"+trick=[{','.join(tricks)}]"] if tricks else [])
    if not set(tricks) <= supported:
        with pytest.raises(PatchError, match="changed nothing"):
            build(*overrides)
        return
    b = build(*overrides)
    assert {p.trick for p in b.patches} == set(tricks)
    report = b.runner.run(b.schedule)
    assert b.runner.counters.updates["main"] >= 2
    assert "eval/return_mean" in report.metrics


def test_phase_selectors_are_patchable_through_list_paths():
    cfg = {"schedule": {"phases": [{"name": "warmup", "collect": {"selector": {"_target_": "Uniform"}}}]}}
    trick = {"t": {"patches": [{"at": "schedule.phases.*.collect.selector", "set": {"_target_": "Greedy"}}]}}
    applied = apply_tricks(cfg, trick, PatchContext(tricks=["t"]), pass_no=1)
    assert [a.path for a in applied] == ["schedule.phases.0.collect.selector"]
    assert cfg["schedule"]["phases"][0]["collect"]["selector"] == {"_target_": "Greedy"}


def test_pass_two_patches_may_not_change_schema_paths():
    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(compose(SMALL), resolve=False)
    cfg["trick"] = {
        "sneaky": {
            "patches": [
                {"at": "algo.programs.main", "merge": {"source": {"_target_": "BufferSource", "_convert_": "all"}}},
            ]
        }
    }
    with pytest.raises(BuildError, match="schema-defining paths"):
        build_run(cfg, plugins.registry(), device="cpu")


def test_constructed_source_must_match_its_description():
    with pytest.raises(BuildError, match="differs from describe"):
        build("algo.programs.main.source._target_=tests.config.plugin_fixture.BadSource")
