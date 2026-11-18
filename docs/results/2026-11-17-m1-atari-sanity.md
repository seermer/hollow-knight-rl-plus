# M1 Atari sanity check (2026-11-17)

Exit criterion (00 §6): the M1 baseline preset learns clearly above random on a small set of games within a
fixed step budget. Not a reference-curve reproduction.

## Setup

- Command: `hkrl train +experiment=atari_sanity env.game=<Game>` with the config of commit `9401d3e`.
  Freeway and KungFuMaster ran at `9401d3e`; RoadRunner ran at `86d0251` with `buffer.sampler.beta=0.4`,
  which is the same code and the same resolved config.
- Preset: `algo/rainbow` with the data-efficient overrides of `experiment/atari_sanity` (van Hasselt et al.
  2019): n = 20, hidden 256, Adam lr 1e-4, target copy every 2,000 updates, replay 100k with step commits,
  prioritized anchors (α 0.5, constant β 0.4), NoisyNet exploration, rewards clipped to [-1, 1] in `prepare`.
- Schedule `atari100k`: 1,600 uniform-random warm-up steps, then one update per agent step up to 100k steps
  (400k frames), then 10 greedy evaluation episodes (NoisyNet mean weights). One seed per game.
- Env: ALE v5 via Gymnasium, sticky actions 0.25, 108k-frame cap, frame skip 4, 84×84 grayscale, 4 stacked frames.
- Random baseline: uniform actions, 10 episodes, same env settings.
- Hardware: RTX 5080, two or three runs in parallel; about 41 minutes per game.

## Results

| Game | Random (ours) | Eval return (mean of 10) | Train return by 10k steps |
|---|---|---|---|
| Freeway | 0 | 30.8 | 10k:18 20k:21 30k:20 40k:21 50k:23 60k:25 70k:27 80k:29 90k:31 100k:30 |
| RoadRunner | 10 | 7570 | 10k:222 20k:921 30k:1433 40k:2510 50k:3436 60k:5700 70k:6025 80k:5627 90k:6727 100k:7682 |
| KungFuMaster | 320 | 3600 | 10k:536 20k:673 30k:633 40k:633 50k:1073 60k:1427 70k:2444 80k:3433 90k:3925 100k:4243 |

All three games end far above random, with training returns rising steadily over the budget. The criterion is met.

For orientation only (different seeds and protocol details): published data-efficient Rainbow scores at 100k
steps are roughly 28 (Freeway), 9,600 (RoadRunner) and 14,000 (KungFuMaster). A multi-seed reference
reproduction is M3 work.

## Run-to-run variance and the β ablation

The first M1 run (commit `82cc63b`) reported Freeway 29, RoadRunner 9,200 and KungFuMaster 5,810. An independent
review then found that an episode still running at a phase change leaked into the next phase, so the first eval
episode of each game included training-phase rewards; that and the other review findings were fixed in
`86d0251`. Those first numbers are superseded by the table above.

A rerun after the fixes also annealed PER β from 0.4 to 1 and scored lower on RoadRunner and KungFuMaster. Ablations
on RoadRunner separated the causes:

| Run | Code | β | Seed | Eval return |
|---|---|---|---|---|
| First M1 run | `82cc63b` | 0.4 | 0 | 9,200 |
| Repeat of the first run | `82cc63b` | 0.4 | 0 | 4,820 |
| A | `86d0251` | 0.4 | 0 | 7,570 |
| Rerun | `86d0251` | 0.4 → 1 | 0 | 1,700 |
| B | `86d0251` | 0.4 → 1 | 1 | 4,330 |

- The same code and seed vary about 2× between runs (GPU nondeterminism, timing of parallel runs), so single-seed
  numbers here support only "clearly above random".
- The review fixes did not change learning (A is in line with the old code).
- Annealing β to 1 over only 100k steps learned worse in both seeds; the sanity config keeps β constant. Schedule
  support for β stays available.

## Observations

- Throughput: about 40 agent steps/s per run with one update per step, three runs in parallel (about 60 for a
  single run). GPU utilisation stays low, and removing per-update GPU syncs did not change throughput, so the
  learner is bound by other per-update CPU overhead. Profile and fix before M2's real-time loop.
- Profiled after M0 (single run, Freeway, 3000 train steps): 18.5 ms per agent step before, 16.5 ms after two fixes,
  batched actor weight loads (one transfer per device and dtype instead of `load_state_dict`) and a sum tree update
  without per-level sorting. Of the rest, about 11 ms is the update itself (sampling, targets, optimizer step: many
  small GPU ops); `torch.compile` or CUDA graphs are the next lever if M2 needs more. With the step-locked HK clock,
  learning no longer competes with real time (08 §4.4), so this is not blocking.
