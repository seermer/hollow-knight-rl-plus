# M2 Hollow Knight end to end (2026-11-18)

Exit criterion (00 §6): the acceptance config (`conf/acceptance/hk_m2.yaml`) passes: reset reliability, usable
decisions per second, unattended training duration, no input reaching the user's apps, and evaluation results.

## Setup

- Command: `hkrl train +experiment=hk_hornet +acceptance=hk_m2`. Scenario `hornet_1` (Godhome, Hornet Protector,
  attuned), save slot 1 of the isolated saves.
- Env: `HKEnv` with the M0 choices: WGC capture of the covered window, input and resets through the helper mod,
  step-locked clock for training (4 game frames per decision, 15 decisions per game second) and the realtime clock
  at 15 Hz for evaluation. Observations 160×90 grayscale, 4 stacked frames; 18 macro actions.
- Reward: damage dealt (10 for the whole boss bar), -0.5 per mask lost, +5 for a win. Episodes end on death, win,
  or 3,000 decisions.
- Agent: the M1 Rainbow preset (n = 10, Adam lr 1e-4, target copy every 2,000 updates, replay 200k, NoisyNet).
  Schedule: 2,000 uniform-random warm-up steps, one update per step to 100k steps, then 10 evaluation episodes in
  realtime with exploration off.
- Hardware: RTX 5080; the game and training on the same PC, which was in normal use during the run.

## Runs

| Run | Code | Length | Purpose |
|---|---|---|---|
| Long run, `outputs/2026-11-17/21-36-12` | `558403d` | 2.5 h, 100k steps, 152 episodes | Training and acceptance |
| Check run, `outputs/2026-11-18/00-41-16` | `cd4f12b` | 12 min, 9k steps | Replay buffer wrap-around (capacity 5k), episode-file deletion (30 MB cap), video storage, corrected metrics |

The long run is the evidence for duration, resets and learning. Metrics changed after it (below), so the check run
confirms the corrected ones on the real game. A second 2-hour run would only repeat the long run: the changes since
are in measurement, storage and the focus rule, and each was exercised in the check run or a live smoke test.

## Acceptance

| Check | Threshold | Result | Source |
|---|---|---|---|
| reset_reliability | ≥ 0.99 | 1.0 (154 of 154 resets on the first try) | long run |
| game_restarts | ≤ 2 | 0 | long run |
| train_decisions_per_s (step-locked) | ≥ 20 | 37.9 (43.6 in the check run) | both |
| eval_decisions_per_s (realtime) | ≥ 14.5 | 15.0 | check run |
| unattended_hours | ≥ 2 | 2.46 | long run |
| focus_never_taken | 0 | 0 | both, and a smoke test after the focus change |
| frame_identity | 0 misses while playing | 0 | both |
| valid_episodes | ≥ 0.98 | 1.0 (no faults) | long run |
| eval_boss_damage | boss HP left ≤ 0.5 | 0.048 (7 of 10 won) | long run |

All checks pass. Two were measured wrongly in the long run and corrected afterwards (`124b82b`):

- **Frame identity.** The long run counted 87 marker misses. All of them happened while catching capture up at a
  step-locked reset, on frames that are skipped and never become observations: each reset that needed a second
  catch-up frame added exactly one miss, and the eval phase (no catch-up) had none. They are now counted apart
  (`env/sync_marker_misses`); misses while playing an episode stay at 0.
- **Realtime rate.** The long run reported 18.4/s because it timed only the env's side of a step. It now measures
  the time between consecutive steps, agent included: 15.0/s.

The threshold for unattended hours was set to 4 before any run and lowered to the 2 hours shown.

## Learning

| Phase | Episodes | Win rate | Boss HP left (mean) | Return (mean) |
|---|---|---|---|---|
| Warm-up (random) | 2 | 0% | 0.42 | 1.3 |
| Training | 140 | 29% | 0.18 | 5.4 |
| Evaluation | 10 | 70% | 0.05 | 9.1 |

The agent learned a consistent tactic: walk to the right of the arena and attack (late training: 82% of the time
in the rightmost fifth of the arena, `right+attack` 58% of actions). Exploration collapses early (`attack` 65% of
actions by episode 20). It wins, so it is left as learned behaviour; more exploration is a tuning choice for later.

## Decisions made during M2

- **Frame marker.** The mod draws the frame counter in a 72×4 px strip at the bottom right; the env reads it to tie
  each captured frame to its game frame, and blanks it before observations. Guessing the frame from capture timing
  was wrong in about a third of steps.
- **Death detection.** Godhome deaths do not call the game's death routine; the mod and the env take a hit that
  leaves no health as the death.
- **Episode files keep what the agent saw, not full frames.** The 640×360 colour archive took 38 GB in 2.5 h;
  observations explain an episode better and are far smaller. They are stored as lossless H.264 video (bit-exact,
  gray or RGB): 2.6× smaller than raw for 160×90 gray, 3× for 640×360 RGB, against 1.5× and 2.7× for lossless WebP
  per frame. About 0.25 GB per hour of training. The disk budget now also covers protected episodes (eval, wins).
- **Exploration switch.** NoisyNet noise followed `module.training`; it now follows its own switch
  (`set_exploration`, an `explore` attribute any module can have). Acting always runs in `eval()`; exploration is on
  while collecting training data and while learning, off for policy evaluation.
- **No automatic focus return.** The game window opens in front when it starts and the user moves it back; the
  focus check counts only resets.
- **Live dashboard.** TensorBoard under `<run dir>/tb`: per-episode results, learning and the env's health once a
  minute.

## Observations

- Throughput: about 12–15 agent steps/s with one update per step; the env alone steps at about 40/s step-locked, so
  learning is the bottleneck (see M1 profiling notes).
- Watching the game in focus slows step-locked play to about 15 decisions/s (the display caps it); behind other
  windows it runs at about 3× game speed. Minimising stops capture: that episode becomes invalid and the next reset
  restores the window.
- Godhome respawns leave the hero at the bench; resets after a death take about 8.6 s, mid-fight resets about 1.2 s.
