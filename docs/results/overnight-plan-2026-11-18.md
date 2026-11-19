# Overnight plan (agreed 2026-11-18, user asleep; no decisions to ask for)

Branch: local `dev/capture-profile` only. No push, no merge to main.

1. **Finish the benchmark** (`scripts/profile_capture_matrix.py`).
   - Game window 1280×720. Observation sizes 160×90, 320×180, 640×360, 1280×720, grayscale.
   - Four options:
     - `wgc`: screen capture; Python gets the full frame and shrinks it.
     - `mod_sync`: the mod shrinks on the GPU and reads back at once.
     - `mod_async`: the same with an asynchronous readback.
     - `mod_full`: the mod reads back the full frame and Python shrinks it.
   - `mod_full` at 1280×720 is the same run as `mod_sync`: nothing is shrunk there.
   - Every option is timed from the Python side, around `env.step`, as training uses it.
   - Before rerunning:
     - Install the rebuilt mod: `uv run python -m hollow_knight_rl_plus.envs.hk.install`. The async gate now polls without a 2 ms wait.
     - Delete the old `mod_async` results (`outputs/profile/capture-*-obs-*-mod_async.*`).
     - Rerun the matrix, which runs only missing results: `mod_async` ×4 and `mod_full` ×3.
2. **Choose one of the four** from the measured results. It must do well at every observation size tested, on speed and latency, without a large CPU or GPU cost. If two are close, take the simpler and more robust one.
3. **Apply it** as the `env=hk` default. Keep `wgc` available as a switch. Then do a short live check: a few episodes covering resets, frame matching and whether the image looks right.
4. **Run an independent reviewer.** Opus at medium effort, over the entire codebase. Tell it only the project's goal (RL for Hollow Knight from pixels) and what matters most (flexibility and customizability). Give it none of my own views.
5. **Verify every finding against the code**: bugs, problems, possible performance improvements.
   - Fix every real bug or problem, even if the fix is large.
   - Apply small redesigns that are clearly worth it.
   - Record redesigns that are major or have a trade-off, without applying them.
   - Record checks that would take more than 1 hour, without running them.
   - Add tests where useful. Run the gate (ruff check, ruff format, lint-imports) and the full test suite.
6. **Write up**: a results note with the comparison tables and why the option was chosen; the review findings and what was done with each; the recorded items for the user.
