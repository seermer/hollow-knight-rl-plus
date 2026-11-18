# Pixel-based RL methods for Hollow Knight boss fights

Date: 2026-11-17 · Time-boxed investigation (~15 min) · No code written

> **Superseded assumptions.** This investigation predates the spec (`docs/spec/`). Two of its premises no longer hold: the policy still sees pixels only, but a helper mod is allowed for signals, input, reset and time control, so the default reward reads boss and player HP from the mod (spec 02 §5, 08); and input goes through background-safe backends (helper mod or virtual gamepad), not the keyboard (spec 02 §3). The "pixels only, no mods" reward risk and the keyboard-only arguments below are therefore historical. The method survey itself still stands.

Hardware checked: RTX 5080, 16 GB VRAM (3.8 GB already in use at idle when measured).

Confidence labels used below:
- **[verified]** = checked against a source during this investigation (see Sources).
- **[recall]** = from my memory of the paper/repo; check the code before relying on the exact number.
- **[estimate]** = my own back-of-envelope figure, not measured.

---

## 1. Bottom line

1. **Take the network and loss from BTR ("Beyond the Rainbow", ICML 2025), and the training regime from BBF.** Only one game instance can run on this machine. BTR's network and loss do not care how many envs feed the buffer, but its training loop, hyperparameters and headline results all assume 64 parallel envs and must not be copied. BBF was designed for exactly one environment with scarce data. See §3a for the per-method audit.
2. **Add the BBF tricks** (higher replay ratio, periodic resets, self-predictive loss) one at a time. Data, not compute, is the limit: one real-time game gives roughly 30k steps per hour.
3. **Keep DreamerV3 (via the R2-Dreamer PyTorch repo) as the second track**, to try if the value-based agent plateaus. It is the most sample-efficient option that still acts in one forward pass.
4. **PPO is a sanity baseline only.** With one real-time environment it throws away data it cannot afford to lose. Every recent on-policy win (PQN, GPU-simulator PPO) comes from thousands of parallel envs, which this project does not have.
5. **Use a factored discrete action space, not a discrete/continuous hybrid.** Hollow Knight input is keyboard keys; nothing is analog. Hybrid actions would cut you off from the best-supported algorithms for no gain.
6. **VRAM is not the constraint. GPU contention is.** Every candidate below fits in well under 8 GB. The real risk is the learner starving the game's renderer and changing the game's frame timing.

---

## 2. What the problem actually demands

These properties decide the method more than any benchmark table does.

| Property | Consequence |
|---|---|
| One game instance, real time, cannot be sped up or paused without mods | Data rate is fixed: ~10–15 decisions/s → ~40k steps/h in-fight, ~25–30k steps/h after deaths and reloads **[estimate]**. 100k steps ≈ 3–4 h, 1M steps ≈ 1.5 days. |
| Data is expensive, GPU is idle between steps | Reuse every sample many times: replay buffer, replay ratio ≥ 1. This rules out pure on-policy methods as the main track. |
| The game keeps running while the network trains | Acting and learning must be decoupled (separate process or thread), or learning must happen in dead time between fights. |
| Action must be chosen within one tick (~70–100 ms) | No tree search or planning at decision time. Rules out EfficientZero-style MCTS and TD-MPC2-style planning. |
| Keyboard-only input, hold duration matters (jump height, focus, nail arts) | Multi-key discrete actions, re-decided every tick, so a "hold" is the same key chosen on consecutive ticks. |
| Pixels only, no mods | Player HP is on the HUD, but **boss HP is not shown in the vanilla game**. Reward for damage dealt has to come from pixel cues. This is the largest open risk, see §7. |
| Fights last 30–120 s with a clear win/lose end | Episodic, short horizon. γ ≈ 0.99–0.997 at 12 Hz covers 8–28 s, which is enough. |

Prior evidence on this exact kind of task:
- A Stanford CS224R project on Hollow Knight from pixels found DQN-family agents clearly beat Discrete SAC, which failed to progress **[verified]**.
- DSLE (Dark Souls boss benchmark, Aug 2026) reports that plain PPO and plain DQN from visual input showed **no measurable learning** on any boss in tens of wall-clock hours each **[verified]**. That is a 3D game with sparse terminal reward, so it is harder than this one, but the lesson holds: untuned baselines with sparse reward do not work, and reward shaping plus sample efficiency are needed.

---

## 3. Action space recommendation

Factored discrete, one sub-action per group, decided every tick:

| Group | Options |
|---|---|
| Horizontal | left / none / right |
| Vertical aim | up / none / down |
| Jump | held / released |
| Attack | press / none |
| Dash | press / none |
| Spell / focus | none / cast (tap) / focus (hold) |

Two ways to feed this to the algorithms:

- **Enumerated combos (recommended first).** Hand-pick the 20–40 useful combinations (e.g. "left + attack", "jump + down + attack" for pogo). One flat discrete output. Works unchanged with every Rainbow/BTR/BBF component, including distributional heads.
- **Branching heads.** One output head per group (Branching Dueling Q for value-based; multi-discrete heads come for free in PPO and DreamerV3). Use only if the enumerated list grows unmanageable.

Why not hybrid discrete/continuous: the game has no analog input, the strongest pixel methods are discrete-only, and the one mixed-action-capable off-policy family for discrete parts (SAC-Discrete) already has negative evidence on this game.

---

## 3a. Single-environment audit

Hard constraint: exactly one Hollow Knight instance, in real time. Each method below is judged on whether it was designed for one env, or only reported with many.

| Method | Envs in the published setup | Depends on parallelism? | Status with one env |
|---|---|---|---|
| Rainbow (original) | 1 | No | Native fit. 1 gradient step per 4 env steps **[recall]**. |
| BBF / SR-SPR / SPR | 1 | No | Native fit. Built for one env and 100k steps. |
| RLPD / HIL-SERL | 1 (a physical robot) | No | Native fit. |
| DreamerV3 / R2-Dreamer | 1 in the Atari 100k and robot setups; several in the 200M-frame setups **[recall]** | No | Fits. Use the low-data configuration, not the multi-env one. |
| BTR | 64 **[verified]** | **Partly.** Network and loss: no. Training loop, replay ratio, batch size, target-update period, wall-clock and score claims: yes. | Use components only. See §4.1. |
| MR.Q | 1 **[recall]** | No | Fits, but not preferred for other reasons. |
| PPO / PPG | 8 to thousands | **Yes.** Parallel envs are what decorrelates each batch. | One env gives correlated batches on top of poor sample reuse. Sanity baseline only. |
| PQN | Hundreds or more **[verified]** | **Yes, by design.** Parallelism replaces the replay buffer. | Rejected. |
| EfficientZero V2, DIAMOND and similar | 1 | No | Rejected for latency and compute, not for parallelism. |

What BTR loses with one env, concretely:
- **Its speed.** "200M frames in 12 hours" comes from 64 emulators running faster than real time. Here the game sets the pace.
- **Its replay ratio.** One gradient step per 64 env steps **[recall]** would mean about one update every 5 seconds of play. Replace with Rainbow's 1-per-4 as the floor and BBF's 2–8 per step as the target.
- **Its batch diversity.** 64 envs put 64 unrelated situations into the buffer per tick. One env adds consecutive, near-identical frames. Compensate with a larger minimum buffer fill before learning starts and with prioritised replay, as single-env Rainbow did.
- **Its tuned constants.** Batch size 256, target-update period and exploration schedule were tuned together with the 64-env regime **[recall]**. Re-derive them from Rainbow/BBF settings instead.
- **Its benchmark numbers.** IQM 7.4 is a 200M-frame result. Nothing here will see more than a few million frames, so BBF's 100k-step results are the relevant reference.

---

## 4. Off-policy candidates

### 4.1 BTR — Beyond the Rainbow (ICML 2025) → **source of the network and loss, not the training loop**

- What it is: Rainbow plus six later improvements, tuned for one desktop GPU **[verified]**. Components: IMPALA-style ResNet encoder (width ×2), adaptive max-pooling, spectral normalisation, IQN distributional head, Munchausen loss, vectorised envs, on top of the Rainbow parts (dueling, n-step, prioritised replay, noisy nets) **[verified for IMPALA/IQN/Munchausen/spectral norm; rest recall]**.
- Results: IQM 7.4 human-normalised on Atari-60 at 200M frames, in under 12 h on a desktop **[verified]**. Also trained on Super Mario Galaxy, Mario Kart Wii and Mortal Kombat **[verified]**, which is the closest published analogue to "real game, pixels, desktop PC".
- Ablation: removing the IMPALA encoder hurts most **[verified]**. If only one thing is upgraded from Rainbow, upgrade the encoder.
- Code: `github.com/VIPTankz/BTR`, PyTorch, MIT **[verified]**. Hyperparameters live in `main.py` arguments.
- Misfit: defaults assume 64 parallel envs **[verified]** and a very low replay ratio (about 1 gradient step per 64 env steps **[recall]**). The Wii-game results also used emulator instances, which can run several at once and faster than real time; that does not transfer either. §3a lists what is lost.
- What transfers unchanged: the IMPALA encoder, adaptive max-pooling, spectral normalisation, IQN head and Munchausen loss. None of them depend on the number of envs.
- Fit: high for the components, none for the training regime. Run them in a single-env loop with Rainbow/BBF settings, and expect to need the §4.2 stabilisers once the replay ratio goes above 1.

### 4.2 BBF / SR-SPR / SPR (2021–2023) → **the sample-efficiency toolkit**

- What it is: model-free value-based agent reaching IQM 1.045 on Atari 100k, above EfficientZero's 1.020, at much lower compute **[verified]**. 100k steps is about 2 h of game time, which is this project's regime.
- The tricks, in rough order of value for this project **[recall for exact values]**:
  1. **Replay ratio 2–8** gradient steps per env step. RR 2 gets most of the gain at a quarter of the compute of RR 8.
  2. **Periodic resets** (shrink-and-perturb the encoder, fully reset the head, every ~40k gradient steps). This is what makes high replay ratios stable. Cost: a short performance dip after each reset.
  3. **Wide IMPALA ResNet** (width ×4).
  4. **SPR self-predictive loss**: predict the next 5 latent states, BYOL-style. Gives the encoder a training signal that does not depend on reward. Useful here because reward is sparse and noisy.
  5. **Annealed n-step (10 → 3) and γ (0.97 → 0.997)** after each reset.
  6. EMA target network, also used for acting; no noisy nets.
- Code: official is JAX/Dopamine in `google-research/bigger_better_faster`. PyTorch ports exist but are unofficial; treat BBF as a list of changes to apply to the BTR code base, not as a repo to adopt.
- Fit: high as a set of add-ons. Apply them one at a time and measure; resets and SPR add real complexity.

### 4.3 Demonstrations: RLPD / HIL-SERL pattern → **optional accelerator, high payoff**

- What it is: off-policy RL where each batch is half human demonstrations and half agent data. Used to train real robots from camera images in 1–2.5 h **[recall]**. Robots share this project's constraints: one environment, real time, cannot reset cheaply.
- Why it fits: you can play the boss yourself. Recording screen plus key presses through the same capture pipeline needs no mods. Even 20–30 minutes of play seeds the buffer with hits, dodges and wins that random exploration takes hours to stumble on.
- Cost: a recorder tool, and the demo actions must map onto the agent's action set and tick rate.
- Fit: high if the agent struggles to get its first wins. Not needed for a first baseline.

### 4.4 DrQ / DrQ-v2 random-shift augmentation → **take the trick, not the algorithm**

- Pad by ~4 px and randomly crop back. Nearly free, standard in every sample-efficient pixel agent including BBF.
- DrQ-v2 itself is a continuous-control algorithm (DDPG-based), so the algorithm does not apply.

### 4.5 MR.Q (ICLR 2025) → **not first choice**

- One model-free algorithm for discrete and continuous actions, with a learned latent-dynamics representation. 4.4M parameters on Atari versus DreamerV3's 187M **[verified]**. Atari score is below DreamerV3's (2.54 vs 3.74 mean, secondary source) **[verified as reported, not checked against the paper's table]**.
- Code: `github.com/facebookresearch/MRQ`, PyTorch **[verified]**. Check the licence before building on it; Meta research repos are often non-commercial **[recall]**.
- Fit: medium. It would matter if mixed discrete/continuous actions were needed. They are not.

### 4.6 Rejected off-policy options

| Method | Why it does not fit |
|---|---|
| **PQN** (ICLR 2025) | Drops the replay buffer and gets its stability and speed from many vectorised envs **[verified]**. One real-time env gives it nothing to work with. |
| **SAC-Discrete** | Failed on Hollow Knight in the CS224R report while DQN variants learned **[verified]**. |
| **SimBa / SimBaV2 / BRO / CrossQ** | Gains shown on state-based continuous control. No established recipe for pixels plus discrete actions. |
| **TD-MPC2** | Continuous-control focus, and it plans at decision time, which costs latency. |

---

## 5. Model-based candidates

### 5.1 DreamerV3, via R2-Dreamer (ICLR 2026) → **second track**

- What it is: learns a world model from replay, then trains an actor-critic entirely on imagined rollouts. Fixed hyperparameters across domains. Acts with a single forward pass, so no latency problem. Handles discrete and multi-discrete actions natively. The recurrent state gives it memory, which helps with boss phases and cooldowns that a 4-frame stack cannot see.
- Why it suits the data regime: the "train ratio" knob converts idle GPU time into more learning per real sample, the same trade as BBF's replay ratio.
- Implementation choice:
  - `danijar/dreamerv3` is the official one, in JAX **[verified]**. JAX has no official Windows GPU build **[recall]**, and the game runs on Windows, so this means WSL2 for the learner and a bridge to a Windows-side actor. Avoid.
  - `r2dreamer` is PyTorch. Its README claims a DreamerV3 reproduction ~5× faster than a widely used PyTorch code base, and a decoder-free variant (R2-Dreamer) a further ~1.6× faster **[verified as the authors' claim; no independent benchmark found]**.
- Why the decoder-free variant matters here: standard Dreamer spends capacity reconstructing every pixel. Hollow Knight frames are full of parallax backgrounds and particles that do not matter, while the things that do (thin projectiles, small telegraph poses) are few pixels. Decoder-free training avoids that mismatch.
- Costs and risks: several times slower per gradient step than a DQN-family agent; more moving parts to debug; default 64×64 input is probably too coarse for projectiles, and raising it raises cost.
- VRAM: the small and medium model sizes (12M–50M parameters) fit comfortably **[estimate]**. Do not use the 200M configuration.
- Fit: medium-high. Not the first thing to build, because when it fails it is harder to tell whether the environment or the agent is at fault.

### 5.2 Rejected model-based options

| Method | Why it does not fit |
|---|---|
| **EfficientZero V2** | Best published Atari 100k numbers (mean 2.43, median 1.29) **[verified]**, but it runs tree search at every decision **[verified]**. That breaks the tick budget, and its reanalysis compute is heavy. |
| **DIAMOND, ΔIRIS, STORM, TWISTER, EMERALD** | Diffusion or transformer world models. On one RTX 3090, 400k steps of one Atari game took 75 h (DIAMOND), 27 h (ΔIRIS), 17 h (EMERALD) **[verified, from the EMERALD authors' own runs]**. Scores are comparable to each other, so there is no payoff over Dreamer for the extra cost. |

---

## 6. On-policy candidates

Honest summary: there is no on-policy method that is competitive in this data regime. Listed for completeness and for the sanity-baseline role.

### 6.1 PPO → **sanity baseline only**

- Strengths: simplest to implement correctly, native multi-discrete action heads, stable.
- Why it loses here: each sample is used for a few epochs and then discarded. At ~30k steps/h, the 10M+ steps PPO typically needs on Atari-like tasks is two weeks of continuous play **[estimate]**.
- If you run it anyway, the settings that matter: IMPALA ResNet encoder, rollouts of ~1–2k steps (2–3 min of play per update), 4+ epochs, GAE λ 0.95, advantage normalisation, reward scaling, entropy bonus annealed slowly, optional LSTM.

### 6.2 PPG (Phasic Policy Gradient)

- PPO with a separate, heavily reused value/auxiliary phase. Meaningfully more sample-efficient than PPO on Procgen **[recall]**. Still on-policy at heart and still far behind replay-based methods at this data rate. Only worth it if PPO shows promise.

### 6.3 Where on-policy learning does fit

DreamerV3's actor-critic is on-policy, but on imagined data, which is free. That is the practical way to get on-policy stability without paying for real samples.

---

## 7. Engineering tricks that matter more than the algorithm choice

**Acting / learning split**
- Actor loop at a fixed tick (start at ~10–12 Hz; the CS224R project ran at 6 Hz **[verified]**) with measured, logged latency from capture to key press.
- Learner in a separate process with its own copy of the weights; sync every few hundred gradient steps. Simpler first version: train only during death/reload dead time.
- Add the previous action to the observation. It compensates for input delay and makes holds visible to the network.

**GPU sharing with the game**
- Cap the game's FPS and lower its resolution and effects so the renderer needs little GPU.
- Throttle the learner (fixed replay ratio, not "as fast as possible") and watch the capture frame rate. If the game's frame rate drops when training starts, the environment's dynamics have changed under the agent.
- Mixed precision, `channels_last`, and `torch.compile` for the actor's forward pass.

**Observation**
- Capture with Desktop Duplication (`dxcam`/`bettercam` class of library), not `PIL.ImageGrab`.
- Grayscale, keep the 16:9 aspect (e.g. 160×90 or 192×108) instead of squashing to 84×84; arenas are wide and projectiles are thin.
- Stack 3–4 frames. Mask or crop the HUD out of the network input if reward is read from it, so the agent does not learn to read its own reward signal.
- Replay holds single uint8 frames in system RAM, stacks rebuilt at sample time. 500k frames at 160×90 is ~7 GB **[estimate]**.

**Reward from pixels only (largest open risk)**
- Player damage: count HUD masks. Reliable.
- Damage dealt: no boss HP bar exists without a mod. Candidate pixel signals, all unvalidated: soul-gauge increase on nail hits (visible on the HUD), the enemy hit-flash, and the win/lose screen for the terminal reward.
- Decide this before choosing between algorithms. A noisy or missing damage-dealt signal will hurt every method, and DSLE shows what sparse terminal-only reward does to plain baselines.

**Training stability**
- Bootstrap through time-limit truncations; only treat real death/win as terminal.
- Distributional heads need a sensible value range; scale rewards so episode returns land in roughly ±10.
- Evaluate with exploration off on a fixed number of fights; report win rate, hits taken and hits landed, not just return.

---

## 7a. Plug-and-play components

Small pieces that can be added to or removed from an agent without redesigning it. None depend on parallel environments.

Scope: RL-specific components only. Generic deep-learning choices (normalisation layers, optimiser and regularisation, batch size, gradient clipping) are deliberately left out; they will be settled by ablation on this task, not taken from papers.

"Works with" key: **V** = value-based (Rainbow/BTR/BBF family), **P** = PPO, **D** = DreamerV3. Brackets mean "already built in".

Verdicts: **Default** = put in the first baseline. **Try when** = add only when the named symptom shows up. **Skip** = not worth it here.

### Encoder

| Component | What it does | Works with | Evidence | Verdict |
|---|---|---|---|---|
| IMPALA ResNet encoder (15 conv layers, width ×2–4) | Replaces the 3-layer Nature CNN | V, P | Largest single ablation loss in BTR **[verified]**; core of BBF | **Default** |
| Max-pooling for down-sampling, not strided conv | Keeps small bright features (projectiles) through down-sampling | V, P | Most impactful part of the Hadamax ablation **[verified]**; IMPALA and BTR already pool | **Default** (comes with IMPALA) |
| Global average pooling instead of flatten before the head | Removes the huge flatten→dense layer, which is where wide encoders become unstable | V, P | "Mind the GAP!" (2025) **[paper verified; mechanism from recall]**. Related: BTR's adaptive max-pool to 6×6 | **Default** with a non-square input, since it also removes the dependence on input resolution |
| Hadamax encoder (NeurIPS 2025) | Max-pooled Hadamard products of parallel GELU layers | V | +80% over PQN on Atari-57, tested with C51 on 10 games **[verified as authors' claim; no independent replication found]** | **Try when** the baseline works and you want encoder gains. Evidence is from the many-env regime |
| Soft mixture-of-experts head, tokenised encoder output | Lets value networks benefit from more parameters | V | Gains on DQN/Rainbow Atari **[verified]** | **Skip** for now. Adds complexity; gains shown at 40M+ frames |

### Value loss and targets

| Component | What it does | Works with | Evidence | Verdict |
|---|---|---|---|---|
| Distributional head (C51 or IQN) | Predicts a return distribution, not a mean | V | Rainbow, BBF (C51), BTR (IQN) | **Default**. C51 is simpler; IQN needs no value range |
| HL-Gauss classification loss | Cross-entropy on a Gaussian-smoothed histogram in place of MSE | V, P (value head) | Described as a drop-in for MSE; more robust to noisy rewards; beats two-hot **[verified]** | **Default for the PPO value head. Try when** a simpler alternative to C51/IQN is wanted. Pixel-derived reward will be noisy, which is its strong case |
| Symlog + two-hot targets | Makes the loss insensitive to reward scale | V, P, [D] | DreamerV3 | **Try when** reward scale is hard to pin down. HL-Gauss covers the same need |
| n-step returns (n = 3–10) | Faster reward propagation | V | Rainbow, BBF | **Default**, n = 3. At 12 Hz, n = 5 is under half a second |
| Munchausen term | Adds scaled log-policy to the reward; implicit regularisation | V | BTR component **[verified]** | **Default** if using BTR code |
| Double Q, dueling | Less overestimation; separate state value | V | Rainbow | **Default**, cheap |
| EMA target network (τ ≈ 0.005) instead of periodic hard copy | Smoother targets | V | BBF **[recall]** | **Default** at replay ratio ≥ 1 |

### Staying trainable at high replay ratio (plasticity)

| Component | What it does | Works with | Evidence | Verdict |
|---|---|---|---|---|
| Shrink-and-perturb / periodic resets | Pulls weights part-way back to a fresh init every N updates | V, P | Core of BBF and SR-SPR; "soft" version among the best for PPO **[verified]** | **Try when** raising replay ratio above ~2 stops helping |
| ReDo (re-initialise dormant neurons) | Targeted resets | V | Mixed: stops degradation but does not recover lost performance in the PPO study **[verified]** | **Skip** as a fix. Keep its dormant-neuron count as a diagnostic |
| Plasticity injection, CReLU | Architectural fixes | V | Conflicting results across papers **[verified]** | **Skip** |

### Representation learning

| Component | What it does | Works with | Evidence | Verdict |
|---|---|---|---|---|
| Random-shift augmentation (pad 4, random crop) | Regularises the encoder | V, P, D | DrQ, BBF | **Default**. A few lines of code |
| SPR self-predictive loss | Predict the next K latent states; trains the encoder without reward | V, P (as auxiliary) | Basis of BBF's sample efficiency **[verified]** | **Try when** learning is slow and reward is sparse. Needs a small latent transition model and a target encoder |
| Pretrained or frozen visual encoder | Start from ImageNet/DINO features | V, P | Used in HIL-SERL for robot cameras **[recall]** | **Skip**. Hand-drawn 2D art at ~100 px is far from natural images |

### Exploration and action handling

| Component | What it does | Works with | Evidence | Verdict |
|---|---|---|---|---|
| Temporally-extended ε-greedy (εz-greedy) | A random action is held for a random number of ticks, not one | V | Improves exploration across many domains (ICLR 2021) **[verified]** | **Default** over plain ε-greedy. Single-tick random actions cannot produce a full jump, a focus heal or a sustained retreat, all of which need a held key |
| Noisy nets | Learned parameter noise replaces ε | V | Rainbow, BTR keep it; BBF removes it **[recall]** | **Try when** εz-greedy explores poorly. Do not use both |
| Previous action as input | Makes holds and input delay visible | V, P, [D] | Standard in real-time and delayed-action RL | **Default** |
| Invalid-action masking | Removes actions that cannot fire (e.g. spell with no soul) | V, P | Standard for PPO | **Try when** soul can be read reliably from the HUD |
| Branching Q heads | One head per action group | V | BDQ | **Try when** the enumerated action list passes ~50 |

### Data

| Component | What it does | Works with | Evidence | Verdict |
|---|---|---|---|---|
| Prioritised replay | Samples surprising transitions more often | V, D (optional) | Rainbow, BTR, BBF | **Default** |
| Symmetric demo sampling (half of each batch from human play) | Seeds rare events: hits, dodges, wins | V, D | RLPD / HIL-SERL **[recall]** | **Try when** first wins are slow. See §4.3 |

### Acting and evaluation

| Component | What it does | Works with | Evidence | Verdict |
|---|---|---|---|---|
| Act with the EMA/target network | Smoother behaviour than the online net | V | BBF **[recall]** | **Default**. Free if an EMA target already exists |
| Keep the best-evaluated checkpoint | Performance swings between evaluations, especially after resets | V, P, D | Common practice | **Default** |

### Diagnostics worth logging from day one

These do not improve the agent, but each one points at a specific remedy above.

| Signal | What it means when it goes wrong | Remedy |
|---|---|---|
| Mean and max Q-value | Steady growth beyond achievable return = overestimation | Lower replay ratio, double Q |
| Fraction of dormant neurons | Rising = network losing capacity to learn | Shrink-and-perturb / resets |
| Gradient norm | Spikes = unstable targets | EMA target, lower replay ratio |
| TD-error on fresh vs. old data | Large gap = overfitting to the buffer | Augmentation, lower replay ratio |
| Capture-to-keypress latency, game FPS | Drift = learner starving the game | Throttle the learner |

### The default kit, in one line

IMPALA encoder with pooling, distributional head, n-step 3, double + dueling, EMA target used for acting, prioritised replay, random-shift augmentation, εz-greedy, previous action as input. Everything else is added in response to a diagnosed symptom.

---

## 8. Recommended order of work

1. **Environment first**: capture, tick timing, key output, automatic fight restart, pixel reward. Validate with a scripted or random policy and by eye.
2. **Baseline**: BTR network and loss in a single-env loop (not BTR's own vectorised loop), enumerated action set, replay ratio 0.25–1, random-shift augmentation.
3. **Sample-efficiency pass**: replay ratio 2–4 with resets; then SPR loss. One change at a time.
4. **If first wins are slow to appear**: record human demos and mix them into replay.
5. **If the value-based agent plateaus**: R2-Dreamer / DreamerV3 on the same environment wrapper.
6. PPO at any point as a cheap check that the environment and reward are learnable at all.

---

## 9. Not covered in the time box

- No code was run; nothing here is benchmarked on this machine. Throughput and VRAM figures are estimates.
- Exact BTR and BBF hyperparameters are from memory; confirm in `main.py` and the BBF gin configs.
- R2-Dreamer's speed claims are the authors' own.
- Unofficial PyTorch BBF ports were not evaluated for correctness.
- Licences other than BTR's (MIT) were not checked.
- §7a evidence comes almost entirely from Atari, and several items (Hadamax, soft mixture-of-experts, global average pooling) were only shown at tens of millions of frames or with many envs. Whether they help at a few hundred thousand single-env steps is untested. Interactions between components were not checked either; BBF's own ablations show these are not additive.

---

## Sources

- BTR paper: https://arxiv.org/abs/2411.03820 · PMLR: https://proceedings.mlr.press/v267/clark25a.html · Code: https://github.com/VIPTankz/BTR
- BBF: https://arxiv.org/abs/2305.19452
- PQN: https://arxiv.org/abs/2407.04811
- MR.Q: https://arxiv.org/abs/2501.16142 · Code: https://github.com/facebookresearch/MRQ
- EfficientZero V2: https://arxiv.org/abs/2403.00564
- EMERALD (wall-clock comparison with DIAMOND, ΔIRIS): https://arxiv.org/abs/2507.04075
- TWISTER: https://arxiv.org/abs/2503.04416
- DreamerV3 official code: https://github.com/danijar/dreamerv3
- R2-Dreamer repo mirror page: https://gh.r-mj.com/Pathos0925/r2dreamer
- DSLE (Dark Souls benchmark): https://arxiv.org/abs/2608.09902
- Stanford CS224R Hollow Knight report: https://cs224r.stanford.edu/projects/pdfs/CS224R_Project_Report1.pdf
- Real-time RL with asynchronous inference: https://arxiv.org/abs/2412.14355
- HL-Gauss ("Stop Regressing"): https://arxiv.org/abs/2403.03950 · PyTorch package: https://pypi.org/project/hl-gauss-pytorch/
- Hadamax encoding: https://arxiv.org/abs/2505.15345
- Mind the GAP! (pixel-based scaling): https://arxiv.org/abs/2505.17749
- Plasticity loss in on-policy RL: https://arxiv.org/abs/2405.19153
- Mixtures of experts for deep RL: https://arxiv.org/abs/2402.08609
- Temporally-extended ε-greedy: https://arxiv.org/abs/2006.01782
