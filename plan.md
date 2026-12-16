# MuJoCo HalfCheetah — Semester Project Plan

This is a living checklist. Last updated: 15 December 2026.

## 0. Official research question (received 15 Dec 2026)

> How do the dependencies between the reward function and the physical properties of the
> environment and the agent's body affect the trade-off between speed and control cost, and the
> character of the learned locomotion strategies? To what extent can the features of these
> strategies predict their efficiency and stability under new physical conditions?

Instructor requirements (see `pytanie_badawcze.txt`):

- Study not only individual parameters but also **interactions between them**.
- Analyse the behaviour of trained agents, **formulate our own hypotheses** about mechanisms that make
  gaits effective, and **verify them experimentally**.
- **Before each experiment, state the expected results and why** (pre-registration).

Decomposition into sub-questions:

- **RQ1 (reward × physics → trade-off):** how do `ctrl_cost_weight` and physical parameters (floor
  friction, body mass, joint damping/stiffness, actuator gear) jointly shape the speed vs.
  control-cost Pareto front? Are the effects additive or interacting?
- **RQ2 (→ gait character):** which qualitatively different gaits emerge (e.g. bounding, galloping,
  flipped/back-running, sliding, shuffling) and under which conditions?
- **RQ3 (gait features → transfer):** if a policy trained in condition A is evaluated in unseen
  physics B, do its gait features (stride frequency, contact/duty factor, torso pitch variance,
  action magnitude, cost of transport) predict how much speed/stability it loses?

## 1. Checkpoint 1 — 29 October 2026: environment and proposal ✅

### Environment setup and exploration

- [x] Create the repository, Python package structure, `.gitignore` and dependency configuration.
- [x] Install Gymnasium with MuJoCo support; successfully run `HalfCheetah-v5` locally.
- [x] Record exact OS, Python/library versions and hardware details.
- [x] Inspect observation/action spaces and verify shapes, dtypes, bounds and action order.
- [x] Explain the **agent objective**, physical model and direction of travel.
- [x] Derive the default reward equation and identify forward reward and control cost separately.
- [x] Verify termination versus time-limit truncation and the default episode horizon.
- [x] Inspect configurable environment parameters and decide which are actually worth investigating.
- [x] Confirm useful `info` fields and that position, velocity and reward components can be logged.
- [x] Add a reproducible environment smoke test and a seeded random-policy rollout.

### Required random-agent video

- [x] Implement random actions sampled from `env.action_space` on each step, without learning or heuristics.
- [x] Record a short video using `render_mode="rgb_array"` and a suitable Gymnasium recording wrapper or video encoder.
- [x] Validate playback, visible movement, duration and a clear “Random policy” label.
- [x] Save the video and note the seed, environment version, recording settings and command.

### Research and presentation

- [x] Choose a random-agent baseline and a trained SAC baseline; state whether PPO will be an optional comparison.
- [x] Define intermediate goal: a trained policy clearly outperforming random on standard settings.
- [x] Define final goal: reproducible trained policy and evidence-based answer to the research question; avoid promising an unverified return threshold.
- [x] Define evaluation measures: return, forward speed, displacement, mean action-squared, reward components, episode length and across-seed variability.
- [x] Create a **Polish-language** checkpoint slide deck (`presentations/checkpoint1.tex`).
- [x] Attend scheduled in-person consultation with the team; record feedback and revise the plan.

## 2. Checkpoint 2 — 3 December 2026: working agent ✅

- [x] Implement a configuration-driven environment factory and deterministic seeding.
- [x] Implement episode metrics and structured logging (CSV/TensorBoard; preserve all runs).
- [x] Implement training, checkpoint saving, resume and evaluation entry points.
- [x] Train the first SAC policy (own PyTorch implementation, `src/sac.py`); 100k steps.
- [x] Confirm it improves materially over the random baseline: eval return ~4750 vs ~−314, speed ~5.2 m/s, ~260 m per episode (`artifacts/results/sac-eval.csv`).
- [x] Separate training runs from evaluation runs; evaluate full episodes without training exploration noise.
- [x] Validate that model loading reproduces evaluation behavior.
- [x] Run a 3-seed repeat (47, 69, 123; `artifacts/runs/sac-multi/`) and plot learning curve mean ± std (`artifacts/plots/sac-learning.png`).
- [x] Produce demo videos of the trained agent for each seed (`artifacts/videos/sac-policy-*.mp4`).
- [x] Prepare **Polish-language** progress slides (`presentations/checkpoint2_final.tex`, notes in `checkpoint2_notatki.md`).
- [x] Attend consultation and capture criticism (`uwagi`, `../notes.txt`).

### Consultation feedback after Checkpoint 2

- [ ] **Train until the learning curve plateaus.** At 100k steps the return is still rising (~3.5–4.4k; literature SAC reaches ~10–12k at 1M).
  - [x] Launched 1M-step runs, 3 seeds in parallel (15 Dec 2026): `configs/sac_long.yaml` → `artifacts/runs/sac-long/seed-{47,69,123}/`, logs `train-seed*.log`.
  - [x] Training finished 15 Dec 2026, 23:06 (~2.3 h per seed, 3 in parallel).
  - [x] Evaluate each seed's checkpoints 100k/250k/500k/750k/1M, 10 deterministic episodes on held-out seeds 100000–100009 → `artifacts/results/sac-long-eval/summary.csv`. **Final: return 11 443 ± 675 (95% CI), speed 11.8 m/s**; all seeds 11.1–11.6k (literature level for SAC at 1M).
  - [x] Plots: `artifacts/plots/sac-long-learning.png`, `sac-long-per-seed.png`, `sac-long-speed-vs-effort.png` (`scripts/analyze_long_run.py`).
  - [ ] Curve is strongly flattening (+700 return over the last 250k vs +2 500 over 250k–500k) but not perfectly flat; decide whether to mention/justify 1M as the budget in the report.
  - [ ] Observation for the research question: during training the agent gets faster **and** uses less effort (Σaction²/metre 16.1 → 6.1). Investigate which gait change causes this.
- [ ] **Investigate what else can be changed in the environment** (XML / `MjModel` at runtime): floor friction, body/segment masses, joint damping, joint stiffness, actuator gear, gravity. Document defaults and plausible ranges.
- [ ] **Read up on RL evaluation methodology**: IQM, stratified bootstrap confidence intervals, performance profiles (Agarwal et al., 2021, `rliable`); number of seeds; final vs. average-over-training performance.
- [ ] **Check whether stability is accounted for**: training curve dips (episodes ~42, 72, 83, 86 in the 100k run), across-seed variance, per-episode variance in evaluation, robustness to physics perturbations.
- [ ] Optional: PPO as a comparison algorithm (instructor suggestion: “PPO – better choice”, SAC harder to tune), possibly with modifications.

### Fixes made on 15 Dec 2026

- [x] Time-limit truncation was stored as a terminal transition in the replay buffer (critic did not bootstrap at step 1000). Now only `terminated` is stored as done. **Note in the report:** the 100k `sac-multi` runs were trained before this fix.
- [x] `training_metrics.csv` is now written at every checkpoint (progress visible, crash-safe).
- [x] `scripts/train_baseline.py --seeds` overrides the config seed list (one process per seed).
- [ ] `--resume` applies one checkpoint to every seed and does not restore the replay buffer or optimizer state; fix or document the limitation.
- [ ] `artifacts/results/sac-eval.csv` evaluates only one model; regenerate per-seed evaluation and an aggregated table.

## 3. Research phase — December 2026 to January 2027

### 3.1 Infrastructure for the research question

- [x] Extend `EnvironmentConfig` with physical parameter scales (`friction_scale`, `mass_scale`, `gear_scale`, `stiffness_scale`, `damping_scale`), applied to `env.unwrapped.model` (`src/physics.py`); logged in `run.json` via `as_dict()`.
- [x] Unit-test that each physical parameter is applied, survives reset, and defaults reproduce the stock model (`tests/test_physics_gait.py`).
- [ ] Add experiment configs under `configs/experiments/` (one YAML per condition) and a launcher that runs a grid × seeds in parallel.
- [x] Step-level rollout logging: joint angles, torso pitch, leg/torso floor contacts, actions, `x_velocity` (`src/gait.py: rollout`).
- [ ] Contacts are sampled once per action step (every 5 physics frames) → duty factors underestimated; consider sampling every physics substep.
- [x] Implement gait-feature extraction (`src/gait.py: gait_features`):
  - stride frequency (FFT/autocorrelation of joint angles),
  - duty factor and contact pattern of front/back foot,
  - torso pitch mean/variance and flip detection (back-running / on-the-back gait),
  - per-joint action magnitude and front/back asymmetry,
  - **cost of transport** (Σ action² / distance) and speed variability within an episode.
- [x] Implement transfer evaluation (`scripts/evaluate_transfer.py`, grid `configs/transfer_grid.yaml`): CSV per episode / per model / summary, report-ready `summary.md`, `metadata.json`, plots.
- [x] **First transfer run (16 Dec 2026)** of the three 1M SAC models → `artifacts/results/transfer-sac-long/`, `artifacts/plots/transfer-sac-long/`. Key observations:
  - Friction: robust over ×0.25–×2 (≥ 90% speed); breaks at ×4 (20%, cheetah flips in ~58% of steps) and degrades at ×0.1 (69%).
  - Mass, gear, stiffness, damping: sharp optimum at the training value; ±25–50% already costs 40–80% of speed.
  - Asymmetric failure modes: *lighter* body / *stronger* motors / *less* damping / *higher* friction → instability, flipping (high pitch std); *heavier* body / *weaker* motors / *more* damping → stable but slow, higher stride frequency and more ground contact.
  - Seeds differ in robustness (e.g. damping ×0.5: 28% vs 88% speed retained) although nominal speeds are equal → candidate signal for RQ3.
- [ ] Analysis script producing all tables and figures from raw CSVs (no manual numbers).

### 3.2 Pre-registered hypotheses (write expected results BEFORE running)

- [ ] Write `docs/experiment_protocol.md`: question, hypotheses with predicted direction and reasoning, independent variables, controls, training budget, seeds, held-out eval seeds, metrics, statistical test.
- Draft hypotheses (to refine):
  - [ ] **H1:** Increasing `ctrl_cost_weight` lowers speed and action magnitude monotonically; `ctrl_cost_weight = 0` gives the fastest but most energy-hungry gait, possibly with unnatural behaviour (flipping).
  - [ ] **H2 (interaction):** the effect of `ctrl_cost_weight` depends on friction: at low friction the cheetah slips, so large actions bring little speed and the optimal action magnitude drops; at high friction the speed gain per unit of control is larger.
  - [ ] **H3 (interaction):** heavier body (mass scale > 1) needs more torque for the same speed, so the same `ctrl_cost_weight` penalises it more → Pareto front shifts down/left.
  - [ ] **H4 (transfer):** gaits with low torso pitch variance and high duty factor (more ground contact) transfer better to low friction / changed mass than aggressive high-frequency gaits.
  - [ ] **H5 (transfer):** policies trained with higher `ctrl_cost_weight` are more robust (smaller relative speed loss) in unseen physics.
- [ ] Formulate **at least one new hypothesis from earlier results** and run a controlled follow-up test (course requirement).

### 3.3 Experiment grid (decide after the 1M baseline and compute estimate)

- Compute estimate: ~1–2.5 h per 1M-step run on this machine, 3 seeds in parallel.
- [ ] Decide training budget for grid runs (full 1M vs. e.g. 300k if the curve shows the ranking is stable earlier) and justify it.
- [ ] **E1 — reward sweep:** `ctrl_cost_weight` ∈ {0.0, 0.05, 0.1, 0.25, 0.5}, default physics, 3 seeds.
- [ ] **E2 — physics sweeps (one factor at a time):** friction scale ∈ {0.25, 0.5, 1, 2}; mass scale ∈ {0.5, 1, 1.5, 2}; optional damping/gear.
- [ ] **E3 — interaction grid:** `ctrl_cost_weight` {0, 0.1, 0.5} × friction {low, default, high} (and/or × mass), 3 seeds; test for interaction (two-way ANOVA or a regression with interaction term on per-seed eval metrics).
- [ ] **E4 — transfer:** evaluate all policies from E1–E3 on held-out physics; correlate gait features with speed retained (Spearman / linear regression, leave-one-condition-out).
- [ ] **E5 — follow-up hypothesis** derived from E1–E4.
- [ ] Optional: PPO on a subset of conditions (does the gait/trade-off depend on the algorithm?).
- [ ] Save all run configs, seeds, checkpoints, learning curves, wall-clock time and raw evaluation results.
- [ ] Evaluate with a fixed, held-out evaluation seed list (≥10 episodes per model).

### 3.4 Analysis and figures

- [ ] **Never compare raw returns across different reward weights**: use speed, distance, Σaction², cost of transport.
- [ ] Learning curves per condition (mean ± 95% CI across seeds).
- [ ] Speed vs. control cost scatter / Pareto front, coloured by `ctrl_cost_weight`, marker by physics condition.
- [ ] Interaction plots (mean speed vs. friction, one line per `ctrl_cost_weight`) and heatmaps of speed / cost of transport.
- [ ] Gait figures: joint-angle time series, contact diagrams (gait diagrams), torso pitch, stride frequency per condition; video stills of characteristic gaits.
- [ ] Transfer heatmap: train condition × test condition → speed retained.
- [ ] Scatter: gait feature vs. robustness, with correlation and CI.
- [ ] Summary tables: mean ± std and IQM with bootstrap CI per condition.
- [ ] Analyse variance, non-convergence and conditions where the hypothesised effect is absent; include negative/inconclusive results and alternative explanations.

### 3.5 Testing and reproducibility

- [ ] Unit-test action/observation assumptions, reward-component extraction and metric aggregation (partially covered: 7 tests pass).
- [x] Smoke-test short training/evaluation loops and video recording.
- [ ] Add `tests/test_reproducibility.py` (same seed → identical short training run and evaluation).
- [ ] Run an end-to-end test from config to model to evaluation CSV and plots.
- [x] Document exact reproducibility commands and dependencies (README).
- [ ] Update README with `sac_long.yaml`, `--seeds`, experiment launcher and analysis commands.
- [ ] Ensure generated media, logs and heavy model weights are organised and not accidentally committed (`artifacts/runs/sac-long` checkpoints are large).

## 4. Final checkpoint — 21/22 January 2027

- [ ] Obtain the **instructor-provided test set** when released; document its evaluation rules.
- [ ] Run final model evaluation on that test set and include results in the final work (mandatory).
- [ ] Produce publication-quality figures: training curves, baseline comparisons and research-variable effects.
- [ ] Summarize the experimental methodology, results, variability and limitations.
- [ ] Answer the official research question directly (RQ1–RQ3), including conditions where effects appear/disappear.
- [ ] Describe and interpret the follow-up hypothesis experiment.
- [ ] For each hypothesis: prediction made beforehand vs. observed result.
- [ ] Include own reasoning and ideas, not only screenshots or generated plots.
- [ ] Include an **AI usage disclosure**: tool names, tasks, extent of use and human verification.
- [ ] Prepare the final **English** report with figures, setup details, results and references.
- [ ] Review/annotate code and ensure installation and core commands work on a clean checkout.
- [ ] Prepare and rehearse the final **Polish-language** presentation and trained-agent demo (videos of different gaits side by side).
- [ ] Ensure required in-person team attendance at the final presentation and consultations.
- [ ] Submit all required code, report and presentation materials by the announced procedure.

Grading reminder: 50% report + code, 30% presentation, 20% activity (consultations, regular progress,
innovation); at least 40% in each category. Green topic: “100% agent” = results comparable to
publications; “100% question” = question analysed as broadly as possible.

## 5. Definition of success

- **Minimum:** environment runs; random and trained agents are demonstrable; sound evaluation methodology and required deliverables are complete.
- **Intermediate:** SAC reaches a plateau at a literature-comparable level and reliably beats random on held-out episodes.
- **Final:** controlled experiments with interactions answer RQ1–RQ3 with variance estimates, independent physical/gait metrics, pre-registered predictions, a follow-up hypothesis test and a defensible discussion.
